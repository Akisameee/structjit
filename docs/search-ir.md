# 搜索 IR 的设计与实现

[构图模块](../src/structjit/ir/lower.py) 根据 `Struct.fields` 构建搜索图，[Python 执行器](implementation.md) 直接遍历图，[LLVM 编解码器](llvm-search.md) 先优化图的副本，再翻译为机器码。声明层只负责描述报文。旧版 `next()` 已移除，仍覆盖该方法的扩展在构图时会收到 `NotImplementedError`。

**每个 Struct 按编码、解码方向分别生成一张图。** 当前采用方案 A。Choice 和 Repeat 在当前图内展开，嵌套 Struct 由独立子图执行。已经实现了有序边、检查点、子图恢复和前序字段引用绑定。显式赋值按依赖安排测量、写入和回填。定长融合仍在设计中。

## 从一个需要回溯的例子开始

```python
from structjit import Struct, UInt8, UInt16, this


class Frame(Struct):
    fields = [
        'count' / UInt8,
        'items' / ((UInt8 | UInt16) * this.count)[3],
    ]


raw = bytes(Frame(count=2, items=[1, 2]))
assert raw == bytes.fromhex('02 01 00 02')
assert Frame.decode(raw).items == [1, 2]
```

在同一个 Python 会话中可以分别查看两个方向的图。`B` 后的数字是当前图的块编号，`@` 后的数字标记声明出现的位置。图按类和方向缓存。类定义完成后布局被冻结，变更布局需要定义新的子类。

```python
from structjit.ir import graph

print(graph(Frame))
print(graph(Frame, encoding=True))
```

编码时两个元素都能放进 UInt8，第一次写出 `02 01 02`。此时 `items` 只占 2 字节，末尾的长度约束失败。回到第二项的选择点，从第 16 位开始改写为 UInt16，得到 `02 01 00 02`。第一项和计数字段都不用重做。

| 改变声明 | 同样两个元素的编码结果 | 原因 |
|---|---|---|
| 保持原样 | `02 01 00 02` | 先试窄分支，第二项回溯到宽分支 |
| 换成 `UInt16 \| UInt8` | `02 00 01 02` | 先试宽分支，第二项回溯到窄分支 |

两种声明的计数、长度和输入依赖完全相同，首个成功结果却不同。**仅凭数据依赖无法推导分支顺序。** 构图时要保留文法给出的顺序，依赖分析可以在这个前提下决定哪些计算能移动。

## 图的最小结构

[model.py](../src/structjit/ir/model.py) 定义执行器使用的数据。[lower.py](../src/structjit/ir/lower.py) 读取声明并生成图。每个块顺序执行零到多条操作，然后检查有序出边。

```text
Graph(name, encoding, blocks, fields, sites, ends, children, parent_fields, arguments, constraints, loop_limits, entry=0)
Block(ops, edges)
Site(id, role, index, name, default_type, parent)
Op = SiteOp | SetOp | AdvanceOp | InitOp | ReturnOp
Edge(target, guard=None, commit=False, origin=None)
Result(type, parts, target)
```

| 成员 | 含义 |
|---|---|
| `Graph.entry`、`Edge.target` | 本图内的块编号 |
| `Graph.fields` | 本层字段对应的 Site，按字段下标排列，跳过独立 Assert |
| `Graph.sites` | 按编号排列的所有声明位置，包含分支和重复项。`Site.parent` 是静态所属位置 |
| `Graph.ends` | 每个位置成功后的块编号和块内指令偏移，供优化器插入条件 |
| `Graph.children` | 局部子图名，供打印。调用和构造使用编号，允许同名子类 |
| `Site` | 一次声明出现的位置。角色区分字段、分支和重复元素。下标在它的父级内有效 |
| `Graph.results[site.id]` | 此处的候选如何转成对象。选择记录各分支编号，列表记录元素编号，结构记录局部子图编号 |
| `Edge.guard` | 到达这条边时才求值的 Expr。无条件时为 None |
| `Edge.commit` | 条件通过时放弃本次分派的其余出边 |

### 指令类型

`Op` 是联合类型。构图时直接创建具体指令。所有指令都能读取 `op.type`、`op.inputs` 和 `op.origin`，无操作数的指令共享空元组，无诊断位置时 `origin` 为 `None`。

| 构造方式 | OpType | 操作数 |
|---|---|---|
| `SiteOp(type, site)` | INPUT、APPEND、FINISH、CALL、RESUME | 无 |
| `SetOp(site, wire, inputs, origin=None)` | SET | 两个表达式，按目标、来源排列 |
| `AdvanceOp(site, wire, inputs=(), origin=None)` | ADVANCE | 整数使用空元组，Bytes、Padding、Align 分别提供字节数、位数、对齐单位 |
| `InitOp(site, inputs, origin=None)` | INIT | 重复次数下限和上限，无上限时第二项为 `None` |
| `ReturnOp()` | RETURN | 无 |

`AdvanceOp` 和涉及位流格式的 `SetOp` 带有 `wire`。纯变量赋值使用 `wire=None`。`ReturnOp` 结束当前结构的搜索，没有 `site`。

### SET、位区间与类型

`SET` 将来源 Expr 写入当前 Site 的可写变量或 `buffer`。用户写的 `==` 表示约束，`<<` 表示赋值。

静态调度用 `Ref(index, attr)` 表示字段属性依赖。生成指令时，`site.value`、`site.input`、`site.start`、`site.i` 和 `site.branch` 直接生成 `Expr(ExprOp.VAR, (site.id, attr))`。Python 和 LLVM 都用这对参数定位本次调用的变量。Expr 本身不保存运行时的值。

例如 `fields = ['tag' / (UInt8 | UInt16), 'n' / UInt8]` 中，n 是序号 1 的字段。tag 和它的两个分支占用位置 0、1、2，所以 `this.n` 绑定到 `@3.value`。分支号 `branchof(this.tag)` 绑定到 `@0.branch`。重复引用同一个声明时，每处引用有自己的 Site。

编码时，`@3.input` 读取 INPUT 已经取得的值。若需要提前测量尚未执行 INPUT 的后续字段，`input_count(@3)` 和 `input_size(@3)` 直接访问 Struct 输入，复用迭代器快照和默认工厂结果。

`buffer(pos, n)` 表示当前 Struct 内从 `pos` 开始的 n 位，左闭右开。起点和长度都以位计。读写前检查输入边界或确保输出容量。普通读写使用当前游标，回填使用目标字段已记录的偏移。两者都不会移动游标。

区间只确定位置和长度。`UInt16`、小端 `UInt16` 和 `Bytes(2)` 可以覆盖同一段 16 位。现阶段由 `Wire` 提供解释区间所需的格式，编译时选择读写代码，无需运行时 `typeof` 表达式或显式 `uint(buffer(...))`。LLVM 能否直接复制取决于格式与对齐情况。

**当前边界**　`buffer`、`assigned`、`byte_bits`、`align_bits` 是构图器生成的内部表达式，只支持下述读写场景。任意区间访问、用户自定义 Node 的读写接口和通用类型推导留待具体需求验证。

`BoundGraph` 把图与本进程的根类、子类表、默认值表关联起来。图内没有声明节点。调用、构造和缓存重绑定共用编号。LLVM 在完整匹配后才执行对象构造代码，根据结果表选取匹配分支、遍历列表和调用子结构的构造函数。构图完成后编译和加载都无需重新读取 `Struct.fields`，见[隔离测试](../tests/test_lowering.py)。

子图的 `parent_fields` 按首次引用顺序列出父字段名。父图的 `arguments[target]` 保存对应的本地字段编号，在每个调用点检查这些值是否就绪。Python 在进入子结构时保存参数元组。LLVM 为每个引用的字段传递整数及存在位，`CALL` 和 `RESUME` 都从调用方取值。同一子图可供不同父布局调用。

块编号标记执行位置，结果槽标记数据。一个 Repeat 跨多个块，两个分支可以把结果交给同一个出口。两处复用 `UInt8` 的声明有各自的结果槽。循环体只构建一次，迭代复用局部变量。已提交的元素由 Python 列表或 LLVM 解码结果区保留。原始 Python 对象上无需添加 ID。

### 方案 A 的操作和函数边界

每个基本块可依次执行多个操作。只有 `ADVANCE` 主动推进位游标。回溯恢复检查点的位置，子图共享调用方的游标。

| 操作 | 对位流的作用 |
|---|---|
| `INPUT` | 编码时取输入并应用默认值，保持游标不变 |
| `SET` | 将来源写入局部变量或指定的位区间，保持游标不变 |
| `ADVANCE` | 推进已检查的位数。单独使用时先检查边界或确保输出容量 |

普通 `UInt16` 字段按以下顺序读写。

```text
decode
    SET @0.value ← buffer(pos, 16)
    ADVANCE 16

encode
    INPUT
    SET @0.value ← @0.input
    SET buffer(pos, 16) ← @0.value
    ADVANCE 16
```

对于 `'body' / Bytes(this.n)`，若 n 的位置编号为 0，位区间是 `buffer(pos, byte_bits(@0.value))`。普通区间访问与同一字段的 ADVANCE 相邻且在同一基本块内。Python 和 LLVM 都复用已检查的终点。即使长度表达式依赖游标，也只求值一次。优化器改写长度时须同步改写两处。字节串长度与实际输入不符时，编码在扩容前拒绝候选。

LLVM 用 Site 编号定位一次声明中的候选值。假设从绝对位 24 编码值为 513 的 UInt16，第一条 SET 将 513 绑定到这个 Site，第二条 SET 从同一 Site 取值。两条指令可以持有不同的 Expr 对象。对于 Bytes，这个数值是长度，复制时仍从输入对象取字节。回填目标可以是先前的字段，右侧表达式仍能读取当前候选。

访问区间 [24, 40) 后，基本块内的 `pending_end` 保存 Site 编号和已经检查过的绝对终点 40，随后 ADVANCE 将游标设为 40。解码也会复用区间终点。回填使用目标字段的 `start`，不设置 `pending_end`。候选值能否跨基本块或检查点复用由[活跃性分析](llvm-search.md#候选值与恢复点)决定。

宽度分析只统计 ADVANCE，回填不会重复计入。无约束的 Padding 和 Align 解码只需 ADVANCE，有约束时先读取填充值。编码仍写入填充值。Empty 只生成候选，不占位。

Choice 和 Repeat 在调用方展开。只有 Struct 建立独立的图和字段作用域。调用方的 `Call` 取得第一个候选，`Resume` 恢复同一次调用。两者成功后都到达同一个分派块。

```text
Edge(check_result, @4.pending == 0, commit=True)
Edge(check_result)
Edge(resume_child)
```

`@4.pending == 0` 表示子调用栈底以上已无检查点。仍有备选时，第二条边会保存第三条边的位置。必须先保存，再检查调用处的长度和 match，否则首个候选在引用位置被否决后，子图中的下一条路径将无法正确恢复。子调用失败只能弹出自己的记录，异常直接传播。

### 一条边如何执行

1. 顺序执行块内操作。读不够、写不下或候选不匹配时，直接回溯。作用域错误在构图时报告。执行到的表达式抛出异常或发生内存错误时直接中止搜索。
2. 从左到右检查出边。条件为假就检查下一条，条件为真就选择该边。
3. 选中的边若允许回溯且仍有后继，保存**当前块执行完毕后的状态和下一条边的索引**。稍后恢复时从该索引继续检查，跳过已经执行的操作和条件。
4. 进入目标块。如果没有边可走，恢复最近的检查点。只有显式的 `Return` 交出成功候选。顶层还要求解码耗尽输入或编码结果字节对齐。

`commit` 的作用范围只有这一次的出边列表。它不删除外层检查点，也不限制进入目标后产生的新选择。

| 声明 | 按顺序检查的出边 | 走进 A 后失败 |
|---|---|---|
| `A \| B` | `Edge(A), Edge(B)` | 恢复到第二条边，尝试 B |
| `A @ p \| B` | `Edge(A, p, commit=True), Edge(B)` | 当前分派耗尽，回到更早的选择点 |
| `A @ p` | `Edge(A, p, commit=True), Edge(Empty)` | 同上。只有 p 为假才缺席 |
| `(A \| B) @ p` | `Edge(inner, p, commit=True), Edge(Empty)` | inner 内仍然可以从 A 回到 B |

对 `A | B @ p | C`，先尝试 A。只有 A 的路径耗尽并恢复到第二条边时才求值 p。提前计算全部条件可能触发本来不会发生的异常。

### 按需引用上下文

声明层保留 `Assert`。构图后，条件分支、循环判断和断言都用 `Edge.guard` 上的 Expr 表达。执行器只关心条件的值和出边顺序。独立断言直接生成一条条件边，不分配 Site、结果槽或空字段。

| 图中的条件 | 读取的内容 |
|---|---|
| `@1.i < @1.lo` | 已提交的元素数与本次循环下限 |
| `bitsizeof(@2.start, pos) > 0` | 当前候选从进入到现在推进的位数 |
| `max_len(bitsizeof(@2.start, pos), 3)` | 当前候选最多消耗 24 位，按位比较，避免取整 |
| `absent(@2.value) or (@2.value > @1.i)` | 如果候选缺席则跳过右侧，否则比较当前元素与下标 |
| `input_absent(@1.input)` | 可选项的编码输入缺失或为 `None` |
| `@4.pending == 0` | 子调用已无备选路径 |

`@1` 等编号表示当前图中的声明位置。声明层可以使用 `this`、`value`、`pos` 和 `i`。循环体内的 `i` 在构图时绑定到最近一层 Repeat 的下标。内层 Repeat 的次数表达式仍可引用外层下标。进入分支或发生回溯时，两层下标可以独立恢复。

### 条件放在哪一侧

- `when` 在进入候选前判断，决定是否选择该分支。
- 长度限制在候选结束时判断。`match` 和独立的 `Assert` 在原处检查已就绪的表达式，可以等待同层后续字段。缺席候选跳过后置约束。独立的 `Assert` 没有当前候选。
- 断言放在**唯一的成功出边**上。若下一步是另一个分派，保留一个独立的分派块。这样断言失败会回溯，无法绕过断言进入其他出边。

```text
读取 x ── value > 0 ──► 分派 ── p，锁定 ──► A
                          └── 否则 ──────► B
```

赋值、推进游标和写入缓冲区都保留在操作里。这样检查下一条边时不会重复执行副作用。

## Repeat 如何拆成通用部件

构图时，`lower` 接收入口块编号并返回成功出口块编号，候选写入当前 Site 对应的变量。外层只连接这两个端点并使用候选，片段内部的选择点仍在共享栈上。Python 构图函数只需要组合几种片段。

| 构造 | 如何连接 |
|---|---|
| 顺序 | 前一段成功出口连到后一段入口 |
| 选择 | 有序边进入不同片段，成功后汇合并交出选中分支的候选和编号 |
| 检查 | 在成功出口加一条有条件的边 |
| 循环 | 循环头分派到元素片段或出口，元素成功后更新状态并连回循环头 |
| 调用 | 调用子 Struct 的图，成功时接收一个候选，仍有解时保留恢复入口 |

Repeat 可以由这些部件拼出。构图器知道 Repeat 的语义，后端只需理解块、操作和出边。下面的 `Body` 可以是一个整数、一个 Choice、另一个循环，或一次子结构调用。

```mermaid
flowchart TD
    Init["Init · 保存起点，求次数上下限，建立空前缀"] --> Head{"Head · 已接受 n 项"}
    Head -->|"1. 未达下限，锁定"| Take["Take · 记录元素起点，编码时取第 n 项"]
    Head -->|"2. 仍能继续，保留停止路径"| Take
    Head -->|"3. 停止"| Finish["Finish · 交出当前前缀"]
    Take --> Body["Body · 搜索一个元素"]
    Body -->|"满足进展要求"| Append["Append · 追加候选，n 增加 1"]
    Append --> Head
    Finish -->|"集合约束通过"| Next["下一个字段"]
```

循环头的三条出边按以下顺序生成。进入循环前已经检查了 `0 <= lo <= hi`，无上限时省略上限检查。

```text
Edge(Take,   @1.i < @1.lo, commit=True)
Edge(Take,   @1.i < @1.hi)
Edge(Finish)
```

这里的 n 是 `@1.i`，即当前已接受的项数。无上限解码将第二条边写成 `Edge(Take)`，继续优先于停止。

| 当前次数 | 可以走的路径 | 为本轮保存停止位置 |
|---|---|---|
| `n < lo` | 必须继续 | 否 |
| `lo <= n < hi` 或已满足下限且无上限 | 优先继续，回溯时可停止 | 是 |
| `n == hi` | 必须停止 | 否 |

### 编码和解码共用循环头

| 阶段 | 解码 | 编码 |
|---|---|---|
| Init | 在进入位置求声明的上下限 | 求声明上下限，取得有限 Iterable 快照并检查项数，令 `lo = hi = len(snapshot)` |
| Take | 按需保存元素起始位 | 另取 `snapshot[n]` 作为输入 |
| Body | 产生一个解码候选 | 写出一个候选并保留当前路径上的值 |
| Append | 记录候选及新前缀长度 | 记录新前缀长度和后续表达式需要的候选信息 |
| Finish | 交出列表候选，检查整个 Repeat 的约束 | 检查集合约束和实际写入长度 |

精确次数的解码和普通编码都会得到 `lo == hi`。第二条边永远不会被选中，循环头无需保存停止路径。元素内部仍可保存选择点，开头的 Frame 就是在第二次进入 Body 时回溯。

下面用简化的块列表说明 Frame 的编码过程。为了便于阅读，合并了记录操作、上下限检查和单纯的跳转，略去不可达的停止备选。实际输出以 `print(graph(Frame, encoding=True))` 为准。方括号内是出边条件，未标注的边无条件通过。

```text
0  SET count ← input, SET buffer(pos, 8) ← count, ADVANCE 8  → 1
1  seq = Snapshot(input.items)               → 2 [len(seq) == count]
2  start = pos, prefix = EmptyList()          → 3
3  n = Count(prefix)                         → 4 [n < count, commit]  → 8
4  x = seq[n]                                → 5                      → 6
5  SET item ← x, SET buffer(pos, 8) ← item, ADVANCE 8        → 7
6  SET item ← x, SET buffer(pos, 16) ← item, ADVANCE 16      → 7
7  prefix = Append(prefix, item)             → 3
8  items = Finish(prefix)                    → 9 [pos - start == 24]
9  Return
```

第 4 块的两条箭头表示同一个块的有序出边。若第 8 块检查失败，恢复到第 4 块的第二条边，直接进入第 6 块。此处 `x` 和 `prefix` 都要恢复到当次选择时的值。从这个例子就可以看出，分析一个值是否还需要保留时，也要检查恢复入口会用到哪些值。

**两个边界情况**

- 对声明中无上限的 Repeat，Body 到 Append 的边要求 `pos > item_start`。零消耗会先重试 Body 内的其他候选，再尝试停止。编码用快照确定次数后也保留这条检查。
- `* OPTIONAL` 交出单值或 `None`，用一次选择实现。解码先试元素，再试缺席。编码按输入是否缺失或为 `None` 分派。`* Repeat(0, 1)` 仍使用列表循环。

### 两种回溯共用一个栈

```python
from structjit import MANY, Struct, UInt8


class Tail(Struct):
    fields = [
        'items' / UInt8 * MANY,
        'end' / UInt8 << 255,
    ]


assert Tail.decode(bytes.fromhex('01 02 ff')).items == [1, 2]
```

Tail 的循环先把 `ff` 也读进列表。继续读第四项失败后，恢复到三项时的停止边，尾字段仍读不到数据。再次回溯，恢复到两项时的停止边，尾字段读到 `ff`。整个过程没有重读前两项。

| 例子 | 保存位置 | 恢复时的状态 | 下一步 |
|---|---|---|---|
| Frame 编码 | Body 内第二项的选择点 | 位 16，已有一项，当前输入为 2 | 尝试 UInt16 |
| Tail 解码 | Head 的停止路径 | 位 16，已有两项 | 交出前两项，尝试尾字段 |

停止路径先入栈，元素内部的选择点后入栈，后者优先恢复。搜索图确定下一条边的位置和尝试顺序。[Python 搜索器](implementation.md#共享回溯栈) 在首次写入时记录旧值。[LLVM 生成器](llvm-search.md#候选值与恢复点) 根据实际的变量读写计算每个恢复入口所需的变量。例如停止内层循环时，要恢复内层计数和仍在使用的外层变量。已退出的内层循环不再需要自己的上下限。

每个子 Struct 保留独立函数。同一子图可被多处调用，每次调用有自己的字段槽和起点。子图交出候选后，若内部还有检查点，父图保存恢复该调用的入口。子图只操作本次调用栈底以上的记录。

## 构图后的约束优化

[optimizer](../src/structjit/optimizer.py) 在构图完成后运行。LLVM 的 Layout 收集所有可达图，改写结束后再计算缓存指纹。原始图保持不变，Python 参考执行器继续使用原图。每张图都携带编解码共用的 `Graph.constraints`。优化器调用 `Graph.constraints.solve()` 获取范围。每个 Repeat 独立推导次数上下限、入口检查和每个元素完成后的检查。入口检查放在 INIT 后，后缀检查放在 `Graph.ends` 指向的元素提交位置。拆分基本块时同步更新这些位置。

```python
from structjit import MANY, Bytes, Struct, UInt8, UInt16, this
from structjit.ir import graph
from structjit.optimizer import analyze, optimize


class Data(Struct):
    fields = [
        'n' / UInt8,
        'items' / (UInt16 * MANY)[this.n],
        'tail' / Bytes(1024),
    ]


raw = graph(Data)
print(analyze(raw).fields[1])
print(raw)
print(optimize(raw))
```

### 区间和双向传播

[声明分析器](../src/structjit/analysis/binding.py) 在绑定字段时记录赋值、布局和检查。分析时为每个声明位置分配一次结果槽编号。两个方向的构图器都从 `field_sites` 取得字段编号，从父槽的 `Result.parts` 取得分支和循环元素编号。独立 Assert 不占槽。`Graph.results` 和 `Graph.shapes` 直接引用共享摘要中的表。摘要只包含已绑定的表达式、结构信息和直接子结构摘要，不保留声明节点、类对象或默认工厂。

[约束求解](../src/structjit/analysis/constraints.py) 分两个阶段进行。构图前按依赖传播可安全使用的公式，为回填和布局调度服务。首次调用 `analyze(graph)` 或 `optimize(graph)` 时，按子结构先于父结构的顺序进行双向区间传播。求解器沿用声明阶段的 `Shape`，当子项的范围变化时才重新计算外层 Choice 或 Repeat 的范围。两个方向的图共享这次求解的 `Facts`。普通 Python 编解码和关闭优化的 LLVM 路径均可跳过双向求解。

字段的值、起点、终点、位长和元素数分别使用非负整数区间，未知上界为正无穷。[Solver](../src/structjit/analysis/domain.py) 用区间交集收紧加法、乘法、等式和不等式的各个操作数。达到迭代预算就保留当前保守范围。`feasible=False` 表示已经证明矛盾，`True` 仅表示尚未发现矛盾。未支持的表达式继续由执行器求值。

- 相邻字段共享起点和终点。结构的总长限制可以反向限定中间字段和前序计数。例如首尾各占 8 位，中间是 `UInt16 * this.n`，结构最多 22 字节，得到 `0 <= n <= 10`。
- Choice 取分支长度的区间包络。不同迭代可以选择不同宽度，列表总位长介于次数乘以最小、最大元素宽度之间。分支或元素内部的断言不会直接约束整个结构。
- 对 Choice 的每个分支和 Repeat 的元素，独立收紧可证明的局部约束。条件未必激活，所以局部求解无法反向修改外层字段。子结构只向调用方传递长度区间，父结构无需先构建子图。
- `n << sizeof(this.items)` 统一建立 `n.value × 8 = items.size`。拿到完整候选后，编码执行赋值或回填，解码检查从报文读取的 n。对于必须求值的 `sizeof`，成功路径还要求对应跨度为整字节。

例如 `max_len = 7` 的结构包含一个字节的 n 和四个可选择 UInt8 或 UInt16 的元素。由总长上限可知元素合计占 32 至 48 位。若 n 赋值为元素的总字节数，两个方向都能推导出 `4 <= n <= 6`。编码时省略 n，前三项若都写了 16 位，第四项即使只占 8 位也会超长。这条路径可以在访问第四项前回溯。

### 改写与限制

[optimizer.py](../src/structjit/optimizer.py) 保留原有断言和有序出边。`Measure.bounds` 描述可能范围，`Measure.formula` 单独保存可替换的表达式或常量。直接等值检查 `UInt8 == 3` 成功后，后续 Bytes 和 INIT 可以使用常量 3。将 `Assert(this.n == 3)` 放在读取载荷之后，求解器同样得到单点区间，但读取时仍使用 `this.n`。由未来约束推得的值域只能用于提前拒绝不可能完成的路径，不能替换原本需要验证的输入。

解码时，对可安全提前检查的图，在字段交付后插入必要的值域条件。在示例中，`n` 以字节为单位，元素宽度为 16 位。原来的无界循环改为上下限均为 `this.n // 2` 的循环，并在进入循环体之前检查 `this.n % 2 == 0`。对于变宽元素，设已消费 s 位、已完成 i 个元素、允许的次数范围为 [L,H]，元素宽度为 [a,b]。精确长度为 N 位时，继续搜索至少要求下列条件成立。

```text
s + (H - i) × b >= N
s + (L - i) × a <= N
```

第二条在 i 大于 L 时只是较宽松的必要条件，最终仍由原断言验证。生成表达式时把负项移到另一侧并检查整数范围。当前仅使用声明、已有长度表达式和子图摘要，未把运行时输入总长引入 Expr。只要能证明路径无法成功，就允许跳过其余操作。例如首字段已经违反必要条件时，可以直接回溯，跳过后续的下标访问。实际执行的访问越界仍会报错。

- 解码时，`n << sizeof(this.items)` 直接提供目标长度。调度器把循环入口时已经就绪且可安全移动的长度操作数记录在 `Graph.loop_limits`。需要测量前序字段时，记录终点也在该位置绑定。
- 编码时，在 INIT 按原有顺序获得输入快照，实际元素数同时充当 L 和 H。普通长度字段使用已经读到的值。对于直接的 `n << sizeof(this.items)`，只有显式提供的整数 n 才能作为独立的长度提示。缺失时仍可用结构总长等约束收紧搜索范围，按有序搜索选择首个成功候选。两种情况最终都执行原来的赋值与校验。
- 编码剪枝目前只覆盖无符号整数选择。`input_hint` 直接读取头部的原始输入。剪枝使用位宽区间和快照中的元素数，无需扫描剩余元素的类型。已取得的快照在回溯时复用。

用 `uv run --locked python benchmarks/constraints.py` 对比原图与优化图的 LLVM 入口。脚本在计时前对照参考结果，排除编译和链接，报告 7 轮中位数。数据包含全短分支、混合宽度、全长分支和无效输入。`all long` 与 `all long + sizeof` 使用相同的输入和长度约束，后者额外声明整数赋值 `n << sizeof(this.items)`，可用来检查引入长度校验后能否保留 Repeat 剪枝。`bounded, no n` 省略头部输入，用整个结构的最小长度限制 12 项的搜索。全短分支首条路径就能成功，额外检查可能导致小幅下降。测试见[分析与改写](../tests/test_constraints.py)和[原生差分验证](../tests/test_optimizer_native.py)。

## 依赖调度

[expressions.py](../src/structjit/analysis/expressions.py) 定义编译期的 `Ref(index, attr)`。每个 Struct 有自己的索引，index 是本层 Graph.fields 的下标。分支和元素另有 Site 编号。属性区分输入、逻辑值、起点、位长、重复次数和分支编号。相同的 Ref 在不同调用或重试中可以有不同的运行时值。

`Expr` 保留运算。对 `this.a + this.b` 提取两个 VALUE 依赖，对 `sizeof(this.a)` 只提取 SIZE 依赖。输入可以用于一致性检查，不能单独发布赋值目标的 VALUE。`SET` 保持原有目标和来源，`buffer` 仍描述实际读写区间。依赖表只在 Python 构图和优化时使用。

### 1. 在 Python 中绑定引用

每个表达式的使用位置都要记录。即使两处使用同一个 Expr 实例，也可能读取不同的候选或位置。

| 表达式 | 在 IR 中绑定到 |
|---|---|
| `this.count` | 当前 Struct 中 count 字段成功交付的值 |
| 元素上的 `value` | 本次 Body 产生的候选 |
| 元素上的 `i` | 当前 Struct 内最近一层普通 Repeat 的元素下标，从 0 开始 |
| Repeat 上的 `value` | Finish 交出的完整前缀 |
| `pos` | 求值位置的位游标减去本次 Struct 的起点 |
| `branchof(this.size)` | Choice 当前选中分支的编号，从分支变量读取 |
| `countof(this.items)` | Repeat 本次完成的元素数量，LLVM 从 FINISH 提交的计数读取 |
| `bitsizeof(this.items)` | 当前候选实际占用的位数，由字段起止位之差算出 |
| `sizeof(this.items)` | 当前候选实际占用的整字节数，不足整字节时回溯 |

这些 Expr 直接读取当前路径的变量，不需要额外的操作和测量槽。字段按顺序连续排列，所以字段的终点等于下一字段的起点。构图时若下一字段已进入，两个长度表达式都绑定其下标，否则使用当前游标。这也适用于两个字段之间的独立 Assert。Padding 和 Align 各自占据独立位置，因此不会计入前一字段的长度。回溯时即使失败路径留下后续字段的旧值，也不会影响边界选择。

嵌套引用沿调用结果逐层绑定。例如 `this.header.length` 先定位当前调用的 header 槽，再取子结构内的 length 槽。匿名分支和循环体只需要内部结果槽。编码输入、应用默认值后的候选、候选实际写出的跨度也要分别表示。

### 2. 同时记录引用、执行顺序和作用范围

以 Frame 为例，下面列出部分定义和使用位置。

| 产生位置 | 产生的值 | 使用位置 |
|---|---|---|
| count 字段成功出口 | `count.value` | Init 的次数上下限 |
| Init | `items.start`、`lo`、`hi` | Finish 的长度检查、Head 的次数判断 |
| Init 或上一次 Append | 当前前缀和 `n` | Head 的条件、Take 的输入索引 |
| Body 的两个分支 | 当前路径选中的元素 | Append |
| Finish | `pos - items.start` | 通往下一字段的条件 `== 24` |

位流读写依照字段顺序连接。每个位置相关的操作读取进入它的游标，产生后继使用的游标。条件分支只使用选中路径产生的值。到达循环头时，第一次使用初始前缀，后续使用上一轮的前缀。

因此只对同一执行范围内、同一次迭代必须完成的计算做拓扑排序。循环回边、恢复路径和互斥分支分别处理。若计算在当前路径上必须先取得自己的结果才能执行，才报告依赖环，并列出相关字段、属性和表达式。移动计算要保持条件短路、候选顺序和回溯后的取值。多个错误并存时不保证异常顺序。

一个直接的用途是确定检查点需要保留哪些结果。第 4 块选择 UInt8 后，即使正常路径不再使用 `x`，第 6 块仍会读取它。分析出这条依赖后，可以保留 `x` 或者保留能安全重取它的快照与索引。不能依赖跳转前的 LLVM 局部临时值在恢复入口仍然可用。

### 3. 依赖可以决定插入哪些操作

[赋值规划](../src/structjit/ir/assignment.py) 在构图时处理显式 `<<`，不从相等断言猜测用户要写入的值。所有输入共用同一张编码图，显式传值需要一致性检查，也能在满足条件时帮助剪枝。解码始终读取实际值，等右侧表达式所需的最后一个字段产生候选时再验证。

- 常量可以复用缺失输入的取值机制，并额外生成相等检查。普通 `default=` 不生成检查。
- 前序字段和可从输入求出的字节串长度、重复元素数可以直接用于整数 SET。提前求出的值仍会对实际候选进行校验。
- 依赖后续候选时先执行 ADVANCE，待最后一个依赖就绪后再执行两条 SET。分支内声明的赋值由 `branchof` 条件控制，只在对应分支选中时生效。

例如 `'size' / UInt16 << sizeof(this.items)`，其中 items 由不同位宽的元素组成。

```text
SET @0.start ← pos @0
ADVANCE 16 @0
  → 编码 items 的一个候选
  → SET @0.value ← assigned(sizeof(@1.start, pos)) @0
  → SET buffer(@0.start, 16) ← @0.value @0
  → 检查 items 的长度约束并继续
```

第一条 SET 计算并校验头部字段的候选，第二条 SET 从头部字段的起点变量取位置。每次都对当前候选重新计算、检查范围与原始输入，覆盖预留区并更新当前路径上的字段值。失败后可以直接回到 items 内部的选择点。新路径在允许读取 size 之前必然重新执行两条 SET，因此无需保存旧字节。若必须提前读取未就绪的 size，构图就拒绝该依赖。见[跨子图恢复、位级覆盖和扩容测试](../tests/test_assign.py)。

### 4. 多级回填

构图器在处理赋值时收集直接依赖。每个待执行操作分别登记到尚缺的属性下，属性就绪时只通知相关操作。最后一个依赖就绪后操作进入按声明顺序排列的队列。执行一次回填可以让其他操作就绪，直到队列为空。解码按布局读取实际值，在表达式可求值时执行检查。

```python
class Header(Struct):
    fields = [
        'a' / UInt8 << this.b,
        'b' / UInt8 << this.c,
        'c' / UInt8,
    ]
```

以“生产者 → 消费者”为方向，先收集每个赋值的直接引用。由 `c.value → b.value → a.value` 即可得到完整的调度顺序，无需在每个 Expr 中保存传递依赖。对每个字段分别记录输入、位宽、起点、值及其写入。顺序布局仅要求当前位置的起点和位宽已知。位宽已知且值尚未就绪时用 ADVANCE 预留，保留原始输入供显式值校验。

```text
SET @0.start ← pos @0
INPUT a @0
ADVANCE 8 @0
SET @1.start ← pos @1
INPUT b @1
ADVANCE 8 @1
INPUT c @2
SET @2.value ← @2.input @2
SET buffer(pos, 8) ← @2.value @2
ADVANCE 8 @2
SET @1.value ← assigned(@2.value) @1
SET buffer(@1.start, 8) ← @1.value @1
SET @0.value ← assigned(@1.value) @0
SET buffer(@0.start, 8) ← @0.value @0
```

上面的 `@2.value` 表示 c 的当前候选，`@1.value` 表示刚刚回填到 b 的值。当前活动候选仍为 c，所以第二次回填要显式读取 b。每个位置按拓扑顺序执行全部已就绪的赋值与相应检查，再进入下一位置。重试 c 时重新执行受影响的回填。只有显式声明 `<<` 的字段才允许自动计算，普通 `==` 保持检查语义。

若赋值可以直接从输入求出，构图时会使用 `countof` 对应的序列快照或直接 Bytes 的输入长度。混合表达式的其他依赖就绪后，如果某个必经字段的布局需要这个值，也可以按需取输入测量值并保留对实际结果的检查。分支和循环体不触发这种提前发布，因为它们可能根本不会执行。

编码构图遇到 `a.value → b.value → a.value` 或 `n.value → items.size → items.count → n.value` 会拒绝并给出依赖路径。即使用户提供了 a，也不会改变构图结果。解码时 a 和 b 都能从报文中读到，可以分别校验。当前的前向赋值限于具名定宽整数和直接 Choice 分支，分支内的回填由 `branchof` 保护。每次调用或重试使用当前路径的记录。

**与搜索剪枝的关系**　解码时，值域和位对齐信息可以提供提前拒绝路径的必要条件。编码时，只有在输入快照已取得且目标长度独立已知时，才能用剩余元素个数和位宽范围排除不可能的候选。若目标长度来自当前候选自身的 sizeof，且没有显式输入或其他约束，就没有独立的长度目标。

### 5. 赋值和断言分别等待

把上例的 b 改成 `'b' / UInt8(assign=this.c, match=value == this.a)`。写入 b 只需要 c，写入 a 需要 b，而检查需要同时拿到 a 和 b。若把检查当成 b 的生产条件，就会得到一个假环。现在构图器按顺序发出写入 b、写入 a、检查两者相等三步。

可以把 Struct 的成功出口理解为当前路径所有激活断言的逻辑与。实现复用赋值队列和已有的成功边。断言只消费属性，不发布任何属性。最后一个依赖就绪时就检查，尽早排除失败路径。构图结束前必须清空等待队列，因此无需新增 END 操作或在运行时维护断言列表。

调度队列中只有两种任务。它们都在 Python 构图阶段消耗，LLVM 仍然只接收原有的 SET 和条件边。

| 任务 | 等待条件 | 就绪后的处理 |
|---|---|---|
| `Patch` | 写入表达式需要的属性 | 生成两条 SET。该字段所有可能分支的写入都安排好后，发布 VALUE |
| `Check` | 当前路径上表达式需要的属性 | 在成功边上检查条件，失败时回溯 |

调度器使用字段索引和结果类型判断哪些属性就绪。列表发布 COUNT，选择发布 BRANCH。整数预留时的 ADVANCE 与后续回填的 SET 共享同一个 Wire。直接写入的字段在候选完成时发布 VALUE。布局、后续赋值和断言都通过同一属性使用它。分支的回填只影响本分支的候选检查，汇合后的读取才需要等所有分支。调度器不再维护“已提前写入但尚未校验”的字段集合。

具名字段上的 `value` 延迟后改读该字段的变量。直接分支的检查加上 `branchof(this.x) != 分支编号` 作为短路条件，可缺席节点通过 `absent(value)` 跳过未激活的检查。这个判断只读取候选是否缺席，嵌套的 Choice 和字节串也能使用。外层回溯后会在新路径上重新判断。需要保留原游标、元素下标、重复元素或更深分支现场的检查暂时只允许原地执行。

### 6. 构图前的静态推导

[声明分析器](../src/structjit/analysis/binding.py) 在首次构图时为每个 Struct 生成一份 `StructAnalysis`，供编码和解码共用。声明冻结后，每个结构只保存直接子结构，按自底向上顺序使用子结构的总位宽。深度为 n 的单链只需要 n 条子结构引用。改变字段或长度限制时，定义一个新子类即可获得独立的分析结果。

- `ExprOp` 统一表达式操作符。`walk`、`rewrite` 和 `structural_key` 分别用于遍历、按子树替换和比较结构。`references` 按首次出现顺序收集依赖。例如 `sizeof(this.x)` 只依赖 x 的位长。
- 同一个 Struct 内复用同一表达式时，共享一份 `ExprInfo`，保存已绑定表达式、引用、上下文和推导结果。[ExprScope](../src/structjit/analysis/expressions.py) 仍逐处检查成员、下标和类型。构图器按实际执行位置绑定游标、元素下标和候选记录。
- `Shape` 与 `Graph.results` 的编号一一对应。固定整数贡献位宽，等宽 Choice 保留共同宽度，Repeat 结合元素位宽和次数。若所有成功候选的结果相同，就把常量通知给直接使用它的字段，直到队列清空。图中只保存不可变的分析结果，优化和 LLVM 生成都无需遍历声明。
- 后续布局要读取某个字段的值时，所有可能到达这里的路径都必须已经产生该值。单个分支或可能执行零次的循环体无法保证这一点。当前调度器不会推理不同条件之间的逻辑等价性。

```python
class Packet(Struct):
    fields = [
        'n' / UInt8 << (this.flag + countof(this.xs)),
        'flag' / UInt8,
        'body' / (Bytes(this.n) @ this.flag | UInt8),
        'xs' / UInt8 * 2,
    ]
```

这里每条成功路径的 xs 恰好有两个元素。编码可在取得 flag 后计算 `flag + 2` 并按 UInt8 的范围检查，再进入 body。原始声明保持不变，xs 仍须编码两个元素，用户提供的 n 仍须与结果一致。换成 `UInt8 * MANY` 后次数未知，单个分支不能发布供兄弟分支共享的测量结果，这种布局仍会在构图时报错。

构图前先化简表达式，再按实际依赖调度。编码的 `SET value ← assigned(expr)` 在计算结果就绪时检查位宽和显式输入。解码从报文读取字段，在表达式就绪时校验。即使定长已知，后续载荷仍须满足自己的长度和数量约束。动态计数如果需要较早的输入快照，构图器会保留这条数据来源，避免引入对更晚字段的依赖。

```python
class Frame(Struct):
    fields = [
        'n' / UInt16 << sizeof(this.words),
        'm' / UInt16 << (this.n + 1),
        'count' / UInt8,
        'body' / Bytes(this.m),
        'words' / UInt16 * this.count,
    ]
```

读到 count 后即可计算 `count * 2`，校验并写回 n。发布 n 的 VALUE 会唤醒 m 的回填，随后 body 就能使用 m。若显式输入的 n 或 m 与计算结果冲突，当前路径会在读取 body 和 words 之前失败。

[共享算术推导](../src/structjit/analysis/domain.py) 处理有非负范围证明的加法、乘法和整字节换算。整除、取模和部分位运算也可推导范围，在结果确定且求值安全时折叠。除数为零或结果可能越界时保留原表达式。展开超过 32 个操作数时只保留区间，继续使用运行时测量。目标位宽在写入时检查，因而可以一次构图。仍然无法满足的布局依赖会报告字段路径。见[静态推导与延迟断言测试](../tests/test_static.py)。

运行 `uv run --locked python benchmarks/scheduling.py` 可分别观察首次声明分析（Analyze）、含分析的首次编码构图（First）和双向构图（Both）、复用分析结果后的编码构图（Warm）、首次原生编译和热编码耗时。脚本还会测量 20、40、80 层嵌套结构的首次分析时间和直接子结构引用数量。构图前的推导由 Python 与 LLVM 共用，关闭后续图优化也会执行。比较这一步的开销时应在不同版本上运行同一个脚本。

## 交给 LLVM 的内容

Python 完成前序字段绑定和片段连接。生成 LLVM IR 时，后端给可恢复的出边分配编号，将一个出边列表依次编译成条件跳转。每条允许重试且有后继的边，在进入目标前保存状态和恢复编号。失败入口弹栈并按编号跳转，目标是下一条边的判断位置。

| Python 构图阶段决定 | LLVM 后端负责 |
|---|---|
| 候选顺序、锁定范围、何处保存备选路径 | 分支指令、检查点读写和恢复跳转 |
| Repeat 的入口、循环体、停止条件和前缀关系 | 访问输入、更新计数和解码结果、执行跳转 |
| 前序字段引用绑定、条件的求值位置 | 数值操作、内存访问、CPython 调用和错误传播 |
| 子图的调用与恢复关系、选中路径的结果布局 | 原生函数调用、引用生命周期和最终对象构造 |

### 回归验证

[搜索 IR 测试](../tests/test_search_ir.py) 覆盖图的结构、缓存、动态次数和跨层恢复。[逐步回溯示例](../examples/backtrack.py) 打印实际读取位置，[原生编解码示例](../examples/llvm_decode.py) 打印声明树和搜索图。

有两个容易漏掉的对照用例。

1. **字节数无法确定元素数。** 把 Frame 的 count 字段删掉，次数改为 `MANY`，保留 `[3]`。编码 `[1, 2]` 得到 `01 00 02`，按相同分支顺序解码首先得到 `[1, 0, 2]`。这符合有序搜索语义，验证时要比较首个完整候选。
2. **次数表达式的求值位置影响结果。** 在一个 UInt8 后声明 `'items' / UInt8 * (pos // 8)`，输入 `07 01`。旧版 LLVM 解码器在循环头重新计算次数，读完一项后要求两项，最终失败。现在 Python 和 LLVM 都在 Init 求得次数 1，成功读出 `[1]`。若回溯到 Repeat 之前并从新位置重新进入，应再次执行 Init。

## 自定义 Node 的可行方向（尚未实现）

可以让用户在构图时组合既有节点，或提供生成 Expr 的值转换函数。对于线上格式为一个 UInt8、对象属性为秒数的 TimeCode，仍由 UInt8 提供位宽、边界检查和读写，用户只描述两种值之间的转换。

- 解码在读取无符号码值后查常量表，得到秒数。后续 `value`、`this.duration` 和最终对象应看到相同的逻辑值。
- 编码在有序秒数表中查找第一个大于等于输入的条目，交给 UInt8 写入其索引。先检查类型与范围，明确 NaN、无穷大、负数和超范围输入的行为。
- 需要区分线上整数与逻辑浮点数的类型、取值范围和装箱方式。常量表和转换表达式应参与编译缓存指纹。还需要约定编码时引用原始输入或量化后的逻辑值。

如果将来开放更通用的构图接口，构图器应验证访问范围和候选生命周期。特别是每条进入读写的路径都要先确定对应位段，延迟写入的目标也须在该路径上存在。只靠当前的 Op 元组不能证明这些条件。
