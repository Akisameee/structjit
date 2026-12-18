# Struct 与 fields 字段声明设计

本文记录 [Python 参考实现](../src/structjit/python/search.py) 的声明方式。执行 `uv run --locked python examples/search.py` 可查看[示例](../examples/search.py)的语法树和往返结果。另见[实现说明与待定问题](implementation.md)。

## 结构、字段与表达式

- **Struct** 描述一个二进制结构。`fields` 是唯一的声明入口，按顺序紧密读写，无需指定偏移量。
- **Field** 只保存 `name` 和 `node`。`'x' / UInt8` 产生不可变的 Field，其 `node` 引用 `UInt8`。组合时 Field 负责处理名称，运算委托给节点。
- **Node** 保存操作、后置断言、赋值和默认值。`UInt`、`Int`、`Bytes`、`Padding` 和 `Align` 都是 Node 的子类。`UInt8 * MANY` 产生一个 `RepeatNode`，保存元素节点和重复范围。`ChoiceNode` 的每条边是有序的 `(condition, node)` 对。每个 Struct 类本身就是一个节点，进入子结构时使用独立的字段作用域。
- **Assert** 表示单个约束。独立 Assert 在 `Struct.fields` 中保留为 Assert，构图时直接生成条件边，不占字段槽。Padding 和 Align 也允许匿名。三者均不写入对象属性。
- **Expr** 描述编解码时的计算。`this` 是符号上下文，`this.value` 引用当前结构的 `value` 字段，`this.header.flags` 引用嵌套字段。类定义阶段构建表达式树，运行时在搜索到该节点时求值。独立的 `value` 表示当前候选。

### 类型与复用

| 写法 | 含义 |
|---|---|
| `'size' / UInt16` | 名为 size 的 16 位无符号整数 |
| `'flags' / UInt(4)`、`'delta' / Int(13)` | 指定任意正整数位宽 |
| `'port' / UInt16(endian='little')` | 指定小端字节序 |
| `'version' / UInt(4, default=1)` | 构造实例时未提供该字段则采用默认值 |
| `'data' / Bytes(this.size)` | 读取指定字节数，结果是一个 `bytes` |
| `'data' / UInt8 * this.size` | 读取指定元素个数，结果是整数序列 |
| `'header' / Header` | 具名嵌套，保留子结构类型、方法和独立作用域 |
| `*Header.fields` | Python 展开语法，只复用字段及其表达式，字段属于当前结构 |

`UInt8` 是 `UInt(8)` 的简写，`Int` 同理。用 `'name' / UInt(n)` 表示具名的任意位宽整数。`Child(...)` 用于构造实例。默认大端、高位在前。小端整数从最低有效的整字节开始写，最后写不足 8 位的高位部分，各段内仍然高位在前。例如 12 位的 `0xDBC` 按 `BC D` 写入。有符号整数用补码。顶层结果必须占完整字节，需要时显式添加 `Align(1)`。

### 名称规约

- `'x' / A` 返回改名后的不可变描述，只覆盖最外层名称。原来的 A、被引用的 Struct 类和内部成员均不修改。`'x' / ('old' / UInt8)` 的结果叫 x。构造节点和追加约束时均不接受字段名。
- 每次执行 `A | B` 时合并两边的名称。相同名称保留，一侧为 `None` 时取另一侧，两侧均为空时保留 `None`。两个不同的非空名称立即报错。外层 `/` 无法修复已经失败的内层运算。
- `@`、`&`、比较约束和重复保留输出名。Choice 与 Repeat 内部的候选和元素可以匿名。引用 Struct 类时也需要通过 `/` 命名，Python 类名不自动用作字段名。每个 Struct 定义完成时检查其直接 `fields`，要求所有输出项有名称，且同一层不重名。子结构递归遵守同样的规则。声明时自动收集当前类和基类的属性名。字段声明及构造参数都不能覆盖这些名称，包括 `encode`、`decode`、`fields` 和用户自定义方法。Assert、Empty、Padding 和 Align 不产生属性，无需命名。
- `'length' / UInt16 @ p | UInt8` 的求值顺序是 `(('length' / UInt16) @ p) | UInt8`，合并后整个选择叫 length。命名规则不会改变文法分组。`'items' / (A | B) * MANY` 重复整个选择，`'items' / A | B * MANY` 只在右侧重复 B。
- `Padding` 和 `Align` 只能用作匿名游标操作。命名、当作列表元素或混入数据字段的候选都会报错。要保存这些位，可以改用具名整数。
- 类定义完成后，`fields`、`min_len`、`max_len` 不能再赋值或删除。要扩展布局，在子类中写 `fields = [*Header.fields, 'flags' / UInt8]`。实例属性仍可修改。

## Field 文法

下表中 `A` 和 `B` 代表字段或组合，`p` 代表条件表达式。列表中的相邻项按顺序组合。

| 声明 | 语义 |
|---|---|
| `A << x` | 等价于 `assign=x`。缺失时计算，有值时校验 |
| `A + B` | 依次处理两者，可以对整个组合施加条件 |
| `A \| B` | 按声明顺序搜索，遇到条件为真的直接候选时锁定该分支 |
| `A @ p` | 等价于 `when=p`。条件为假时跳过 A，继续检查下一候选。单独使用时允许缺席 |
| `A & p` | 等价于 `match=p`，取得候选值后判断。为假时当前路径失败 |
| `A * n`、`A * this.count` | 精确重复指定次数，单位为元素 |
| `A * MANY` | 零次或多次 |
| `A * SOME` | 一次或多次 |
| `A * OPTIONAL` | 零次或一次，结果是单个值或 `None` |
| `A * Repeat(m, n)` | 重复 m 到 n 次，包含两端 |
| `A[n]` | 精确消费 n 字节 |
| `A[m:n]` | 消费 m 到 n 字节，包含两端，可省略其中一端 |

重复次数统一以元素为单位。`A * 3` 等价于 `A * Repeat(3, 3)`。`MANY`、`SOME` 的下限分别为 0、1，上限均无限制。`A * OPTIONAL` 生成独立的 Choice。解码先尝试 A 再尝试缺席，输出为单值或 `None`。编码时缺少输入或输入为 `None` 就选择缺席，避免触发 A 自身的默认值。普通的 `A * Repeat(0, 1)` 仍输出序列。解码产生列表。编码接受有限的可迭代对象，字符串与映射除外，在一次搜索中以元组保存输入供回溯重用，并检查上下限或显式计数。空序列、空字节串和字段缺席是三个不同的状态。

### 字节长度与作用范围

`*` 约束元素个数，`[]` 约束所附表达式从自身起点到结束位置实际消费的字节数。下标和切片规约为 Node 的 `min_len`、`max_len` 参数。两端均可使用非负整数或在候选结束时可求值的 Expr。**上界包含在内**，例如 `A[2:4]` 允许 2、3、4 字节。

| 写法 | `min_len` | `max_len` | 含义 |
|---|---|---|---|
| `A[n]` | `n` | `n` | 恰好 n 字节，等价于 `A[n:n]` |
| `A[:n]` | 无额外下限 | `n` | 最多 n 字节 |
| `A[m:]` | `m` | 无额外上限 | 至少 m 字节，仍受父级边界限制 |
| `A[m:n]` | `m` | `n` | 至少 m 字节，最多 n 字节 |

例如 `'value' / UInt16[2]` 等价于 `'value' / UInt16(min_len=2, max_len=2)`。附加长度约束返回新描述，保留名称和原有约束。

```python
'items' / (TLV * MANY)[this.length]
'items' / TLV[:this.length] * MANY
'items' / (TLV * this.count)[this.min_size:this.max_size]
'item' / (A | B)[16:]
```

1. 整个 TLV 序列恰好占 `this.length` 字节，不含前面的长度字段。
2. 每个 TLV 最多占 `this.length` 字节，每次迭代从该元素的起点重新计算上限。
3. 恰好读取 `this.count` 项，合计字节数还须落在给定的闭区间内。
4. A 或 B 的候选必须至少消费 16 字节才能交给外层。

`[]` 优先于 `*` 和 `|`，给组合加约束时用括号明确作用范围。第一版把长度 Assert 放在所附节点的末尾。每个候选交给外层前，按实际消耗位数检查上下限。长度不符就继续搜索，不自动填充或截断。读写仍须遵守缓冲区边界。见[精确长度与上限的对照](implementation.md#3-重复的停止边界与搜索范围)。

### 条件分派与有序搜索

编解码都按声明顺序遍历当前 Choice 的直接候选，允许带条件和无条件的候选交错排列。

1. **无条件候选**。枚举它的所有结果。如果外层继续请求结果且该候选已耗尽，则检查下一项。
2. **条件为假**。跳过当前候选，不读写数据，也不在此处返回空结果。
3. **条件为真**。锁定当前候选。允许在它内部继续搜索，耗尽后结束这次 Choice。即使该候选从未匹配成功，也不能尝试同级后续候选。外层仍可回溯到进入本次 Choice 之前。
4. **隐式 Empty**。仅当最后一个直接候选带有 `when` 时，在整条候选链末尾补一个无条件的 Empty。抵达它时，在原位置产生一次缺席结果，属性值为 `None`。它不消耗位，也不计作无界重复的一次有效迭代。

单独的 `A @ p` 等价于 `A @ p | Empty`。当 p 成立但 A 失败时，锁定规则使 Empty 不可达。`A * OPTIONAL` 则允许 A 失败后选择缺席。

**合并时的 Empty**　单独的 `A @ p` 先生成含隐式 Empty 的 Choice。后续通过 `|` 扩展同一条分支链时，会移除临时的 Empty，按合并后的最后一个条件重新决定是否补齐。因此 `A @ p | B` 不会在 B 之前匹配空值。

```python
'length' / UInt16 @ (this.flags & 0x08) | UInt8
'item' / A @ p | B @ q | C | D
```

第一例中标志置位时只读写 16 位长度，即使输入截断也不尝试 8 位。第二例中，只有 p、q 均为假时才搜索 `C | D`。两例的末尾都有无条件候选，均不补 Empty。

`A @ p | B | C @ q` 的末尾带有条件，补 Empty 后的候选顺序如下。箭头表示外层继续请求结果且前一候选耗尽。

| p | q | 可访问的候选 |
|---|---|---|
| 真 | 无须求值 | A |
| 假 | 真 | B → C |
| 假 | 假 | B → Empty |

`(A | B) @ p` 控制整个组合的出现，与 `A @ p | B` 的作用域不同。多处无条件选择可能增加搜索开销。多个解释都合法时，结果取决于声明顺序，协议应提供足够的判别信息。见[相同字节对应不同输入的例子](implementation.md)。

### 默认值、赋值与回填

| 声明 | 编码时省略 | 显式给值或从报文读到值 |
|---|---|---|
| `UInt8(default=7)` | 使用 7 | 接受其他有效值 |
| `(UInt8 * MANY)(default_factory=list)` | 每个实例创建独立的空列表 | 直接使用传入值 |
| `UInt8 == 7` 或 `UInt8(eq=7)` | 缺少输入，当前路径失败 | 必须为 7 |
| `UInt8 << 7` 或 `UInt8(assign=7)` | 写入 7 | 必须为 7 |
| `UInt8 << sizeof(this.data)` | 写入 data 实际占用的字节数 | 必须等于这个字节数 |
| `UInt8 << bitsizeof(this.data)` | 写入 data 实际占用的位数 | 必须等于这个位数 |
| `UInt8 << branchof(this.item)` | 写入 item 选中的分支编号 | 必须等于这个编号 |
| `UInt8 << countof(this.items)` | 写入 items 的元素个数 | 必须等于这个个数 |

同一节点只能赋值一次，`default=`、`default_factory=` 与 `assign=`（或 `<<`）互斥。直接字段的默认值在构造时可见。赋值在编解码期间生效，编码不会把计算结果写回输入对象。省略指未提供该字段，显式传入的 `None` 仍是输入。检查不通过只淘汰当前路径。所有路径都失败才抛出 `EncodeError` 或 `DecodeError`。

**只要能确定当前候选无法成功，编解码器就可以立即回溯。** 已经执行的表达式、迭代器或工厂抛出的异常会直接传播。被剪掉的路径可能根本不会读取后续输入。多个错误并存时，不保证报错顺序，Python 和不同优化级别的 LLVM 也可能报告不同的错误。

```python
from structjit import Struct, UInt8, UInt16, sizeof, this


class Packet(Struct):
    fields = [
        'n' / UInt8 << sizeof(this.words),
        'words' / UInt16 * 2,
    ]


def broken():
    yield 1
    raise RuntimeError('broken')
```

words 固定占 4 字节。`bytes(Packet(n=3, words=broken()))` 在校验 n 时就会抛出 `EncodeError`，无需消费迭代器。传入 `n=4` 后，编码器会读取 words，此时 `RuntimeError` 直接传给调用者。

`default=` 复用给定的对象。列表等可变值使用无参工厂，以免实例之间共享对象。

```python
from structjit import MANY, Struct, UInt8


class Batch(Struct):
    fields = ['items' / (UInt8 * MANY)(default_factory=list)]


a, b = Batch(), Batch()
a.items.append(42)
assert b.items == []
assert bytes(a) == b'*'
```

直接字段在构造实例时按需调用工厂。显式传值（包括 None）和解码都不会调用工厂。对于分支内的默认值和直接传给编码器的映射，仅在需要缺失的输入时求值。一次 Struct 搜索内，同一声明位置的前向计数、实际编码和回溯共享结果。每次进入新的子结构都会建立独立的作用域。工厂异常直接传播。

```python
from structjit import Bytes, Struct, UInt8, UInt16, countof, sizeof, this


class Block(Struct):
    fields = [
        'magic' / Bytes(2) << b'SJ',
        'count' / UInt8 << countof(this.items),
        'size' / UInt16 << sizeof(this.items),
        'items' / ((UInt8 | UInt16) * this.count)[this.size],
    ]


obj = Block(items=[1, 258])
raw = bytes(obj)
assert raw == bytes.fromhex('53 4a 02 00 03 01 01 02')
assert Block.decode(raw).size == 3
```

`countof` 读取直接 Repeat 字段的元素数。内置 `tuple` 直接使用原对象。其他可接受的输入按对象身份缓存元组快照，提前计数、正式编码和回溯共用它。列表在首次访问后被修改也不会改变快照。`sizeof` 读取同一 Struct 中具名字段在当前路径上占用的字节数，包含嵌套结构内部的填充。若该字段占用的位数不能被 8 整除，当前候选失败。

`bitsizeof(this.items)` 返回该路径上 items 的实际位数，适合非整字节字段。两种长度函数也能直接接收定长整数、定长 Bytes 或定长 Padding 声明，立即返回 Python 整数。例如 `bitsizeof(UInt(13))` 为 13，`sizeof(UInt16)` 为 2。`sizeof(UInt(13))` 在声明时抛出 `ValueError`，不会向上取整。动态声明应通过 `this.field` 查询已选候选。

上例中元素数提前可知，元素宽度要等到分支选定才知道。编码先为 size 留出 16 位，items 每产生一个候选就计算实际长度、检查显式输入和取值范围，再覆盖这 16 位。外层回溯可以再次改变元素宽度。直接的 `Bytes(this.length)` 配合 `'length' / UInt8 << sizeof(this.data)` 时，可先从输入字节串得到长度，无需占位。

`branchof` 读取具名 Choice 字段实际走过的分支编号，从 0 开始按声明顺序编号，包含隐式 Empty 分支。例如 `UInt8 * OPTIONAL` 在字段存在时为 0，缺席时为 1。它只读取最外层选择，不能直接查询 Repeat 内某次迭代的分支。这些函数都可用于赋值、条件和断言，回溯时读取新路径的结果。

```python
from structjit import Struct, UInt8, UInt16, branchof, this


class Tagged(Struct):
    fields = [
        'tag' / UInt8 << branchof(this.number),
        'number' / UInt8 | UInt16,
    ]


assert bytes(Tagged(number=258)) == bytes.fromhex('01 01 02')
assert Tagged.decode(bytes.fromhex('01 00 07')).number == 7
```

整数赋值接受常量和表达式，Bytes 赋值接受字节串常量。引用后续字段的赋值可放在具名整数或其直接 Choice 分支上。每个嵌套 Struct 有自己的作用域。赋值右侧不能读取自身候选 `value` 或游标 `pos`。需要延迟的值检查不能同时依赖游标位置。编码若在回填前就要读取尚未确定的值，构图会报错，例如用 `sizeof(this.items)` 计算 n 又要求 `UInt8 * this.n`。需要元素数时用 `countof(this.items)`。

多级赋值按依赖就绪顺序计算。例如下面的 b 先由 c 得到，然后 a 才能使用 b。输入对象不会被改写。

```python
class Chain(Struct):
    fields = [
        'a' / UInt8 << (this.b + 1),
        'b' / UInt8 << (this.c + 1),
        'c' / UInt8,
    ]


assert bytes(Chain(c=7)) == bytes([9, 8, 7])
assert bytes(Chain(a=9, c=7)) == bytes([9, 8, 7])
```

显式传入 a 时，校验其与计算结果相等。编码构图要求赋值依赖无环，传入 a 也不会解除相互依赖。解码时则可以直接从报文读取各字段并交叉校验。

`<<` 的含义取决于左操作数。`'tag' / UInt8 << ((this.kind << 1) | 1)` 的外层是字段赋值，内层是整数左移。位运算组合、分支与条件建议用括号明确作用范围，例如 `(UInt8 << 1) @ this.flags`。

### 比较与匹配

| 运算符 | 参数 | 约束 |
|---|---|---|
| `A == x` | `eq=x` | 等于 |
| `A != x` | `ne=x` | 不等于 |
| `A < x` | `lt=x` | 小于 |
| `A <= x` | `le=x` | 小于等于 |
| `A > x` | `gt=x` | 大于 |
| `A >= x` | `ge=x` | 大于等于 |

右侧可以是常量或 Expr。所有比较都只检查候选值。依赖旧版 `UInt8 == 7` 自动补值的声明应改用 `UInt8 << 7`。

比较有一个例外。两侧都是 Field 或 Node 时，`==` 和 `!=` 返回结构相等性的 Python 布尔值，使字段列表的 `in` 和 `index` 可用。比较两个字段的运行时值应写 `this.a == this.b`，给字段附加约束可写 `'b' / UInt8 == this.a`。

下列四项描述同一个范围。已有约束与新约束取交集，多次 `@` 同理。缺席的字段不执行 `match`。

```python
'value' / UInt8(gt=0, lt=100)
('value' / UInt8 > 0) & (value < 100)
'value' / UInt8 & (value > 0) & (value < 100)
'value' / UInt8(match=(value > 0) & (value < 100))
```

构造参数和运算符产生同样的条件分支与后置断言。常量填充值保存在对应节点上，互斥分支可以有不同默认值。结构比较和哈希使用规范化描述，避免在比较过程中把符号表达式当作 Python 布尔值。

## Expr 求值规则

每个节点只在检查自己的候选时绑定 `value`。下面两项等价。子节点将整数交给 Repeat，Repeat 将完整列表交给 Struct。只有 Struct 写入具名属性。

```python
'values' / (UInt8 > 10) * MANY
'values' / UInt8(match=value > 10) * MANY
```

把约束写在重复外层，例如 `'values' / (UInt8 * MANY) & (value != [])`，此时 `value` 是列表。在 Choice 上它是选中分支的结果，在具名子结构上它是子对象。`this.value` 始终指当前结构中已经取得的名为 value 的成员。`when` 和独立的 `Assert` 没有当前候选，使用 `value` 会触发 `NameError`。

| 用途 | 可见字段 |
|---|---|
| `when`、`Bytes` 的读取长度、重复次数 | 当前路径上先前已取得的值 |
| `match` 和比较约束 | 上述值和当前候选值。具名字段与直接分支还可以等待同层后续标量和测量值 |
| `min_len`、`max_len` | 所附节点的候选结束时已取得的值。Struct 自身的约束可以引用自身成员 |
| `assign` 或 `<<` | 同一结构内的字段及其测量值，允许在依赖就绪时回填 |
| 显式 `Assert(expr)` | 当前路径已有的值，也可以等待同层后续标量和测量值 |
| 子结构中的 `this` | 当前子结构的字段，每个重复元素拥有独立作用域 |
| 子结构中的 `parent` | 直接父 Struct 在调用前已确定的整数字段 |

表达式支持算术、移位、按位运算和比较。比如 `this.length + 1`、`this.flags >> 4`、`this.index < this.count`。操作数类型决定 `&`、`|`、`~` 的含义。

- 整数之间执行按位运算，布尔表达式之间执行逻辑运算。直接用作条件的整数按非零判真。混合时显式比较，例如 `((this.flags & 0x80) != 0) & (this.length > 0)`。
- `Field & Expr` 追加匹配约束，`Expr & Expr` 构造计算表达式。多次追加条件应当先分别转成布尔值再逻辑合取，不能把两个掩码的原始整数直接按位与。
- 禁止 Field、Node 和 Expr 隐式转为 Python 布尔值。不要使用 `and`、`or`、`not` 或链式比较 `0 < A < 100`。区间使用 `gt=0, lt=100`。
- 比较的优先级低于 `&` 和 `|`。用 `A & (this.x > 0)` 和 `(A == 1) | (B == 2)`。`@` 与 `*` 同级且左结合，`(A * MANY) @ p` 控制整个序列，`(A @ p) * MANY` 则可能原地无限重复。

### 在子结构中读取父字段

`parent.flags` 读取直接父 Struct 的 `flags`。Choice 和 Repeat 不改变这个作用域。可以把一起出现的长度和值放进一个子结构，在父结构中决定是否有内容，在子结构中选择长度字段的位宽。

```python
from structjit import Bytes, Struct, UInt8, UInt16, complie_struct, parent, sizeof, this


class Content(Struct):
    fields = [
        'length' / (
            (UInt16 << sizeof(this.data)) @ (parent.flags & 0x08)
            | (UInt8 << sizeof(this.data))
        ),
        'data' / Bytes(this.length),
    ]


@complie_struct
class TLV(Struct):
    fields = [
        'kind' / UInt8,
        'flags' / UInt8,
        'content' / Content @ (this.flags & 0x10),
    ]


raw = bytes(TLV(kind=1, flags=0x18, content=Content(data=b'abc')))
assert raw == bytes.fromhex('01 18 0003 616263')
assert TLV.decode(raw).content.length == 3
```

只装饰入口类 `TLV`。可以单独构造 `Content` 实例，但单独编解码或编译它会因缺少父结构而抛出 `NameError`。同一子结构可在多个父结构中使用。各调用方按名称绑定字段，字段在不同父结构中的顺序可以不同。

父字段必须在调用前已经得到值，包括已经完成的回填。不能跨层等待尚未完成的赋值。当前只支持直接引用整数字段，`sizeof`、`countof` 等测量仍使用 `this`。解码结果不保存父对象引用。

### 重复元素的下标

`i` 是从 0 开始的当前元素下标，可用于分支条件、匹配约束、字节长度和内层重复次数。

```python
from structjit import Struct, UInt8, UInt16, i


class Row(Struct):
    fields = [
        'values' / ((UInt8 @ (i == 0) | UInt16) * 3),
    ]


raw = bytes.fromhex('01 0002 0100')
assert Row.decode(raw).values == [1, 2, 256]
assert bytes(Row(values=[1, 2, 256])) == raw
```

第一项使用 UInt8，其余项使用 UInt16。重试同一个元素时下标不变。在 `(UInt8 * (i + 1)) * 3` 中，内层次数取自外层下标，三行各有 1、2、3 项。进入内层元素后，`i` 改为列下标。

`i` 的作用域限于当前 Struct 内最近一层普通 Repeat 的元素。Choice 和 `OPTIONAL` 沿用外层下标。独立子 Struct 不继承调用方的下标，但在调用处添加的约束仍在父层求值。循环体外引用 `i` 会在构图时触发 `NameError`。字段名 `this.i` 与下标相互独立。

## 表达式的类型

用 `this.name` 引用当前结构的字段，直接写 `this['name']` 会报错。引用字段后仍可继续取成员或下标，例如 `this.items[i].length`。字段名还要避开 Expr 已有的属性，如 `_op`、`_args`。构图时会绑定全部声明中的引用，未定义的字段和越出作用域的 `value`、`i` 都会触发 `NameError`，包括尚未执行的分支。

构图时，[类型推导器](../src/structjit/analysis/expressions.py) 根据当前 Struct 和候选节点推导表达式的结果。相同的 `value` 用在 UInt8 上表示整数，用在 Bytes 上表示字节串。Choice 合并各分支的可能类型，包括隐式 Empty 的 None。推导支持嵌套字段、列表元素、比较、算术、位运算、游标和长度引用，不执行用户代码。

字节串长度、重复次数、填充位数、对齐单位、长度上下限和整数赋值都要求整数。比较产生布尔值，例如 `Bytes(this.flag == 1)` 在构图时抛出 TypeError。若意图是根据标志决定是否读取一个字节，应使用 `Bytes(1) @ (this.flag == 1)`。整数掩码仍可用作条件。若已绑定的表达式类型仍不确定，或候选同时包含整数和其他类型，执行时再检查实际值。类型推导不会扩展 LLVM 已支持的运算范围。

## Assert、位置和填充

`Assert(expr)` 和 `match` 都检查当前路径，成功时不移动游标，条件为假时回溯。依赖已就绪的断言在原处执行。需要后续字段时，检查会推迟到最后一个依赖就绪的位置。

```python
class Packet(Struct):
    fields = [
        Assert(this.tail > 0),
        'word' / (UInt8(match=value == this.tail) | UInt16),
        'tail' / UInt8,
    ]

assert bytes(Packet(word=1, tail=2)) == bytes.fromhex('00 01 02')
```

第一个分支先写入 1。取得 tail 后，`1 == 2` 失败，编码器回溯到 UInt16 分支。该分支只需通过独立的 `tail > 0`。可选字段缺席时跳过该字段的匹配条件。

延迟检查可以引用同一 Struct 中的整数、分支编号、次数和长度。构图器会拒绝需要跨位置保存 `pos`、`i`、重复元素或更深分支候选的检查，也会拒绝需要保存列表、字节串或子对象的延迟值引用。可以在最后一个依赖之后显式写 `Assert`。读取长度、循环次数和分支条件仍须在使用时就绪。

**位置**　`pos` 是只读 Expr，表示当前游标相对当前 Struct 起点已前进的位数。保留 `pos.bits` 作为 `pos` 的别名。进入子结构时从零计算，返回父结构后按父级起点计算，回溯时随候选位置恢复。结构末尾写 `Assert(pos == this.size * 8)` 与在该结构声明 `min_len = max_len = this.size` 的长度检查等价。字段自身的长度检查另用该字段的起点。

**游标操作**。`Padding(n)` 向前移动 n 位。`Align(n)` 相对当前 Struct 起点对齐到 n 字节的整数倍，已对齐时位置不变。两者均不产生属性。默认跳过内容，编码填零。若写 `Padding(4) == 0` 或 `Align(4) == 0`，解析出的无符号整数会交给通用的节点断言逻辑。跳过的位计入结构长度。若目标位置超过缓冲区边界，当前候选失败。

```python
class HeaderWithPadding(Struct):
    fields = [
        'kind' / UInt(3),
        Padding(2),
        'mode' / UInt(3),
        Align(4),
        Assert(pos == 32),
    ]
```

按高位在前的顺序，`a5 00 00 00` 与 `ad 00 01 00` 都解码为 `kind=5`、`mode=5`。Padding 跳过首字节中间 2 位，Align 跳过随后 24 位。末尾的显式 Assert 只检查最终位置。若协议要求保留位必须为零，可以改为 `Padding(2) == 0`。

## 匹配与编解码

1. 先判断 `when`，存在时才求读取所需的长度和次数。取得候选值后检查长度约束和已就绪的 `match`。所有激活的延迟检查都要在本次 Struct 返回前通过。失败时撤销该路径的值、游标和重复计数，继续尝试尚未排除的路径。
2. 解码按声明顺序找第一个**完整匹配**。重复优先多读，必要时为后续字段退让。后续失败时可退回先前的有序选择，但不能推翻仍然成立的条件分派。所有合法路径均失败才报告解码错误。内存分配失败等运行时异常直接传播。
3. 结构走完就产生一个结果及其结束位置。顶层 `decode` 和 `decode_into` 只接受消费全部输入的结果，遇到局部结果时继续请求下一项。嵌套从当前位置开始，向父结构返回实际消耗量。处理有明确边界的块时不能越界读取。匹配失败不得向已有目标对象提交临时结果。
4. 编码遵守条件分派，在有序选择中按声明顺序尝试能容纳输入且满足约束的分支，显式的长度和数量必须与输入相符。文法有歧义时，完整匹配不保证往返一致。暂不引入外部 `Selection`。
5. `bytes(obj)` 与 `obj.encode()` 等价。可以给嵌套字段传对应的子结构实例或 `dict`。两个后端都读取 `dict` 实际存储的键值，跳过子类重写的 `get` 和 `__missing__`。其他映射需要先转成 `dict`。无条件字段的 `default=` 在构造时填入。`<<` 声明的常量和计算值只在编码时补入输出。条件字段的缺省值在编码时选中该分支后才生效，未选中时传非空值会导致匹配失败。

表达式的结果为假只淘汰当前候选。表达式实际求值抛出的异常会立即中止搜索，保留原类型，并附上结构名、字段名（若有）、`fields` 下标和表达式。例如空列表上的 `value[0]` 会抛出 `IndexError`。`(A & p) & q` 对节点 A 依次添加两条检查，p 失败后无需执行 q。`A & (p & q)` 中的 `p & q` 是一条按位运算表达式，会计算两边。

## 示例

### 1. 位字段、条件字段和变长字节串

```python
from structjit import Bytes, MANY, Struct, UInt, UInt8, UInt16, this


class Header(Struct):
    fields = [
        'version' / UInt(4, default=1),
        'flags' / UInt(4),
        'seq' / UInt16 @ (this.flags & 0x01),
    ]


class Message(Struct):
    fields = [
        'header' / Header,
        'length' / UInt8,
        'payload' / Bytes(this.length),
    ]


msg = Message(header=Header(flags=1, seq=0x1234), length=3, payload=b'abc')
raw = bytes(msg)
assert raw == bytes.fromhex('11 1234 03 616263')
assert Message.decode(raw).header.seq == 0x1234

msg.decode_into(bytes.fromhex('10 00'))
assert msg.header.seq is None
assert msg.payload == b''
```

### 2. 展开复用与具名组合

```python
class AddressRecord(Struct):
    fields = [
        *Header.fields,
        'origin' / (
            'address_length' / UInt8
            + 'address' / Bytes(this.address_length + 1)
        ) @ (this.flags & 0x08),
    ]


record = AddressRecord.decode(bytes.fromhex('18 03 c0000201'))
assert record.version == 1
assert record.seq is None
assert record.origin.address == bytes.fromhex('c0000201')
```

这里通过 `record.flags` 访问展开的标志。`+` 形成独立子结构，内部的 `this.address_length` 属于 origin，外部条件的 `this.flags` 属于 AddressRecord。上一例使用具名嵌套，所以访问路径为 `msg.header.flags`。

### 3. 嵌套变长结构与精确重复

```python
class TLV(Struct):
    fields = [
        'kind' / UInt8,
        'length' / UInt8,
        'value' / Bytes(this.length),
    ]


class Block(Struct):
    fields = [
        'count' / UInt8,
        'items' / TLV * this.count,
        'sequence' / UInt16,
    ]


raw = bytes.fromhex('02 01 03 616263 02 00 1234')
block = Block.decode(raw)
assert len(block.items) == 2
assert block.items[0].value == b'abc'
assert block.items[1].value == b''
assert block.sequence == 0x1234
assert bytes(block) == raw
```

`this.count` 在 Block 内求值，每个 TLV 的 `this.length` 只属于该元素。计数占 1 字节，两项分别占 5 和 2 字节，后续序号从偏移量 8 开始。

### 4. 常量分派与重复选择

```python
class ShortRecord(Struct):
    fields = [
        'kind' / UInt8 << 1,
        'value' / UInt8,
    ]


class LongRecord(Struct):
    fields = [
        'kind' / UInt8 << 2,
        'value' / UInt16,
    ]


class Records(Struct):
    fields = [
        'items' / (ShortRecord | LongRecord) * MANY,
    ]


raw = bytes.fromhex('01 07 02 0007')
records = Records.decode(raw)
assert isinstance(records.items[0], ShortRecord)
assert isinstance(records.items[1], LongRecord)
assert bytes(records) == raw
```

两项的值都是 7，类型由首字节唯一确定。输入 `02 00` 缺一个字节，即使 `MANY` 可以匹配零项，顶层仍因未消费完整输入而失败。
