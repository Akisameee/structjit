# LLVM 编解码器

## 用装饰器选择后端

```python
from structjit import Struct, UInt16, sjit


@sjit
class Header(Struct):
    fields = ['length' / UInt16]


header = Header(length=258)
assert bytes(header) == header.encode() == b'\x01\x02'
assert Header.decode(bytes(header)).length == 258
print(Header._encoder.native.hit, Header._decoder.native.hit)
```

`@sjit` 在装饰时编译两个方向。都成功后才把结果放到当前类的 `_encoder`、`_decoder` 上并替换 `encode` 和 `decode`，包括类上自定义的同名方法。默认的 `__bytes__` 和 `decode_into` 会调用这些入口。编译失败直接抛出异常。可以用 `@sjit(directory=path)` 指定缓存目录。

每个类独立选择后端。未装饰的子类使用 Python，装饰父结构也不会修改嵌套结构的公共方法。父图中需要的子图随父图一起编译。编译结果固定使用装饰时的布局，若手动替换了字段元组，应对受影响的类重新调用 `sjit(cls)`。

## 单独编译

`compile_encoder` 和 `compile_decoder` 分别取得编码和解码方向的[搜索 IR](search-ir.md)，用 llvmlite 将基本块、操作和有序出边翻译为 LLVM IR。这两个函数保留结构类原有的方法。

```python
from structjit import Struct, UInt8, UInt16
from structjit.llvm import compile_decoder, compile_encoder


class Child(Struct):
    fields = ['n' / UInt8 | UInt16]


class Pair(Struct):
    fields = ['items' / Child * 2, 'end' / UInt8 << 255]


encoder = compile_encoder(Pair)
decoder = compile_decoder(Pair)
obj = decoder.decode(bytes.fromhex('01 02 03 ff'))
assert [item.n for item in obj.items] == [1, 515]
assert encoder.encode(obj) == bytes.fromhex('01 02 03 ff')
```

## LLVM 优化级别

在仓库根目录运行 `uv run --locked python benchmarks/llvm_passes.py`。脚本固定优化后的搜索图、CPU 特性和目标机器的代码生成设置，比较跳过模块优化的基线和 LLVM 的 O1、O2、O3 模块优化流水线。基线直接从已验证的 LLVM IR 生成目标文件，保留目标机器默认的 `opt=2`。每种流水线单独计算缓存指纹，`native.ir` 始终保留运行 LLVM 优化前的文本。`@sjit`、`compile_encoder` 和 `compile_decoder` 默认使用 O3，只有内部 `NativeModule` 提供级别参数。如果只有旧的基线缓存，首次使用时会另行编译 O3 版本。只有后端 ABI 和指纹匹配时才会复用已有缓存。

脚本先用 Python 的结果核对各组输出。热调用按轮次交替测试四组，每组取 12 轮中位数，分方向计算各用例加速比的几何平均。冷编译按模块取 4 次无缓存编译的中位数再求和，包含 LLVM IR 生成、编译、缓存写入和链接，排除构图。大小统计目标文件本身。

在 i9-12900H 上固定单个逻辑 CPU，使用 CPython 3.12.3、llvmlite 0.46.0 和 LLVM 20.1.8，独立运行 3 次，各列取中位数。

| LLVM IR 优化 | 解码加速比 | 编码加速比 | 11 个模块冷编译总计 | 目标文件合计 |
|---|---:|---:|---:|---:|
| 基线 | 1.000× | 1.000× | 367 ms | 79.8 KiB |
| O1 | 1.139× | 1.125× | 742 ms | 98.5 KiB |
| O2 | 1.150× | 1.134× | 791 ms | 92.4 KiB |
| O3 | 1.146× | 1.189× | 810 ms | 94.5 KiB |

O3 将 128 个 UInt16 的编码从 3.90 µs 降到 2.97 µs。需要反复回溯才能选中 12 个长分支时，编码从 193 µs 降到 145 µs。16 个嵌套 TLV 的编码从 2.38 µs 降到 2.26 µs，三次运行中有一次变慢。实际收益取决于字段布局和输入分布。这些数据只覆盖编解码入口。

## 当前缓存

| 位置 | 保存内容 | 复用时机 |
|---|---|---|
| Struct 的 `_encode_graph`、`_decode_graph` | 两个方向的搜索图 | 同一个类再次构图，字段和长度约束元组没有更换 |
| 装饰类的 `_encoder`、`_decoder` | 编译结果、原生入口和执行引擎 | 同一进程内反复编解码，调用时无需查磁盘 |
| `__pycache__/structjit/*.fpobj` | 可重定位目标代码、引用绑定说明、压缩的 LLVM IR 和校验值 | 编译相同布局时可跨进程复用 |

可用 `encoder.native.ir` 和 `decoder.native.ir` 查看 LLVM IR。`native.path` 是目标文件路径，`native.hit` 记录这次编译是否复用了目标代码。目录优先使用显式的 `directory=`，其次使用 `STRUCTJIT_CACHE_DIR`，默认在类定义文件旁的 `__pycache__/structjit/`。只使用受信任的本地缓存目录。

### 跨进程加载

[Layout](../src/structjit/llvm/cache.py) 按首次访问顺序给根图和子图编号。构图完成后运行[约束优化](search-ir.md#构图后的约束优化)，使用实际交给 LLVM 的图计算指纹。指纹包含编解码方向、结构名和字段名、各个块的操作和参数、表达式、子图编号、边的顺序和 `commit`。因此父图即便调用了同名子结构，子结构的整数位宽改变也会让缓存失效。键还包含后端 `ABI`、CPython 缓存标签及 ABI 标志、llvmlite 和 LLVM 版本、目标三元组、CPU 型号、特性和 LLVM IR 优化级别。文件名使用 SHA-256 的前 32 个十六进制字符。

[NativeModule](../src/structjit/llvm/jit.py) 在生成 LLVM IR 前查询磁盘。首次编译时，生成的指令按槽号从元组里取 Python 对象。磁盘中每个槽只记录如何找到对应对象。

| 绑定说明 | 当前进程的对象来源 |
|---|---|
| `struct` | 按子图编号找到类，函数内的局部类也可以使用 |
| `field` | 按子图编号和字段下标取得属性名 |
| `default` | 按子图编号和声明位置取得当前进程中的默认值或工厂 |
| `factory_key` | 每次结构调用中用于复用工厂结果的声明位置编号 |
| `fixed`、`message` | 预定义的类型、异常、哨兵或错误文本 |

例如两个字段都使用 `UInt8(default=7)`，编码器会为它们分配两个独立的槽。下次启动时把第二个默认值改成 8，编码器仍能复用目标代码，并从当前声明取到 7 和 8。去掉默认值会改变编码器的取值逻辑。将 `UInt8 == 7` 改为 `UInt8 == 8` 则会改变条件表达式，两个方向都需要重新编译。

缓存 ABI 已升至 10。表达式按统一的结构键序列化，指纹覆盖候选的标量属性和操作、边上的声明位置。原生子调用将表达式错误码一路传回入口，入口按错误码抛出对应类型的异常。缓存中的消息引用保存原始声明位置，即使检查被延迟到其他字段之后，命中缓存时仍可定位。

默认值的种类参与指纹。给同一位置更换工厂时可以复用代码，更换后的工厂由当前进程绑定。在编码映射或条件分支时，只有缺少输入并且需要该默认值才调用工厂。没有工厂的结构不创建这份临时字典。

命中时仍然要构建搜索图、计算指纹、重建引用元组并用 MCJIT 链接当前解释器的 CPython 符号。此时跳过编解码器 LLVM IR 的生成、解析、验证和目标代码生成。访问 `native.ir` 时才解压诊断文本。解码仍然只在完整匹配成功后构造结果对象。

一个文件包含一次编译所需的全部缓存数据。写入使用同目录临时文件和原子替换。校验覆盖完整指纹和文件内容，文件损坏或错放时会重新编译。校验无法防止恶意篡改。修改代码生成规则、调用约定、结果区布局、引用绑定或文件格式时，若旧缓存不再兼容，要递增 [cache.py](../src/structjit/llvm/cache.py) 中的 `ABI`。

## 编码与回溯

[编码器](../src/structjit/llvm/encode.py) 复用条件分支、约束求值、子结构调用和回溯控制流。它通过 CPython C API 读取普通 Struct 的实例字典，也接受 dict 作为根结构或嵌套结构。缺失值在进入相应节点时使用该节点的默认值。`this` 只读当前路径上已有的候选值，编码不会将默认值写回输入。

- 每次调用独立维护输出缓冲区。`SET` 在写入前确保容量，整数按位写入，字节对齐的 Bytes 直接复制。紧随其后的 `ADVANCE` 复用已检查的终点推进游标。回填直接覆盖已预留的位区间。回溯恢复位指针，再次写入覆盖失败路径，末尾只复制有效区生成 bytes。顶层以字节对齐为成功条件，穷尽路径后抛出 `EncodeError`。
- 普通 Repeat 接受有限 Iterable，排除字符串和映射。首次访问按对象身份缓存元组快照，重试可以复用一次性迭代器。元素数量由输入确定，元素内部的 Choice 仍可恢复。`OPTIONAL` 的缺失值和 None 走缺席分支。
- 每个结构只生成搜索函数，输出不需要 `build_*`。第一版复用解码的记录布局，子树结束位置改存输入引用。检查点额外保存当前保留的 Python 引用数，回退时释放废弃的引用。生成器等自定义 Iterable 本身仍会运行用户代码。
- 使用 [`<<` 或 `assign=`](fields.md#默认值赋值与回填) 显式指定常量、长度、计数或其他整数表达式。直接输入可求值时在写入处计算。依赖候选时先记录头部起始位，依赖就绪后重新取得当前缓冲区，按原位宽和字节序覆盖。该操作保留周围的位，也不改变当前游标。

例如下例中两项先写成 `01 02`，长度约束要求三字节。回到第二项的备选分支后，第二项改用 UInt16 并覆盖原来的 `02`。

```python
class SizedPair(Struct):
    fields = ['items' / (Child * 2)[3]]


encode = compile_encoder(SizedPair).encode
assert encode(SizedPair(items=[Child(n=1), Child(n=2)])) == bytes.fromhex('01 00 02')
```

## 解码与回溯

[代码生成器](../src/structjit/llvm/compiler.py) 给每个 Struct 类生成一个独立的 `scan_*` 函数和一个 `build_*` 函数。同一个子结构在多个字段中共享这对函数，各处的引用约束由调用者检查。一次调用在原生内存中维护输入位指针、当前节点索引、结果区及共享回溯栈。结果区和栈使用可增长的 64 位整数数组，扩容后按索引访问。所有选择都在生成的代码中完成。

1. 每个节点在结果区写入父节点索引、起始位、子树的结束索引、数值及必要时的分支编号。字节串只记录位置和长度。具名字段由当前 Struct 内固定位置的索引指向其结果。
2. 遇到尚未尝试的路径时，保存恢复编号、位指针、结果区有效长度、当前节点索引和子调用的栈底。条件为真的分支不保存同级备选路径。失败时直接弹出一个恢复记录，执行 LLVM `switch`。下次写入从恢复后的有效末尾开始，覆盖失败路径的内容。
3. Repeat 在进入时将上下限写入结果区，每个元素之前还会保存当时的元素个数。退回早先元素内部的 Choice 时，仍能找到正确的前缀长度。完成时只提交有效个数，旧尾部不参与后续读取。无上限重复拒绝不推进位指针的元素。
4. 子结构只能弹出进入时栈底之上的记录。若子结构返回一个结果且还有候选，父结构保存恢复子调用的入口。外层失败后再调用同一个原生搜索函数，恢复尚未尝试的分支。
5. 顶层完整消费输入后，`build_*` 通过 CPython C API 构造对象、列表和字节串，只遍历选中路径。失败分支没有 Python 属性或列表可撤销。原生入口在成功和失败时均释放工作区。

上例中第二项第一次读到 2，尾标志读到 03，匹配失败。恢复第二个 Child 的选择点后，从第 8 位读取 16 位的 515，尾标志匹配 ff。第一项仍保留原来的 1。

## 当前范围

- 面向 64 位 CPython。原生解码入口接受 bytes，装饰器也会将 bytearray 和 memoryview 转成 bytes。解码结果为首个完整匹配的普通 Struct 实例。对象分配跳过初始化，要求使用默认的 `__new__`。`decode_into` 在所选后端解码成功后更新原对象。
- 支持 1 到 63 位无符号整数，大端任意位宽，小端支持单字节以内及整字节宽度。字节串的起点须按字节对齐。支持条件分支、重复、嵌套 Struct、对齐、填充和长度断言。
- 表达式支持前序标量引用、当前标量、`branchof`、`sizeof`、`bitsizeof`、`countof`、`pos`、重复元素下标 `i`、比较、按位运算、常量位移（0 至 62 位）、加法、乘法和正整数常量除数的整除与取模。重复结果支持与空列表比较和首项标量访问。数值域为非负的有符号 64 位范围。前向引用支持赋值以及同一 Struct 内可延迟的 `match` 和 `Assert`。暂未覆盖有符号字段、任意索引和完整 Expr。
- 不支持的声明会报告编译错误。Python 和 LLVM 都会拒绝仍定义旧版 `next()` 的扩展。依赖运行时位置的限制如 Bytes 未对齐，在执行时抛出异常。不会自动回退到 Python。普通匹配失败会回溯，内存分配和表达式错误直接传播。
- 每个结果头占 40 字节，回溯记录在解码时占 40 字节、编码时占 48 字节，另有字段索引、元素计数与预留容量。多解输入仍可能产生指数级搜索，动态次数和总内存还没有独立的资源上限。

## 代码与验证

| 模块 | 职责 |
|---|---|
| [ir.py](../src/structjit/ir.py) | 定义搜索图、基础格式和结果表 |
| [dependencies.py](../src/structjit/dependencies.py) | 提取绑定表达式引用的字段属性，供回填调度与约束分析共用 |
| [analysis.py](../src/structjit/analysis.py) | 构图前绑定字段和作用域，推导长度和次数，化简赋值 |
| [assignment.py](../src/structjit/assignment.py) | 绑定字段引用、安排输入取值、延迟赋值与检查 |
| [lower.py](../src/structjit/lower.py) | 把声明转换为搜索图，绑定表达式和进程内引用 |
| [constraints.py](../src/structjit/constraints.py) | 从共享声明约束按需推导成功路径的取值范围 |
| [optimizer/](../src/structjit/optimizer/) | 利用已求解的区间和可用操作数改写图 |
| [compiler.py](../src/structjit/llvm/compiler.py) | 声明各个结构的函数，生成编解码入口 |
| [emitter.py](../src/structjit/llvm/emitter.py) | 定义 LLVM 类型、CPython 调用约定和共享缓冲区 |
| [scan.py](../src/structjit/llvm/scan.py) | 将操作、条件边和恢复入口翻译为 LLVM 指令 |
| [encode.py](../src/structjit/llvm/encode.py) | 读取输入、重复计数、写入位流和管理输入引用 |
| [build.py](../src/structjit/llvm/build.py) | 根据匹配结果构造 Python 对象 |
| [cache.py](../src/structjit/llvm/cache.py) | 计算搜索图指纹、绑定当前进程的对象、读写缓存 |
| [jit.py](../src/structjit/llvm/jit.py) | 编译、链接目标代码和绑定原生入口 |

连续运行两次[示例](../examples/llvm_decode.py)可查看语法树和缓存命中情况。[缓存测试](../tests/test_llvm_cache.py)在独立进程中禁用编译路径，验证命中后能直接编解码。[编码测试](../tests/test_llvm_encode.py)和[解码测试](../tests/test_llvm_search.py)会比较 Python 和 LLVM 的结果，覆盖嵌套回溯、失败路径、缓存复用和对象引用计数。

```sh
uv run --locked python examples/llvm_decode.py
uv run --locked python -X dev -m unittest discover -s tests -p 'test_llvm*.py' -v
```
