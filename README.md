# structjit

用 Python 声明二进制报文结构，支持位字段、条件分支、变长数据、重复和嵌套。默认使用 Python 编解码，给结构类加上 `@complie_struct` 即可使用 LLVM。

## 快速开始

在 `Struct.fields` 里用 `'名称' / 节点` 声明字段。`UInt8` 是可复用的 `UInt(8)` 实例，`UInt8(gt=0)` 会创建带约束的新节点。字段名统一写在 `/` 左侧。

```python
from structjit import Bytes, Struct, UInt8, sizeof, this


class TLV(Struct):
    kind: int
    length: int
    data: bytes
    fields = [
        'kind' / UInt8,
        'length' / UInt8 << sizeof(this.data),
        'data' / Bytes(this.length),
    ]


raw = bytes(TLV(kind=1, data=b'abc'))
assert raw == bytes.fromhex('01 03 61 62 63')
assert TLV.decode(raw).data == b'abc'
print(TLV.tree())
```

类体里的属性标注是可选的，供编辑器和类型检查器识别解码结果。字段顺序和编码宽度由 `fields` 决定。

上例的 `length` 由 `<<` 声明。编码时省略它就按数据长度写入，显式传入时必须等于实际长度。解码时用读到的长度读取数据并校验。`UInt8 << 7` 同样可以写入固定值。`UInt8 == 7` 只校验，`UInt8(default=7)` 提供可覆盖的默认值。详见[字段赋值](docs/fields.md#默认值赋值与回填)。

结构类本身也能作为节点。`'item' / TLV` 直接引用 `TLV`，`'items' / TLV * 2` 连续读写两个 TLV。`TLV(...)` 创建的是数据对象。若要展开复用已有字段，写 `fields = [*Header.fields, 'payload' / Bytes(this.length)]`。

类定义结束后，`fields`、`min_len` 和 `max_len` 会被冻结。要改变布局，可以派生一个新类并在类体内重新声明。编解码共用一份静态分析结果，构图时会检查字段引用和作用域。表达式实际执行出错时保留异常类型，并提供声明位置。

## LLVM 编解码

在 64 位 CPython 上，`@complie_struct` 在类定义时编译两个方向。调用方式保持不变。

```python
from structjit import Struct, UInt16, complie_struct


@complie_struct
class Header(Struct):
    fields = ['length' / UInt16]


header = Header(length=258)
assert header.encode() == bytes(header) == b'\x01\x02'
assert Header.decode(bytes(header)).length == 258
```

每个装饰类默认在源文件旁的 `__pycache__/structjit/` 下保存一个 `模块名.类限定名.sjc` 文件。编码与解码分别校验指纹，布局变化时更新同一文件。可用 `@complie_struct(directory=...)` 指定共享缓存目录。

未装饰的子类继续使用 Python。只需要一个方向或希望保留原方法时，也可以单独编译。

```python
from structjit.llvm import compile_decoder, compile_encoder

encoder = compile_encoder(TLV)
decoder = compile_decoder(TLV)
assert encoder.encode(TLV(kind=1, data=b'abc')) == raw
assert decoder.decode(raw).data == b'abc'
```

编译入口只支持部分字段和表达式。长度与计数需要用 `<<` 或 `assign=` 声明计算方式，框架不会从约束反推赋值。详细限制和缓存位置见 [LLVM 编解码器](docs/llvm-search.md)。

## 运行示例和测试

在仓库根目录使用 Python 3.12 或更高版本运行。

```sh
uv run --locked python examples/search.py
uv run --locked python examples/backtrack.py
uv run --locked python examples/llvm_decode.py
uv run --locked python benchmarks/constraints.py
uv run --locked python benchmarks/scheduling.py
uv run --locked python benchmarks/llvm_passes.py
uv run --locked python -X dev -m unittest discover -s tests -v
```

## 代码结构

| 位置 | 内容 |
|---|---|
| [fields.py](src/structjit/fields.py) | Field 命名与组合、Struct 声明和内联结构绑定 |
| [nodes.py](src/structjit/nodes.py) | 不可变节点、约束和运算符 |
| [expr.py](src/structjit/expr.py) | 表达式操作符、遍历、改写、结构键和求值 |
| [analysis/](src/structjit/analysis/) | 每个 Struct 共享的表达式绑定、类型检查、布局和约束求解 |
| [ir/](src/structjit/ir/) | 搜索图定义、按方向构图、回填和断言调度 |
| [tree.py](src/structjit/tree.py) | 语法树打印 |
| [python/](src/structjit/python/) | 搜索循环、共享回溯栈和位流读写 |
| [optimizer.py](src/structjit/optimizer.py) | 利用[声明分析结果改写搜索图](docs/search-ir.md#构图后的约束优化) |
| [llvm/](src/structjit/llvm/) | LLVM 代码生成、对象构造和机器码缓存 |

[字段文法](docs/fields.md) 说明各个运算符的用法。[搜索过程](docs/implementation.md) 说明候选顺序、回溯与长度约束。

[搜索 IR](docs/search-ir.md) 说明 Python 和 LLVM 共用的控制流。可直接打印每个 Struct 的图，查看分支顺序和恢复入口。

```python
from structjit.ir import graph

print(graph(TLV))
print(graph(TLV, encoding=True))
```

声明层的 `Node.next()` 和 `Struct.next()` 已移除。旧扩展若仍定义 `next()`，构图时会报错。
