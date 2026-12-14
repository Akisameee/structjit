# structjit

用 Python 声明二进制报文结构，支持位字段、条件分支、变长数据、重复和嵌套。默认使用 Python 编解码，给结构类加上 `@sjit` 即可使用 LLVM。

## 快速开始

在 `Struct.fields` 里用 `'名称' / 节点` 声明字段。`UInt8` 是可复用的 `UInt(8)` 实例，`UInt8(gt=0)` 会创建带约束的新节点。字段名统一写在 `/` 左侧。

```python
from structjit import Bytes, Struct, UInt8, this


class TLV(Struct):
    fields = [
        'kind' / UInt8,
        'length' / UInt8,
        'data' / Bytes(this.length),
    ]


raw = bytes(TLV(kind=1, length=3, data=b'abc'))
assert raw == bytes.fromhex('01 03 61 62 63')
assert TLV.decode(raw).data == b'abc'
print(TLV.tree())
```

结构类本身也能作为节点。`'item' / TLV` 直接引用 `TLV`，`'items' / TLV * 2` 连续读写两个 TLV。`TLV(...)` 创建的是数据对象。若要展开复用已有字段，写 `fields = [*Header.fields, 'payload' / Bytes(this.length)]`。

## LLVM 编解码

在 64 位 CPython 上，`@sjit` 在类定义时编译两个方向。调用方式保持不变。

```python
from structjit import Struct, UInt16, sjit


@sjit
class Header(Struct):
    fields = ['length' / UInt16]


header = Header(length=258)
assert header.encode() == bytes(header) == b'\x01\x02'
assert Header.decode(bytes(header)).length == 258
```

未装饰的子类继续使用 Python。只需要一个方向或希望保留原方法时，也可以单独编译。

```python
from structjit.llvm import compile_decoder, compile_encoder

encoder = compile_encoder(TLV)
decoder = compile_decoder(TLV)
assert encoder.encode(TLV(kind=1, length=3, data=b'abc')) == raw
assert decoder.decode(raw).data == b'abc'
```

编译入口只支持部分字段和表达式。显式传入长度和计数，编码器不会自动回填。详细限制和缓存位置见 [LLVM 编解码器](docs/llvm-search.md)。

## 运行示例和测试

在仓库根目录使用 Python 3.12 或更高版本运行。

```sh
uv run --locked python examples/search.py
uv run --locked python examples/backtrack.py
uv run --locked python examples/llvm_decode.py
uv run --locked python -X dev -m unittest discover -s tests -v
```

## 代码结构

| 位置 | 内容 |
|---|---|
| [fields.py](src/structjit/fields.py) | Field 命名与组合、Struct 声明和内联结构绑定 |
| [nodes.py](src/structjit/nodes.py) | 不可变节点、约束和运算符 |
| [ir.py](src/structjit/ir.py) | 定义搜索图、基础格式和结果表 |
| [lower.py](src/structjit/lower.py) | 把声明转换为搜索图，绑定表达式和进程内引用 |
| [expr.py](src/structjit/expr.py) | 表达式构造和求值 |
| [tree.py](src/structjit/tree.py) | 语法树打印 |
| [python/](src/structjit/python/) | 搜索循环、共享回溯栈和位流读写 |
| [llvm/](src/structjit/llvm/) | LLVM 代码生成、对象构造和机器码缓存 |

[字段文法](docs/fields.md) 说明各个运算符的用法。[搜索过程](docs/implementation.md) 说明候选顺序、回溯与长度约束。

[搜索 IR](docs/search-ir.md) 说明 Python 和 LLVM 共用的控制流。可直接打印每个 Struct 的图，查看分支顺序和恢复入口。

```python
from structjit.ir import graph

print(graph(TLV))
print(graph(TLV, encoding=True))
```

声明层的 `Node.next()` 和 `Struct.next()` 已移除。旧扩展若仍定义 `next()`，构图时会报错。
