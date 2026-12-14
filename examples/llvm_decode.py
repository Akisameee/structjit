"""Compile once and reuse both codecs. Run with uv run python examples/llvm_decode.py."""

from structjit import Struct, UInt8, UInt16
from structjit.ir import graph
from structjit.llvm import compile_decoder, compile_encoder


class Child(Struct):
    fields = ['number' / UInt8 | UInt16]


class Pair(Struct):
    fields = ['items' / Child * 2, 'end' / UInt8 == 255]


def main():
    decoder = compile_decoder(Pair)
    encoder = compile_encoder(Pair)
    for codec in (decoder, encoder):
        print('cache', 'hit' if codec.native.hit else 'miss', codec.native.path)
    print(Pair.tree())
    print(graph(Pair))
    print(graph(Child, encoding=True))
    for raw in (bytes.fromhex('01 02 ff'), bytes.fromhex('01 02 03 ff')):
        obj = decoder.decode(raw)
        print(f'{raw.hex(" ")} -> {obj!r}')
        assert encoder.encode(obj) == bytes(obj) == raw


if __name__ == '__main__':
    main()
