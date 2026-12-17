"""Measure hot native encoding with different Repeat inputs and nesting depths."""

from statistics import median
from tempfile import TemporaryDirectory

from bit_io import Dynamic, Header, timer

from structjit import Struct, UInt8, countof, this
from structjit.llvm import compile_encoder


class Counted(Struct):
    fields = ['n' / UInt8 << countof(this.xs), 'xs' / UInt8 * this.n]


class Rows(Struct):
    fields = ['rows' / (UInt8 * 2) * 16]


def workloads(directory):
    for cls, data in [
        (Header, b'\x01\x02\x03\x04'),
        (Dynamic, b'\x02ab\x01\x02\x03\x04'),
    ]:
        encode = compile_encoder(cls, directory=directory).encode
        yield cls.__name__, encode, cls.decode(data), data

    encode = compile_encoder(Counted, directory=directory).encode
    packet = Counted()

    def encode_iterator(values):
        # The iterator is consumed by each call. Include its construction in the timing.
        packet.xs = iter(values)
        return encode(packet)

    for size in (2, 64):
        values = tuple(range(size))
        data = bytes([size, *values])
        yield f'list/{size}', encode, Counted(xs=list(values)), data
        yield f'tuple/{size}', encode, Counted(xs=values), data
        yield f'iterator/{size}', encode_iterator, values, data

    rows = compile_encoder(Rows, directory=directory).encode
    for kind in (list, tuple):
        data = bytes(range(32))
        items = kind(kind(data[i:i + 2]) for i in range(0, 32, 2))
        yield f'rows/{kind.__name__}', rows, Rows(rows=items), data
    yield 'rows/shared', rows, Rows(rows=[[1, 2]] * 16), b'\x01\x02' * 16


def main():
    print('Input            Call ns')
    with TemporaryDirectory() as directory:
        for label, fn, arg, data in workloads(directory):
            assert fn(arg) == fn(arg) == data
            run = timer(fn, arg)
            ns = median(run() for _ in range(15))
            print(f'{label:14} {ns:9.2f}')


if __name__ == '__main__':
    main()
