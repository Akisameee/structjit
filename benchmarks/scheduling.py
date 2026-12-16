"""Measure graph construction, uncached native compilation and hot encoding separately."""

from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

from constraints import AssignedMixed, Header, codec, measure
from structjit import Struct, UInt16, sizeof, this
from structjit.ir import graph


class Chain(Struct):
    fields = [
        'a' / UInt16 << (this.b + 1),
        'b' / UInt16 << (this.c * 2),
        'c' / UInt16 << sizeof(this.items),
        'items' / UInt16 * 4,
    ]


def report(obj):
    cls = type(obj)

    def build():
        cls._encode_graph = None
        return graph(cls, encoding=True)

    plan = build()
    patches = str(plan).count('offset(')
    expected = bytes(obj)
    compile_times = []
    encode_times = []
    for _ in range(3):
        with TemporaryDirectory() as directory:
            start = perf_counter()
            encode = codec(cls, Path(directory), True, True)
            compile_times.append((perf_counter() - start) * 1000)
            assert encode(obj) == expected
            encode_times.append(measure(lambda: encode(obj)))
    print(
        f'{cls.__name__:15} {patches:7} {measure(build):10.2f}'
        f' {median(compile_times):12.2f} {median(encode_times):10.3f}'
    )


if __name__ == '__main__':
    print('Case            Patches   Build us   Compile ms  Encode us')
    report(Header(flags=1, length=1))
    report(Chain(items=[1, 2, 3, 4]))
    report(AssignedMixed(n=24, items=[0] * 12))
