"""Measure graph construction, uncached native compilation and hot encoding separately."""

from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

from constraints import AssignedMixed, Header, codec, measure
from structjit import Struct, UInt16, sizeof, this
from structjit.analysis import analyze_struct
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

    def analyze():
        cls._analysis = None
        return analyze_struct(cls)

    def build():
        cls._encode_graph = None
        return graph(cls, encoding=True)

    def first_build():
        cls._analysis = None
        return build()

    def both():
        first_build()
        cls._decode_graph = None
        return graph(cls)

    cold = measure(analyze)
    first = measure(first_build)
    pair = measure(both)
    warm = measure(build)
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
        f'{cls.__name__:15} {patches:7} {cold:11.2f} {first:10.2f} {pair:9.2f}'
        f' {warm:9.2f}'
        f' {median(compile_times):12.2f} {median(encode_times):10.3f}'
    )


def report_nested(depth):
    chain = [type('Leaf', (Struct,), {'fields': ['v' / UInt16]})]
    for level in range(depth):
        fields = ['v' / UInt16 << 1, 'child' / chain[-1]]
        chain.append(type(f'Nested{level}', (Struct,), {'fields': fields}))

    def analyze():
        for cls in chain:
            cls._analysis = None
        return analyze_struct(chain[-1])

    cold = measure(analyze)
    links = sum(len(cls._analysis.children) for cls in chain)
    assert links == depth
    print(f'{depth:5} {links:12} {cold:11.2f}')


if __name__ == '__main__':
    print(
        'Case            Patches  Analyze us   First us   Both us   Warm us'
        '   Compile ms  Encode us'
    )
    report(Header(flags=1, length=1))
    report(Chain(items=[1, 2, 3, 4]))
    report(AssignedMixed(n=24, items=[0] * 12))
    print('Depth  Child links  Analyze us')
    for depth in (20, 40, 80):
        report_nested(depth)
