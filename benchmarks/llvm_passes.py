"""Compare LLVM IR pipelines with the same optimized search graph and machine target."""

from collections import defaultdict
from pathlib import Path
from statistics import geometric_mean, median
from tempfile import TemporaryDirectory
from time import perf_counter
from timeit import Timer

from constraints import cases, decode

from structjit import Bytes, Struct, UInt, UInt8, UInt16, countof, sizeof, this
from structjit.llvm import cache
from structjit.llvm.compiler import Compiler
from structjit.llvm.emitter import API, ENCODE_API
from structjit.llvm.jit import NativeModule

LEVELS = (None, 1, 2, 3)


class Words(Struct):
    fields = ['words' / UInt16 * 128]


class TLV(Struct):
    fields = [
        'flags' / UInt(3),
        'kind' / UInt(5),
        'length' / UInt8 << sizeof(this.payload),
        'payload' / Bytes(this.length),
    ]


class Batch(Struct):
    fields = ['count' / UInt8 << countof(this.items), 'items' / TLV * this.count]


def order(i):
    start = i % len(LEVELS)
    return LEVELS[start:] + LEVELS[:start]


def compile_variants(cls, encoding, directory, totals):
    layout = cache.Layout(cls, encoding)
    symbols = API | ENCODE_API if encoding else API
    functions = {}
    elapsed = defaultdict(list)
    for trial in range(4):
        for level in order(trial):
            start = perf_counter()
            native = NativeModule(
                layout, symbols, directory / str(trial), Compiler, speed_level=level,
            )
            elapsed[level].append((perf_counter() - start) * 1000)
            assert not native.hit
            if trial == 0:
                functions[level] = native.function('encode' if encoding else 'decode')
                obj = cache.load(native.path, native.fingerprint, layout)[2]
                totals['object KiB'][level] += len(obj) / 1024
    for level in LEVELS:
        totals['cold ms'][level] += median(elapsed[level])
    return functions


def measure(functions, argument):
    timers = {level: Timer(lambda fn=fn: fn(argument)) for level, fn in functions.items()}
    n = 16
    while timers[None].timeit(n) < 0.01:
        n *= 2
    samples = defaultdict(list)
    for trial in range(12):
        for level in order(trial):
            samples[level].append(timers[level].timeit(n) * 1e6 / n)
    return {level: median(samples[level]) for level in LEVELS}


def report(label, values):
    print(f'{label:25}' + ''.join(f'{values[level]:10.3f}' for level in LEVELS))


def main():
    workloads = [
        *cases(),
        (Words, '128 words', bytes(range(256))),
        (Batch, '16 TLVs', bytes([16]) + b'\xa3\x04test' * 16),
    ]
    totals = defaultdict(lambda: defaultdict(float))
    ratios = defaultdict(lambda: defaultdict(list))
    compiled = {}
    print(f'{"Call (us)":25}{"baseline":>10}{"O1":>10}{"O2":>10}{"O3":>10}')
    with TemporaryDirectory() as tmp:
        for cls, label, data in workloads:
            expected = decode(cls.decode, data)
            for encoding in (False, True):
                if encoding and expected is None:
                    continue
                key = cls, encoding
                if key not in compiled:
                    compiled[key] = compile_variants(cls, encoding, Path(tmp), totals)
                functions = compiled[key]
                mode = 'encode' if encoding else 'decode'
                if encoding:
                    raw = bytes(expected)
                    assert all(fn(expected) == raw for fn in functions.values())
                else:
                    assert all(
                        repr(decode(fn, data)) == repr(expected)
                        for fn in functions.values()
                    )
                    if expected is None:
                        functions = {
                            level: lambda arg, fn=fn: decode(fn, arg)
                            for level, fn in functions.items()
                        }
                times = measure(functions, expected if encoding else data)
                report(f'{label} {mode}', times)
                for level in LEVELS:
                    ratios[mode][level].append(times[None] / times[level])
    for mode, samples in ratios.items():
        report(f'{mode} geomean speedup', {
            level: geometric_mean(samples[level])
            for level in LEVELS
        })
    for metric, values in totals.items():
        report(f'{len(compiled)} modules {metric}', values)


if __name__ == '__main__':
    main()
