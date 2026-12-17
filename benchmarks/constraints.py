"""Compare native codecs on the same inputs. Compilation is outside the timers."""

from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from timeit import Timer

from structjit import MANY, Assert, Bytes, DecodeError, Struct, UInt8, UInt16, sizeof, this
from structjit.llvm.cache import Layout
from structjit.llvm.compiler import Compiler
from structjit.llvm.emitter import API, ENCODE_API
from structjit.llvm.jit import NativeModule


class Header(Struct):
    fields = ['flags' / UInt8, 'length' / UInt16]


class Exact(Struct):
    fields = ['n' / UInt8, 'items' / (UInt16 * MANY)[this.n], 'tail' / Bytes(1024)]


class Mixed(Struct):
    fields = ['n' / UInt8, 'items' / ((UInt8 | UInt16) * 12)[this.n], 'end' / UInt8 << 255]


class AssignedMixed(Struct):
    fields = [
        'n' / UInt8 << sizeof(this.items),
        'items' / ((UInt8 | UInt16) * 12)[this.n],
        'end' / UInt8 << 255,
    ]


class BoundedMixed(Struct):
    min_len = 26
    fields = [
        'n' / UInt8 << sizeof(this.items),
        'items' / (UInt8 | UInt16) * 12,
        'end' / UInt8 << 255,
    ]


class Late(Struct):
    fields = ['n' / UInt8, 'items' / UInt8 * 200, Assert(this.n <= 16)]


def codec(cls, directory, encoding, optimized):
    layout = Layout(cls, encoding, optimize=optimized)
    symbols = API | ENCODE_API if encoding else API
    native = NativeModule(layout, symbols, directory, Compiler)
    return native.function('encode' if encoding else 'decode')


def measure(fn):
    timer = Timer(fn)
    n = 100
    while timer.timeit(n) < 0.005:
        n *= 2
    return median(timer.repeat(7, n)) * 1e6 / n


def decode(fn, data):
    try:
        return fn(data)
    except DecodeError:
        return None


def cases():
    return [
        (Header, 'fixed', bytes(3)),
        (Exact, 'exact + tail', bytes([4]) + bytes(1028)),
        (Exact, 'odd length', bytes([3]) + bytes(1028)),
        (Mixed, 'all short', bytes([12]) + bytes(12) + b'\xff'),
        (Mixed, 'ambiguous', bytes([18]) + bytes(18) + b'\xff'),
        (Mixed, 'all long', bytes([24]) + bytes(24) + b'\xff'),
        (Late, 'late reject', bytes([20]) + bytes(200)),
    ]


def main():
    print('Case                   Mode     Raw us     Opt us    Speedup')
    workloads = [
        *cases(),
        (AssignedMixed, 'all long + sizeof', bytes([24]) + bytes(24) + b'\xff'),
        (BoundedMixed, 'bounded', bytes([24]) + bytes(24) + b'\xff'),
    ]
    with TemporaryDirectory() as tmp:
        for cls, label, data in workloads:
            decoders = [codec(cls, Path(tmp), False, flag) for flag in (False, True)]
            expected = decode(cls.decode, data)
            assert all(repr(decode(fn, data)) == repr(expected) for fn in decoders)
            times = [measure(lambda: decode(fn, data)) for fn in decoders]
            report(label, 'decode', *times)
            if expected is not None:
                encoders = [codec(cls, Path(tmp), True, flag) for flag in (False, True)]
                assert all(fn(expected) == bytes(expected) for fn in encoders)
                times = [measure(lambda: fn(expected)) for fn in encoders]
                report(label, 'encode', *times)
                if cls in (AssignedMixed, BoundedMixed):
                    implicit = cls(items=expected.items)
                    assert all(fn(implicit) == bytes(implicit) for fn in encoders)
                    times = [measure(lambda: fn(implicit)) for fn in encoders]
                    name = 'bounded, no n' if cls is BoundedMixed else 'sizeof, no n'
                    report(name, 'encode', *times)


def report(label, mode, raw, opt):
    print(f'{label:22} {mode:6} {raw:10.3f} {opt:10.3f} {raw / opt:9.2f}x')


if __name__ == '__main__':
    main()
