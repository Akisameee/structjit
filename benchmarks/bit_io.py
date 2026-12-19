"""Time O3 integer I/O, including the native entry's Python object handling."""

from argparse import ArgumentParser
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter_ns
from timeit import Timer

from llvm_passes import Batch, Words

from structjit import Assert, Bytes, Struct, UInt, UInt8, UInt16, sizeof, this
from structjit.llvm import cache, compile_decoder, compile_encoder


class Header(Struct):
    fields = ['kind' / UInt8, 'flags' / UInt8, 'length' / UInt16]


class Packed(Struct):
    fields = ['kind' / UInt(3), 'flags' / UInt(13), 'length' / UInt16]


class Dynamic(Struct):
    fields = ['n' / UInt8, 'payload' / Bytes(this.n), *Header.fields]


class Choice(Struct):
    fields = ['kind' / UInt8, 'flags' / UInt8, 'length' / (UInt8 | UInt16)]


class Rotating(Struct):
    fields = ['values' / UInt(13) * 64]


class Mixed(Struct):
    fields = ['values' / (UInt(3) | UInt(13)) * 4, 'end' / UInt8 << 255]


class Patch(Struct):
    fields = [
        'head' / UInt(3),
        'copy' / UInt(13) << this.tail,
        'body' / Bytes(32),
        'tail' / UInt16,
    ]


class Leaf(Struct):
    fields = ['key' / UInt8, 'data' / UInt16]


class Row(Struct):
    fields = ['cells' / Leaf * 4]


class Nested(Struct):
    fields = ['rows' / Row * 8]


class Alternative(Struct):
    fields = ['data' / (UInt8 | UInt16)]


class Retry(Struct):
    # Both directions must retry shorter encodings through child RESUME.
    fields = [
        'tag' / UInt8,
        'rows' / (Alternative * 4) * 2,
        'end' / UInt8 << 255,
        Assert(sizeof(this.rows) == this.tag),
    ]


class Choices(Struct):
    # Exercise snapshots of loop variables and branch scratch in one Struct.
    fields = [
        'tag' / UInt8,
        'rows' / ((UInt8 | UInt16) * 4) * 2,
        'end' / UInt8 << 255,
        Assert(sizeof(this.rows) == this.tag),
    ]


def workloads():
    header = bytes.fromhex('a5 3c 12 34')
    # The size check forces every element to retry the wider alternative.
    retry = b'\x10' + b'\0\x02' * 8 + b'\xff'
    patch = Patch(head=5, body=bytes(32), tail=0x1234)
    for cls, raw in [
        (Header, header),
        (Packed, header),
        (Dynamic, bytes([17]) + bytes(17) + header),
        (Words, bytes(range(256))),
        (Choice, header),
        (Rotating, bytes(range(104))),
        (Mixed, bytes.fromhex('ff ff ff ff ff')),
        (Batch, bytes([16]) + b'\xa3\x04test' * 16),
        (Patch, bytes(patch)),
        (Nested, bytes(range(96))),
        (Retry, retry),
        (Choices, retry),
    ]:
        obj = cls.decode(raw)
        yield cls, 'decode', raw, obj
        yield cls, 'encode', patch if cls is Patch else obj, bytes(obj)


def verify(fn, arg, expected):
    actual = fn(arg)
    if isinstance(expected, bytes):
        assert actual == expected
    else:
        assert repr(actual) == repr(expected)


def timer(fn, arg):
    clock = Timer('fn(arg)', globals={'fn': fn, 'arg': arg})
    n = 64
    while clock.timeit(n) < 0.01:
        n *= 2
    return lambda: clock.timeit(n) * 1e9 / n


def report_object(cls, mode, native, dump):
    layout = cache.Layout(cls, encoding=mode == 'encode')
    _, _, obj = cache.load(native.path, native.fingerprint, layout)
    if dump is not None:
        folder = dump / cls.__name__
        folder.mkdir(exist_ok=True, parents=True)
        (folder / f'{mode}.ir').write_text(str(layout.plans[cls]) + '\n')
        (folder / f'{mode}.raw.ll').write_text(native.ir)
        (folder / f'{mode}.o').write_bytes(obj)
    return len(obj) / 1024


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--dump', type=Path, help='export search IR, pre-O3 LLVM IR and O3 objects')
    args = parser.parse_args()
    print('Layout     Mode     Call ns   Cold ms   Hit ms  Object KiB')
    with TemporaryDirectory() as tmp:
        for cls, mode, arg, expected in workloads():
            compile_fn = compile_encoder if mode == 'encode' else compile_decoder
            cold, hits = [], []
            for trial in range(3):
                directory = Path(tmp) / str(trial)
                start = perf_counter_ns()
                codec = compile_fn(cls, directory=directory)
                loaded = perf_counter_ns()
                cached = compile_fn(cls, directory=directory)
                end = perf_counter_ns()
                assert not codec.native.hit and cached.native.hit
                cold.append((loaded - start) / 1e6)
                hits.append((end - loaded) / 1e6)
                verify(getattr(cached, mode), arg, expected)
            fn = getattr(codec, mode)
            verify(fn, arg, expected)
            run = timer(fn, arg)
            ns = median(run() for _ in range(15))
            kib = report_object(cls, mode, codec.native, args.dump)
            print(
                f'{cls.__name__:10} {mode:6} {ns:9.2f}'
                f'{median(cold):10.2f}{median(hits):9.2f}{kib:12.1f}'
            )


if __name__ == '__main__':
    main()
