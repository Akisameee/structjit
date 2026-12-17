from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from structjit import (
    MANY,
    Assert,
    Bytes,
    DecodeError,
    EncodeError,
    Repeat,
    Struct,
    UInt,
    UInt8,
    UInt16,
    sizeof,
    this,
    value,
)
from structjit.llvm.cache import Layout
from structjit.llvm.compiler import Compiler
from structjit.llvm.emitter import API, ENCODE_API
from structjit.llvm.jit import NativeModule


class NativeOptimizerTests(TestCase):
    def setUp(self):
        cache = TemporaryDirectory()
        self.addCleanup(cache.cleanup)
        self.path = Path(cache.name)

    def native(self, cls, optimized, encoding=False):
        layout = Layout(cls, encoding, optimize=optimized)
        symbols = API | ENCODE_API if encoding else API
        return NativeModule(layout, symbols, self.path, Compiler)

    def compare(self, cls, inputs):
        before = self.native(cls, False).function('decode')
        after = self.native(cls, True).function('decode')
        for data in inputs:
            try:
                expected = before(data)
            except (DecodeError, TypeError, OverflowError, NotImplementedError, IndexError) as exc:
                with self.assertRaises(type(exc), msg=(cls.__name__, data)):
                    after(data)
            else:
                self.assertEqual(repr(after(data)), repr(expected), (cls.__name__, data))

    def test_differential_repeat_bounds_and_ambiguous_results(self):
        for node in [
            (UInt16 * MANY)[this.n],
            (UInt(4) * MANY)[this.n],
            ((UInt8 | UInt16) * 4)[this.n],
            ((UInt8 | UInt16) * Repeat(1, 4))[this.n:],
            ((UInt8 | UInt16) * MANY)[:this.n],
            ((UInt8 | UInt16) * MANY)[this.n],
            ((UInt8 | UInt16) * this.n)[2:5],
            (UInt(12) * MANY)[this.n],
            (UInt16 * MANY)[this.n + 1],
        ]:
            class Packet(Struct):
                fields = ['n' / UInt8, 'xs' / node, 'end' / UInt8 << 255]

            self.compare(
                Packet,
                (
                    bytes([n]) + bytes(range(size)) + bytes([end])
                    for n, size, end in product(range(10), range(10), (0, 255))
                ),
            )

    def test_nested_call_resume_and_guarded_choice(self):
        class Child(Struct):
            fields = ['x' / UInt8 | UInt16]

        class Packet(Struct):
            fields = [
                'n' / UInt8,
                'items' / ((Child * 3)[this.n] @ (this.n & 1) | (UInt8 * MANY)[this.n]),
                'last' / UInt8 == 255,
            ]

        self.compare(
            Packet,
            (
                bytes([n]) + bytes(range(width)) + b'\xff'
                for n, width in product(range(10), repeat=2)
            ),
        )

    def test_early_rejection_skips_only_unreachable_errors(self):
        class Checked(Struct):
            fields = [
                'n' / UInt8,
                'xs' / (UInt8 * MANY) & (value[0] > 0),
                Assert(this.n == 1),
            ]

        class Overflow(Struct):
            fields = [
                'n' / UInt8,
                'tail' / Bytes(this.n * (1 << 62)),
                Assert(this.n == 0),
            ]

        class Misaligned(Struct):
            fields = ['n' / UInt(4), 'tail' / Bytes(1), Assert(this.n == 0)]

        for cls, invalid, error in [
            (Checked, b'\x02', IndexError),
            (Overflow, b'\x02', OverflowError),
            (Misaligned, b'\x11\x00', NotImplementedError),
        ]:
            with self.assertRaises(error):
                self.native(cls, False).function('decode')(invalid)
            with self.assertRaises(DecodeError):
                self.native(cls, True).function('decode')(invalid)
        with self.assertRaises(IndexError):
            self.native(Checked, True).function('decode')(b'\x01')
        with self.assertRaises(NotImplementedError):
            self.native(Misaligned, True).function('decode')(b'\x01\x00')

    def test_encoder_preserves_iterator_errors_and_defaults(self):
        class Packet(Struct):
            fields = [
                'n' / UInt8 << 2,
                'data' / Bytes(this.n * 2),
                'xs' / (UInt16 * MANY)[this.n],
                Assert(this.n == 3),
            ]

        def broken():
            yield 1
            raise RuntimeError('iterator failed')

        for optimized in (True, False):
            encode = self.native(Packet, optimized, True).function('encode')
            with self.assertRaisesRegex(RuntimeError, 'iterator failed'):
                encode(Packet(data=b'abcd', xs=broken()))
            with self.assertRaises(EncodeError):
                encode(Packet(data=b'abcd', xs=[1]))

    def test_encoding_suffix_uses_actual_count_and_optional_header(self):
        for header in (UInt8, UInt8 << sizeof(this.xs)):
            class Packet(Struct):
                fields = ['n' / header, 'xs' / ((UInt8 | UInt16) * MANY)[this.n]]

            encoders = [
                self.native(Packet, flag, True).function('encode')
                for flag in (False, True)
            ]
            for n, xs in product(
                [None, *range(10), 1 << 80, -1],
                [[], [1], [7, 2, 3], [300, 5, 6, 7], [65536]],
            ):
                kwargs = {} if n is None else {'n': n}
                try:
                    expected = bytes(Packet(xs=xs, **kwargs))
                except EncodeError:
                    for encode in encoders:
                        with self.assertRaises(EncodeError):
                            encode(Packet(xs=iter(xs), **kwargs))
                else:
                    for encode in encoders:
                        self.assertEqual(encode(Packet(xs=iter(xs), **kwargs)), expected)

    def test_suffix_pruning_does_not_inspect_unreachable_items(self):
        class Packet(Struct):
            fields = [
                'n' / UInt8 << sizeof(this.xs),
                'xs' / ((UInt8 | UInt16) * 2)[this.n],
            ]

        class Trap:
            @property
            def __class__(self):
                raise RuntimeError('checked type')

        def broken():
            yield 1
            raise RuntimeError('iterator failed')

        for flag in (False, True):
            encode = self.native(Packet, flag, True).function('encode')
            with self.assertRaises(EncodeError if flag else RuntimeError):
                encode(Packet(n=10, xs=[1, Trap()]))
            with self.assertRaisesRegex(RuntimeError, 'checked type'):
                encode(Packet(n=2, xs=[1, Trap()]))
            with self.assertRaisesRegex(RuntimeError, 'checked type'):
                encode(Packet(n=Trap(), xs=[1, 2]))
            with self.assertRaisesRegex(RuntimeError, 'iterator failed'):
                encode(Packet(n=10, xs=broken()))

    def test_size_assignment_with_no_explicit_bounds(self):
        class Packet(Struct):
            fields = ['n' / UInt8 << sizeof(this.xs), 'xs' / (UInt8 | UInt16) * 4]

        self.compare(Packet, (
            bytes([n]) + bytes(range(width))
            for n, width in product(range(11), repeat=2)
        ))
        for flag in (False, True):
            encode = self.native(Packet, flag, True).function('encode')
            self.assertEqual(encode(Packet(xs=[3] * 4)), bytes([4]) + b'\x03' * 4)
            self.assertEqual(encode(Packet(n=8, xs=[3] * 4)), bytes([8]) + b'\0\x03' * 4)

    def test_optimized_and_raw_layouts_have_distinct_cache_keys(self):
        class Packet(Struct):
            fields = ['n' / UInt8, 'xs' / (UInt16 * MANY)[this.n]]

        raw = self.native(Packet, False)
        opt = self.native(Packet, True)
        self.assertNotEqual(raw.path, opt.path)
        self.assertFalse(opt.hit)
        self.assertTrue(self.native(Packet, True).hit)
        self.assertTrue(self.native(Packet, False).hit)

    def test_enclosing_length_prunes_without_explicit_header(self):
        class Frame(Struct):
            max_len = 7
            fields = [
                'n' / UInt8 << sizeof(this.items),
                'items' / (UInt8 | UInt16) * 4,
            ]

        class Trap:
            @property
            def __class__(self):
                raise RuntimeError('unreachable fourth item')

        encoders = [self.native(Frame, flag, True).function('encode') for flag in (False, True)]
        for n, values in product([None, 4, 5, 6, 7], product((0, 256), repeat=4)):
            obj = Frame(items=values) if n is None else Frame(n=n, items=values)
            try:
                expected = bytes(obj)
            except EncodeError:
                for encode in encoders:
                    with self.assertRaises(EncodeError):
                        encode(obj)
            else:
                for encode in encoders:
                    self.assertEqual(encode(obj), expected)
        self.compare(Frame, (bytes([n]) + bytes(k) for n, k in product(range(3, 10), range(10))))
        with self.assertRaises(EncodeError):
            encoders[1](Frame(items=[256, 256, 256, Trap()]))
        with self.assertRaisesRegex(RuntimeError, 'fourth item'):
            encoders[1](Frame(items=[1, 2, 3, Trap()]))
