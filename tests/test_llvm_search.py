import sys
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from structjit import (
    MANY,
    OPTIONAL,
    Align,
    Assert,
    Bytes,
    DecodeError,
    Padding,
    Repeat,
    Struct,
    UInt,
    UInt8,
    UInt16,
    llvm,
    pos,
    this,
    value,
)


def samples(max_width):
    for width in range(max_width + 1):
        for raw in product((0, 1, 255), repeat=width):
            yield bytes(raw)


class Child(Struct):
    fields = ['n' / UInt8 | UInt16]


class Pair(Struct):
    fields = ['items' / Child * 2, 'end' / UInt8 == 255]


class Row(Struct):
    fields = [
        'wide' / UInt(1),
        'count' / UInt(7) > 0,
        'values' / (UInt16 @ this.wide | UInt8) * this.count,
        Align(4) == 0,
        Assert(pos.bits % 32 == 0),
    ]


class LLVMDecoderTests(TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def compile(self, cls):
        return llvm.compile_decoder(cls, directory=Path(self.tmp.name))

    def compare(self, cls, inputs):
        codec = self.compile(cls)
        encode = llvm.compile_encoder(cls, directory=Path(self.tmp.name)).encode
        for raw in inputs:
            try:
                obj = cls.decode(raw)
            except DecodeError:
                with self.assertRaises(DecodeError, msg=raw.hex()):
                    codec.decode(raw)
            else:
                actual = codec.decode(raw)
                self.assertEqual(repr(actual), repr(obj), raw.hex())
                expected = bytes(obj)
                self.assertEqual(bytes(actual), expected)
                self.assertEqual(encode(actual), expected, raw.hex())

    def test_custom_next_is_not_silently_compiled_as_uint(self):
        class Reject(UInt):
            def next(self, search, ctx, supplied, done):
                return None

        class Data(Struct):
            fields = ['n' / Reject(8)]

        with self.assertRaisesRegex(NotImplementedError, 'Reject'):
            Data.decode(b'a')
        with self.assertRaisesRegex(NotImplementedError, 'Reject'):
            self.compile(Data)

    def test_struct_references_share_layout_but_not_bounds(self):
        class Record(Struct):
            fields = ['length' / UInt8, 'a' / Child[this.length], 'b' / Child[1]]

        data = bytes.fromhex('02 0102 03')
        self.compare(Record, [data, b'\x01ab', b'\x02ab', b'\x01abc'])
        obj = self.compile(Record).decode(data)
        self.assertIs(type(obj.a), Child)
        self.assertIs(type(obj.b), Child)
        self.assertEqual((obj.a.n, obj.b.n), (258, 3))

    def test_custom_struct_next_is_not_ignored(self):
        class Custom(Struct):
            fields = ['n' / UInt8]

            @classmethod
            def next(cls, search, ctx, supplied, done):
                return None

        class Wrapped(Struct):
            fields = ['nested' / Custom]

        for layout in (Custom, Wrapped):
            with self.assertRaisesRegex(NotImplementedError, 'Custom'):
                layout.decode(b'a')
            with self.assertRaisesRegex(NotImplementedError, 'Custom'):
                self.compile(layout)

    def test_first_complete_path_matches_python(self):
        self.compare(Pair, samples(max_width=6))

    def test_child_resumes_and_cache_rebinds(self):
        codec = self.compile(Pair)
        self.assertFalse(codec.native.hit)
        self.assertIn('switch i64', codec.native.ir)
        self.assertNotIn('PyDict_DelItem', codec.native.ir)
        self.assertIn('noinline', codec.native.ir)
        other = self.compile(Pair)
        self.assertTrue(other.native.hit)
        decode = other.decode
        del other
        obj = decode(bytes.fromhex('010203ff'))
        self.assertIsInstance(obj.items[0], Child)
        self.assertEqual([x.n for x in obj.items], [1, 515])
        with self.assertRaises(DecodeError):
            decode(b'\1\2\3')

    def test_overwrite_previous_presence(self):
        class Packet(Struct):
            fields = [
                'flags' / UInt8 | UInt16,
                'x' / UInt8 @ (this.flags & 1),
                Assert(this.flags > 255),
                'end' / UInt8 == 255,
            ]

        obj = self.compile(Packet).decode(b'\1\2\xff')
        self.assertEqual(vars(obj), dict(flags=258, x=None, end=255))

    def test_repeat_and_nested_backtracking(self):
        class Group(Struct):
            fields = [
                'rows' / (Child * Repeat(1, 2)) * MANY,
                'end' / UInt8 == 255,
            ]

        self.compare(Group, samples(max_width=6))

    def test_empty_child_and_guards(self):
        class Optional(Struct):
            fields = [
                'flags' / UInt8,
                'x' / (((UInt8 == 1) * OPTIONAL) | UInt16 @ (this.flags & 1)) * MANY,
                'end' / UInt8 == 255,
            ]

        self.compare(Optional, samples(max_width=5))

    def test_length_scopes_and_bytes(self):
        class Item(Struct):
            min_len = max_len = this.size
            fields = [
                'size' / UInt8,
                'flags' / UInt8,
                ('length' / UInt16 @ (this.flags & 8) | UInt8) @ (this.flags & 16),
                'data' / Bytes(this.length) @ (this.flags & 16),
            ]

        class Block(Struct):
            fields = [
                'size' / UInt8,
                'items' / (Item * MANY)[this.size],
                'end' / UInt8 == 255,
            ]

        raw = bytes.fromhex('0b 0200 031000 06180002abcd ff')
        self.compare(Block, [raw, raw + b'\0', b'\0\xff', *[raw[:i] for i in range(len(raw))]])

    def test_dynamic_width_and_alignment(self):
        class Matrix(Struct):
            fields = [
                Padding(4) == 0,
                'count' / UInt(4),
                'length' / UInt8,
                'rows' / (Row * this.count)[this.length],
                'end' / UInt8 == 255,
            ]

        raw = bytes.fromhex('02 0c 02 0b0c 00 82 0102 0304 000000 ff')
        self.compare(Matrix, [raw, *[raw[:i] for i in range(len(raw))], raw[:-2] + b'\x01\xff'])

    def test_growth_and_ownership(self):
        class Items(Struct):
            fields = ['data' / UInt8 * MANY, 'end' / UInt8 == 255]

        codec = self.compile(Items)
        raw = b'\x03' * 8192 + b'\xff'
        codec.decode(raw)
        before = sys.getrefcount(Items), sys.getrefcount(raw)
        for _ in range(20):
            self.assertEqual(codec.decode(raw).data, [3] * 8192)
            with self.assertRaises(DecodeError):
                codec.decode(raw[:-1])
        self.assertEqual((sys.getrefcount(Items), sys.getrefcount(raw)), before)

    def test_no_forward_read_of_stale_slot(self):
        class Bad(Struct):
            fields = ['n' / UInt8 | UInt16, 'x' / UInt8 @ this.future, 'future' / UInt8]

        with self.assertRaisesRegex(NotImplementedError, 'future'):
            self.compile(Bad)

    def test_no_python_search(self):
        class Data(Struct):
            fields = ['limit' / UInt8, 'numbers' / (UInt8 > this.limit) * MANY, 'end' / UInt8 == 0]

        codec = self.compile(Data)
        Data.decode = None
        self.assertEqual(codec.decode(b'\x01\x02\0').numbers, [2])
        with self.assertRaises(DecodeError):
            codec.decode(b'\x01\x01\0')

    def test_partial_byte_offsets_and_little_endian(self):
        class Data(Struct):
            fields = [
                'a' / UInt(3),
                'b' / UInt(24, endian='little'),
                'c' / UInt(13),
            ]

        self.compare(Data, [bytes.fromhex('aabbccddee'), bytes(5), b'\xff' * 5, b'abc'])

    def test_guard_on_absent_value_does_not_see_previous_branch(self):
        class Data(Struct):
            fields = [
                'flags' / UInt8 | UInt16,
                'x' / UInt8 @ (this.flags & 1),
                'y' / UInt8 @ this.x,
                Assert(this.flags > 255),
            ]

        self.compare(Data, [b'\x01\x02', b'\x01\x02\x03'])

    def test_errors_from_child_are_not_backtrackable(self):
        class Checked(Struct):
            fields = ['xs' / (UInt8 * MANY) & (value[0] > 0)]

        class Wrapped(Struct):
            fields = ['item' / Checked | UInt8]

        with self.assertRaises(IndexError):
            self.compile(Wrapped).decode(b'\0')

    def test_repeated_branch_is_overwritten_by_a_different_type(self):
        class Long(Struct):
            fields = ['n' / UInt16]

        class Record(Struct):
            fields = [
                'items' / (Child | Long) * MANY,
                'end' / UInt8 == 255,
            ]

        class One(Struct):
            fields = ['head' / UInt8 | Long, 'end' / UInt8 == 255]

        self.compare(One, [b'\0\1\xff', b'\1\xff', b'\1'])
        self.compare(Record, [b'\1\xff', b'\xff', b'\1\2\3'])

    def test_active_length_and_first_element(self):
        class Data(Struct):
            fields = [
                'data' / (UInt8 * MANY) & (value != []),
                'end' / UInt8 == 255,
            ]

        self.compare(Data, [b'\xff', b'\x01\xff', b'\x01\x02\xff'])
