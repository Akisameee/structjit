from itertools import product
from random import Random
from unittest import TestCase

from structjit import (
    MANY,
    OPTIONAL,
    Align,
    Assert,
    Bytes,
    DecodeError,
    EncodeError,
    Int,
    Padding,
    Struct,
    UInt,
    UInt8,
    UInt16,
    pos,
    this,
    value,
)
from structjit.python import Search


class BoundaryTests(TestCase):
    def test_conditional_default_only_when_enabled(self):
        class Options(Struct):
            fields = [
                'flags' / UInt8,
                ('marker' / UInt8 == 7) @ this.flags,
            ]

        self.assertEqual(bytes(Options(flags=0)), b'\0')
        self.assertEqual(bytes(Options(flags=1)), b'\x01\x07')
        with self.assertRaises(EncodeError):
            bytes(Options(flags=0, marker=7))

    def test_partial_octet_little_endian(self):
        class Header(Struct):
            fields = [
                'prefix' / UInt(4),
                'number' / UInt(12, endian='little'),
                'delta' / Int(5, endian='little'),
                Padding(3),
            ]

        obj = Header(prefix=10, number=0xDBC, delta=-2)
        raw = bytes.fromhex('ab cd f0')
        self.assertEqual(bytes(obj), raw)
        self.assertEqual(vars(Header.decode(raw)), vars(obj))

    def test_misaligned_and_wide_types(self):
        rng = Random(0)
        for width in (1, 7, 8, 13, 24, 64, 97, 128):
            class Pair(Struct):
                fields = [
                    'x' / Int(width),
                    'data' / Bytes(2),
                    'y' / UInt(width),
                    Align(1) == 0,
                ]

            for _ in range(35):
                x = rng.getrandbits(width) - (1 << (width - 1))
                y = rng.getrandbits(width)
                data = rng.randbytes(2)
                bits = f'{x % (1 << width):0{width}b}{int.from_bytes(data):016b}{y:0{width}b}'
                raw = int(bits + '0' * (-len(bits) % 8), 2).to_bytes((len(bits) + 7) // 8)
                obj = Pair(x=x, y=y, data=data)
                self.assertEqual(vars(Pair.decode(raw)), vars(obj))
                self.assertEqual(bytes(obj), raw)
            with self.assertRaises(EncodeError):
                bytes(Pair(x=1 << (width - 1), data=b'aa', y=0))

    def test_end_assert_and_backtrack_with_partial_byte(self):
        class Item(Struct):
            fields = [
                'a' / UInt(3),
                'b' / UInt(13) | UInt(5),
                Padding(8) == 0,
                Assert(pos.bits == 16),
            ]

        raw = bytes.fromhex('a7 00')
        self.assertEqual(bytes(Item(a=5, b=7)), raw)
        self.assertEqual(Item.decode(raw).b, 7)

    def test_slice_checks_bit_precision_and_zero(self):
        class Item(Struct):
            fields = [
                'numbers' / (UInt(4) * MANY)[1:2][1:],
                'end' / UInt8 == 0,
            ]

        self.assertEqual(Item.decode(b'\x12\0').numbers, [1, 2])
        for wire in [b'\0', b'123\0']:
            with self.assertRaises(DecodeError):
                Item.decode(wire)

        class Empty(Struct):
            fields = ['items' / (UInt8 * MANY)[:0]]

        self.assertEqual(Empty.decode(b'').items, [])
        with self.assertRaises(EncodeError):
            bytes(Empty(items=[0]))

    def test_generator_replay_on_retry(self):
        class Row(Struct):
            fields = [
                'prefix' / UInt8 | UInt16,
                'values' / UInt8 * MANY,
                Assert(pos.bits == 32),
            ]

        self.assertEqual(bytes(Row(prefix=1, values=iter([2, 3]))), b'\0\x01\x02\x03')

    def test_bit_mask_conjunction_and_optional(self):
        class Options(Struct):
            fields = [
                'flags' / UInt8,
                'both' / UInt8 @ (this.flags & 1) @ (this.flags & 2),
                ('extra' / UInt8 > 4) * OPTIONAL,
                'last' / UInt8 == 9,
            ]

        for raw, both, extra in [('0109', None, None), ('030509', 5, None), ('000609', None, 6)]:
            obj = Options.decode(bytes.fromhex(raw))
            self.assertEqual((obj.both, obj.extra), (both, extra))
            self.assertEqual(bytes(obj).hex(), raw)

    def test_ordered_child_paths(self):
        class Child(Struct):
            fields = [
                'n' / UInt8 | UInt16,
                'width' / Bytes(0),
            ]

        class Parent(Struct):
            fields = ['items' / Child * MANY, 'end' / UInt8 == 255]

        def reference(data, i=0):
            for width in (1, 2):
                if i + width <= len(data):
                    n = int.from_bytes(data[i:i + width])
                    for rest, end in reference(data, i + width):
                        yield (n, *rest), end
            if data[i:i + 1] == b'\xff':
                yield (), i + 1

        for size in range(8):
            for sample in product((1, 255), repeat=size):
                raw = bytes(sample)
                paths = [
                    (tuple(child.n for child in obj.items), end // 8)
                    for obj, end in Search(raw).struct(Parent, 0)
                ]
                self.assertEqual(paths, list(reference(raw)), raw)

    def test_ambiguous_example(self):
        class Pair(Struct):
            fields = ['a' / UInt8 | UInt16, 'b' / UInt8 | UInt16]

        raw = bytes.fromhex('010203')
        self.assertEqual(bytes(Pair(a=1, b=515)), raw)
        self.assertEqual(bytes(Pair(a=258, b=3)), raw)
        self.assertEqual(vars(Pair.decode(raw)), dict(a=1, b=515))

    def test_references_and_arithmetic(self):
        class Flags(Struct):
            fields = ['value' / UInt8]

        class Body(Struct):
            fields = [
                'header' / Flags,
                'count' / UInt8(eq=this.header.value >> 4),
                'data' / Bytes(this.count + 1) & (value[0] == 0),
                Assert((pos.bits // 8) == this.count + 3),
            ]

        raw = bytes.fromhex('10 01 00 01')
        self.assertEqual(bytes(Body.decode(raw)), raw)
        with self.assertRaises(DecodeError):
            Body.decode(bytes.fromhex('10 01 01 00'))

    def test_non_integer_dynamic_sizes_are_definition_errors(self):
        for bad in [
            'data' / UInt8 * (this.size / 2),
            'data' / Bytes(this.size / 2),
            'data' / UInt16[:this.size / 2],
        ]:
            cls = type('Bad', (Struct,), {'fields': ['size' / UInt8, bad]})
            with self.assertRaisesRegex(TypeError, 'integer'):
                cls.decode(bytes.fromhex('03 00 00'))

    def test_flat_fields_do_not_consume_recursion_depth(self):
        fields = [f'f{i}' / UInt8 for i in range(1500)]
        cls = type('Flat', (Struct,), {'fields': fields})
        raw = b'\x0b' * len(fields)
        self.assertEqual(bytes(cls.decode(raw)), raw)

    def test_type_constructor_keywords_and_reused_header(self):
        class Header(Struct):
            fields = ['length' / UInt(bits=8), 'data' / Bytes(length=this.length)]

        class Frame(Struct):
            fields = [*Header.fields, 'tail' / UInt(bits=8), 'extra' / Bytes(length=1)]

        raw = bytes.fromhex('01 02 03 04')
        self.assertEqual(bytes(Frame.decode(raw)), raw)
