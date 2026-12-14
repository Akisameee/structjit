from unittest import TestCase

from structjit import (
    MANY,
    OPTIONAL,
    SOME,
    Align,
    Assert,
    Bytes,
    DecodeError,
    EncodeError,
    Int,
    Padding,
    Repeat,
    Struct,
    UInt,
    UInt8,
    UInt16,
    pos,
    this,
    value,
)


class PythonTests(TestCase):
    def test_element_and_collection_have_different_candidates(self):
        class Samples(Struct):
            fields = [
                'minimum' / UInt8,
                'values' / (UInt8(match=value > this.minimum) * MANY) & (value != [11]),
                'end' / UInt8 == 0,
            ]

        self.assertEqual('values' / (UInt8 > 10) * MANY, 'values' / UInt8(match=value > 10) * MANY)
        raw = b'\x0a\x0b\x0c\x00'
        self.assertEqual(Samples.decode(raw).values, [11, 12])
        self.assertEqual(bytes(Samples(minimum=10, values=[11, 12])), raw)
        for seq in ([10], [11]):
            with self.assertRaises(DecodeError):
                Samples.decode(bytes([10, *seq, 0]))
            with self.assertRaises(EncodeError):
                bytes(Samples(minimum=10, values=seq))

    def test_guard_lock_and_outer_absence(self):
        class ValueTLV(Struct):
            fields = [
                'flags' / UInt8,
                ('length' / UInt16 @ (this.flags & 8) | UInt8) @ (this.flags & 16),
                'value' / Bytes(this.length) @ (this.flags & 16),
            ]

        for raw, data in [('00', None), ('1000', b''), ('180001ff', b'\xff')]:
            obj = ValueTLV.decode(bytes.fromhex(raw))
            self.assertEqual(obj.value, data)
            self.assertEqual(bytes(obj).hex(), raw)
        with self.assertRaises(DecodeError):
            ValueTLV.decode(bytes.fromhex('1800'))
        with self.assertRaises(EncodeError):
            bytes(ValueTLV(flags=0, length=1, value=b'x'))
        self.assertEqual(bytes(ValueTLV(flags=0)), b'\0')

    def test_interleaved_guard_and_empty(self):
        class Mixed(Struct):
            fields = [
                'flags' / UInt8,
                'x' / UInt16 @ (this.flags & 1) | UInt8 | UInt16 @ (this.flags & 2),
            ]

        for wire, x in [('00', None), ('0002', 2), ('010002', 2), ('020203', 515)]:
            obj = Mixed.decode(bytes.fromhex(wire))
            self.assertEqual(obj.x, x)
        for wire in ['0101', '02', '000203']:
            with self.assertRaises(DecodeError):
                Mixed.decode(bytes.fromhex(wire))
        self.assertEqual(bytes(Mixed(flags=2, x=515)), b'\x02\x02\x03')

    def test_nested_resume_and_atomic_target(self):
        class Child(Struct):
            fields = ['v' / UInt8 | UInt16]

        class Parent(Struct):
            fields = ['inner' / Child & (value.v > 0), 'tail' / UInt8 == 255]

        self.assertEqual(Child.decode(b'\x01\x02').v, 258)
        obj = Parent.decode(b'\x01\x02\xff')
        self.assertEqual(obj.inner.v, 258)
        self.assertEqual(bytes(obj), b'\x01\x02\xff')
        obj.marker = 4
        with self.assertRaises(DecodeError):
            obj.decode_into(b'\x03\x04\x00')
        self.assertEqual(obj.inner.v, 258)
        obj.decode_into(b'\x05\xff')
        self.assertEqual((obj.marker, obj.inner.v), (4, 5))

    def test_encode_resumes_child_after_length_check(self):
        class Child(Struct):
            fields = ['n' / UInt8 | UInt16]

        class Outer(Struct):
            min_len = max_len = this.size
            fields = ['size' / UInt8, 'child' / Child]

        self.assertEqual(bytes(Outer(size=3, child=Child(n=3))), b'\x03\0\x03')
        with self.assertRaises(EncodeError):
            bytes(Outer(size=4, child=Child(n=3)))
        with self.assertRaises(DecodeError):
            Outer.decode(b'\x02\0\x03')

    def test_repeat_empty_path_and_greedy_backtracking(self):
        class Block(Struct):
            fields = [
                'items' / (((UInt8 == 1) * OPTIONAL) | UInt16) * SOME,
                'tail' / UInt8 == 1,
            ]

        obj = Block.decode(bytes.fromhex('01 0203 01'))
        self.assertEqual(obj.items, [1, 515])
        self.assertEqual(bytes(obj).hex(), '01020301')
        with self.assertRaises(DecodeError):
            Block.decode(b'\x01')

        class EmptyBlock(Struct):
            fields = ['items' / (UInt8 @ False) * MANY]

        self.assertEqual(EmptyBlock.decode(b'').items, [])
        with self.assertRaises(EncodeError):
            bytes(EmptyBlock(items=[None]))

    def test_repetition_not_limited_by_python_call_depth(self):
        class Data(Struct):
            fields = ['data' / UInt8 * MANY]

        raw = bytes(range(256)) * 12
        self.assertEqual(bytes(Data.decode(raw)), raw)

    def test_nested_count_and_repeat_range(self):
        class Rows(Struct):
            fields = [
                'count' / UInt8,
                'rows' / (UInt8 * Repeat(1, 2)) * this.count,
            ]

        raw = b'\x02\x01\x02\x03'
        self.assertEqual(Rows.decode(raw).rows, [[1, 2], [3]])
        self.assertEqual(bytes(Rows(count=2, rows=[[1, 2], [3]])), raw)
        for rows in ([[1]], [[1], []], [[1, 2, 3], [4]]):
            with self.assertRaises(EncodeError):
                bytes(Rows(count=2, rows=rows))

    def test_inline_scope_and_length(self):
        class Group(Struct):
            fields = [
                'length' / UInt8,
                'item' / (
                    'kind' / UInt8
                    + 'length' / UInt8
                    + 'data' / Bytes(this.length + 1)
                )[this.length],
            ]

        raw = bytes.fromhex('04 01 01 aabb')
        obj = Group.decode(raw)
        self.assertEqual(obj.item.data, b'\xaa\xbb')
        self.assertEqual(bytes(obj), raw)
        self.assertEqual(bytes(Group(length=4, item=dict(kind=1, length=1, data=b'\xaa\xbb'))), raw)

    def test_bits_padding_and_position(self):
        class Bits(Struct):
            fields = [
                'a' / UInt(3),
                Padding(2) == 0,
                'b' / Int(3),
                Align(4),
                Assert(pos.bits == 32),
                'c' / UInt16(endian='little'),
            ]

        obj = Bits.decode(bytes.fromhex('a5 ffffff 3412'))
        self.assertEqual(vars(obj), dict(a=5, b=-3, c=0x1234))
        self.assertEqual(bytes(obj).hex(), 'a50000003412')
        with self.assertRaises(DecodeError):
            Bits.decode(bytes.fromhex('ad 000000 3412'))

    def test_undefined_refs_are_exceptions(self):
        class Bad(Struct):
            fields = ['x' / UInt8 @ this.unknown | UInt8]

        with self.assertRaisesRegex(NameError, 'unknown'):
            Bad.decode(b'\0')

        class NoCandidate(Struct):
            fields = [Assert(value > 0)]

        with self.assertRaisesRegex(NameError, 'value'):
            NoCandidate.decode(b'')

    def test_immutable_fields_and_names(self):
        f = 'first' / UInt8(gt=0, lt=100) @ (this.flags & 1)
        g = 'x' / f
        self.assertEqual(f.name, 'first')
        self.assertEqual(hash(g), hash('x' / UInt8(gt=0, lt=100) @ (this.flags & 1)))
        self.assertIn(g, [UInt16, (('x' / UInt8 > 0) & (value < 100)) @ (this.flags & 1)])
        self.assertFalse(hasattr(UInt8, 'name'))
        with self.assertRaises(TypeError):
            0 < UInt8 < 10
        with self.assertRaises(TypeError):
            bool(value)
        with self.assertRaises(ValueError):
            'x' / UInt8 | 'y' / UInt16
        for fields in [[UInt8], ['x' / UInt8, 'x' / UInt16]]:
            with self.assertRaises(ValueError):
                type('Bad', (Struct,), dict(fields=fields))

    def test_tree_shows_normalized_candidates(self):
        class Data(Struct):
            fields = [
                'flags' / UInt8,
                'items' / ((UInt8 > 10) | UInt16 @ (this.flags & 2)) * MANY,
            ]

        tree = Data.tree()
        for token in ['Data', 'items', 'Repeat', 'Choice', 'UInt8', 'value > 10', 'when', 'Empty']:
            self.assertIn(token, tree)
