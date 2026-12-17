import sys
from collections.abc import Mapping
from random import Random

from structjit import (
    MANY,
    OPTIONAL,
    Align,
    Assert,
    Bytes,
    EncodeError,
    Int8,
    Padding,
    Repeat,
    Struct,
    UInt,
    UInt8,
    UInt16,
    countof,
    pos,
    sizeof,
    this,
    value,
)
from structjit.llvm import compile_decoder, compile_encoder
from tests.support import CodecTestCase


class Child(Struct):
    fields = ['n' / UInt8 | UInt16]


class Pair(Struct):
    fields = ['items' / (Child * 2)[3], 'end' / UInt8 << 255]


class EncoderTests(CodecTestCase):
    def compile(self, cls):
        return compile_encoder(cls, directory=self.directory)

    def compare(self, cls, objects):
        encode = self.compile(cls).encode
        for obj in objects:
            with self.subTest(obj=obj):
                try:
                    expected = bytes(obj)
                except EncodeError:
                    with self.assertRaises(EncodeError):
                        encode(obj)
                else:
                    self.assertEqual(encode(obj), expected)

    def test_encoder_allocates_only_required_dictionaries(self):
        class Plain(Struct):
            fields = ['opt' / UInt8 * OPTIONAL]

        class Generated(Struct):
            fields = ['x' / UInt8(default_factory=lambda: 5)]

        class Row(Struct):
            fields = ['xs' / UInt8 * MANY]

        class Nested(Struct):
            fields = ['row' / Row]

        for cls, data, expected, count in [
            (Plain, {}, b'', 0),
            (Generated, {}, b'\x05', 1),
            (Nested, {'row': {'xs': (3, 4)}}, b'\x03\x04', 1),
        ]:
            with self.subTest(cls=cls):
                codec = self.compile(cls)
                self.assertEqual(codec.encode(data), expected)
                calls = sum(
                    'call ' in line and 'PyDict_New' in line
                    for line in codec.native.ir.splitlines()
                )
                self.assertEqual(calls, count)

    def test_nested_dict_uses_stored_values_for_measurement_and_encoding(self):
        class Data(dict):
            def get(self, *args):
                raise AssertionError('custom lookup')

        class Row(Struct):
            fields = [
                'n' / UInt8 << countof(this.xs),
                'k' / UInt8 << sizeof(this.body),
                'xs' / UInt8 * this.n,
                'body' / Bytes(this.k),
                'end' / UInt8(default=7),
            ]

        class Packet(Struct):
            fields = ['row' / Row]

        obj = Packet(row=Data(xs=(3, 4), body=b'a'))
        for encode in (bytes, self.compile(Packet).encode):
            self.assertEqual(encode(obj), b'\x02\x01\x03\x04a\x07')

    def test_repeat_subclasses_are_validated_and_snapshotted_once(self):
        class Packet(Struct):
            fields = [
                'n' / UInt8 << countof(this.xs),
                'xs' / UInt8 * this.n,
                'again' / UInt8 * MANY,
            ]

        class Custom(tuple):
            def __iter__(self):
                if hasattr(self, 'used'):
                    raise AssertionError('second iteration')
                self.used = True
                return iter((7, 8))

        class ListMapping(list, Mapping):
            pass

        class TupleMapping(tuple, Mapping):
            pass

        for encode in (bytes, self.compile(Packet).encode):
            for items in (Custom((1,)), iter((7, 8)), [7, 8], (7, 8)):
                self.assertEqual(encode(Packet(xs=items, again=items)), b'\x02\x07\x08\x07\x08')
            for mapping in (ListMapping([1]), TupleMapping((1,))):
                with self.assertRaises(EncodeError):
                    encode(Packet(xs=mapping, again=()))

    def test_repeat_shares_list_snapshot_after_mutation(self):
        class Packet(Struct):
            fields = ['xs' / UInt8 * 2, 'middle' / UInt8 * 1, 'again' / UInt8 * 2]

        for encode in (bytes, self.compile(Packet).encode):
            items = [1, 2]

            def mutate():
                items.clear()
                yield 3

            obj = Packet(xs=items, middle=mutate(), again=items)
            self.assertEqual(encode(obj), b'\x01\x02\x03\x01\x02')
            self.assertEqual(items, [])

    def test_iterator_can_remove_parent_tuple_and_pending_input(self):
        class Packet(Struct):
            fields = [
                'copy' / UInt16 << this.tail,
                'rows' / (UInt8 * 1) * 2,
                'tail' / UInt16,
            ]

        for encode in (bytes, self.compile(Packet).encode):
            for tail in (513, 514):
                obj = Packet(copy=int('513'), tail=tail)

                def mutate():
                    del obj.rows
                    del obj.copy
                    yield 3

                obj.rows = (mutate(), (4,))
                if tail == 513:
                    self.assertEqual(encode(obj), b'\x02\x01\x03\x04\x02\x01')
                else:
                    with self.assertRaises(EncodeError):
                        encode(obj)
                self.assertEqual(vars(obj), {'tail': tail})

    def test_nested_resume_and_dict_input(self):
        obj = Pair(items=[Child(n=1), {'n': 2}])
        codec = self.compile(Pair)
        self.assertEqual(codec.encode(obj), bytes.fromhex('01 0002 ff'))
        self.assertNotIn('build_0_Pair', codec.native.ir)
        self.assertNotIn('PyObject_Call', codec.native.ir)
        self.compare(Pair, [
            Pair(items=[Child(n=x), Child(n=y)])
            for x in (1, 300, -1)
            for y in (2, 400, 65536)
        ])

    def test_native_entry_cache_and_errors(self):
        class Data(Struct):
            fields = ['a' / UInt8]

            def encode(self):
                raise AssertionError('Python encoder invoked')

        codec = self.compile(Data)
        self.assertFalse(codec.native.hit)
        again = self.compile(Data)
        self.assertTrue(again.native.hit)
        decoder = compile_decoder(Data, directory=self.directory)
        self.assertNotEqual(again.native.path, decoder.native.path)
        encode = again.encode
        del again
        self.assertEqual(encode(Data(a=42)), b'*')
        with self.assertRaises(TypeError):
            encode()
        for obj in (Data(), Data(a=-1), Data(a=2**100), Data(a=3.5), Child(n=2)):
            with self.assertRaises(EncodeError):
                encode(obj)

    def test_bytes_conditions_and_output_growth(self):
        class TLV(Struct):
            fields = [
                'flags' / UInt8,
                ('length' / UInt16 @ (this.flags & 8) | UInt8) @ (this.flags & 16),
                'data' / Bytes(this.length) @ (this.flags & 16),
            ]

        self.compare(TLV, [
            TLV(flags=0), TLV(flags=16, length=0, data=b''),
            TLV(flags=24, length=5000, data=b'a' * 5000),
            TLV(flags=16, length=4, data=b'abc'),
            TLV(flags=0, length=1, data=b'a'),
            TLV(flags=16, length=3, data=bytearray(b'abc')),
            TLV(flags=16, data=b'a'),
        ])

    def test_conditional_default_and_effective_value(self):
        class Data(Struct):
            fields = [
                'kind' / (UInt8 << 1) | (UInt8 << 2),
                Assert(this.kind == 2),
                'x' / (UInt8 << 42) @ (this.kind & 2),
            ]

        obj = Data()
        self.assertEqual(self.compile(Data).encode(obj), b'\x02*')
        self.assertEqual(vars(obj), {})
        self.compare(Data, [Data(kind=1), Data(x=1), Data(kind=2, x=42)])

    def test_guard_optional_and_repeat(self):
        class Data(Struct):
            fields = [
                'flags' / UInt8,
                'x' / UInt8 @ this.flags | UInt16,
                'y' / (UInt8 > 1) * OPTIONAL,
                'values' / (UInt8 * Repeat(1, 3)) * 2,
            ]

        self.compare(Data, [
            Data(flags=flag, x=x, y=y, values=items)
            for flag in (0, 1)
            for x in (1, 258)
            for y in (None, 0, 2)
            for items in ([[1], [2, 3]], [[1], []], [[1]], [[1, 2, 3, 4], [0]])
        ])

    def test_generator_replay_and_errors(self):
        class Row(Struct):
            fields = [
                'prefix' / UInt8 | UInt16,
                'values' / (UInt8 * MANY) & (value[0] > 0),
                Assert(pos.bits == 32),
            ]

        encode = self.compile(Row).encode
        self.assertEqual(encode(Row(prefix=1, values=iter([2, 3]))), b'\0\1\2\3')
        with self.assertRaises(IndexError):
            encode(Row(prefix=1, values=[]))

        def broken():
            yield 1
            raise RuntimeError('iteration failed')

        with self.assertRaisesRegex(RuntimeError, 'iteration failed'):
            encode(Row(prefix=1, values=broken()))

    def test_backtrack_overwrites_tail_and_partial_bits(self):
        class Data(Struct):
            fields = [
                'prefix' / UInt(3),
                'n' / UInt(13) | UInt(5),
                Assert(pos.bits == 8),
                Padding(5) == 0,
                'end' / UInt(3),
                Align(4),
                'little' / UInt16(endian='little'),
            ]

        self.compare(Data, [
            Data(prefix=7, n=n, end=5, little=0x1234)
            for n in (0, 1, 31, 32, 8000)
        ])

    def test_lifetime_and_reuse(self):
        encode = self.compile(Pair).encode
        child = Child(n=2)
        obj = Pair(items=[child, child])
        refs = sys.getrefcount(child), sys.getrefcount(obj.items), sys.getrefcount(vars(child))
        for _ in range(200):
            self.assertEqual(encode(obj), b'\2\0\2\xff')
            with self.assertRaises(EncodeError):
                encode(Pair(items=[child, None]))
        self.assertEqual(
            (sys.getrefcount(child), sys.getrefcount(obj.items), sys.getrefcount(vars(child))),
            refs,
        )

    def test_empty_and_alignment(self):
        class Empty(Struct):
            fields = []

        class Bits(Struct):
            fields = ['n' / UInt(4) | UInt8]

        self.assertEqual(self.compile(Empty).encode(Empty()), b'')
        self.assertEqual(self.compile(Bits).encode(Bits(n=1)), b'\1')

    def test_variable_width_repeat_and_nested_resume(self):
        class Rows(Struct):
            min_len = max_len = this.length
            fields = ['length' / UInt8, 'rows' / (Child * Repeat(1, 3)) * 2]

        rng = Random(1234)
        objects = []
        for _ in range(250):
            rows = [
                [
                    Child(n=rng.choice((0, 1, 255, 256, 65535)))
                    for _ in range(rng.randint(1, 3))
                ]
                for _ in range(2)
            ]
            objects.append(Rows(length=rng.randrange(3, 14), rows=rows))
        self.compare(Rows, objects)

    def test_large_output_and_nested_inline_structure(self):
        class Frame(Struct):
            fields = [
                'values' / UInt16 * MANY,
                'tail' / ('size' / UInt8 + 'data' / Bytes(this.size)),
            ]

        obj = Frame(values=range(4096), tail={'size': 3, 'data': b'abc'})
        self.assertEqual(self.compile(Frame).encode(obj), bytes(obj))

    def test_resumed_child_overwrites_bytes_and_preserves_input(self):
        class Body(Struct):
            fields = ['n' / UInt16 | UInt8, 'data' / Bytes(2)]

        class Frame(Struct):
            fields = ['body' / Body[3], 'tail' / UInt8]

        data = {'n': 4, 'data': b'ab'}
        obj = Frame(body=data, tail=5)
        self.assertEqual(self.compile(Frame).encode(obj), b'\x04ab\x05')
        self.assertIs(obj.body, data)

    def test_unsupported_layout(self):
        class Data(Struct):
            fields = ['n' / Int8]

        with self.assertRaises(NotImplementedError):
            self.compile(Data)
