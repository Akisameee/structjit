from tempfile import TemporaryDirectory
from unittest import TestCase

from structjit import (
    Assert,
    Bytes,
    DecodeError,
    EncodeError,
    Struct,
    UInt,
    UInt8,
    UInt16,
    bitsizeof,
    pos,
    sizeof,
    this,
)
from structjit.expr import Expr
from structjit.ir import Op, OpType, graph
from structjit.llvm import compile_decoder, compile_encoder


class SetTests(TestCase):
    def codecs(self, cls):
        yield bytes, cls.decode
        with TemporaryDirectory() as tmp:
            yield (
                compile_encoder(cls, directory=tmp).encode,
                compile_decoder(cls, directory=tmp).decode,
            )

    def test_set_rejects_read_only_destinations(self):
        with self.assertRaisesRegex(TypeError, 'writable'):
            Op(OpType.SET, inputs=(pos, this.n))

    def test_set_is_an_op_and_the_span_is_an_operand(self):
        class Packet(Struct):
            fields = ['n' / UInt8]

        for encoding in (False, True):
            ops = graph(Packet, encoding=encoding).blocks[0].ops
            transfers = [op for op in ops if op.type is OpType.SET]
            self.assertEqual(
                [op.type for op in ops[1:2 + len(transfers)]],
                [OpType.SET] * len(transfers) + [OpType.ADVANCE],
            )
            self.assertEqual(
                [(dst._op, src._op) for dst, src in (op.inputs for op in transfers)],
                [('value', 'input'), ('buffer', 'value')] if encoding else [('value', 'buffer')],
            )
            span = transfers[-1].inputs[0 if encoding else 1]
            self.assertIsInstance(span, Expr)
            self.assertEqual(repr(span), 'buffer(pos, 8)')

    def test_sizes_and_pos_are_in_bits(self):
        self.assertEqual(bitsizeof(UInt(13)), 13)
        self.assertEqual(bitsizeof(Bytes(3)), 24)
        self.assertEqual(sizeof(UInt16), 2)
        with self.assertRaises(ValueError):
            sizeof(UInt(13))

        class Body(Struct):
            fields = [
                'flags' / UInt(3),
                Assert(pos == 3),
                'v' / UInt(13),
                Assert(bitsizeof(this.flags) + bitsizeof(this.v) == pos),
                'n' / UInt8 << bitsizeof(this.v),
                'data' / Bytes(pos // 8),
            ]

        class Packet(Struct):
            fields = ['prefix' / UInt8 << 15, 'body' / Body]

        raw = bytes([15, 0xbf, 0xfe, 13]) + b'abc'
        for encode, decode in self.codecs(Packet):
            self.assertEqual(encode(Packet(body=Body(flags=5, v=8190, data=b'abc'))), raw)
            self.assertEqual(decode(raw).body.n, 13)
            with self.assertRaises(DecodeError):
                decode(raw[:-1])

    def test_delayed_bit_size_uses_the_original_target(self):
        class Packet(Struct):
            fields = [
                'n' / UInt8 << bitsizeof(this.items),
                'items' / ((UInt(4) | UInt8) * 2),
                Assert(pos == 24),
            ]

        for encode, decode in self.codecs(Packet):
            raw = bytes([16, 4, 7])
            self.assertEqual(encode(Packet(items=[4, 7])), raw)
            self.assertEqual(decode(raw).items, [4, 7])
            with self.assertRaises(EncodeError):
                encode(Packet(n=8, items=[4, 7]))

    def test_forward_bytes_bit_length(self):
        class Packet(Struct):
            fields = [
                'bits' / UInt8 << bitsizeof(this.payload),
                'payload' / Bytes(this.bits // 8),
            ]

        raw = b'\x10ab'
        for encode, decode in self.codecs(Packet):
            self.assertEqual(encode(Packet(payload=b'ab')), raw)
            self.assertEqual(decode(raw).bits, 16)
            with self.assertRaises(DecodeError):
                decode(b'\x11ab')

    def test_backfill_inside_a_non_byte_aligned_child(self):
        class Body(Struct):
            fields = [
                'width' / UInt(5) << bitsizeof(this.data),
                'data' / (UInt(4) | UInt8),
                Assert(pos == 13),
            ]

        class Packet(Struct):
            fields = ['tag' / UInt(3), 'body' / Body]

        for encode, decode in self.codecs(Packet):
            raw = bytes([0xa8, 3])
            self.assertEqual(encode(Packet(tag=5, body=Body(data=3))), raw)
            self.assertEqual(decode(raw).body.width, 8)
            with self.assertRaises(DecodeError):
                decode(bytes([0xa4, 3]))
