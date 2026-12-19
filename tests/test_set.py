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
    branchof,
    i,
    pos,
    sizeof,
    this,
    value,
)
from structjit.expr import Expr, structural_key
from structjit.ir import OpType, Role, SetOp, Site, Wire, WireType, graph
from structjit.optimizer import optimize
from tests.support import CodecTestCase


class SetTests(CodecTestCase):
    def test_bound_namespaces_survive_nested_choices_and_optimization(self) -> None:
        class Packet(Struct):
            fields = [
                'tag' / (UInt8 | UInt16),
                'n' / UInt8,
                'rows' / ((UInt8(match=value > i) * (i + 1)) * this.n),
                Assert(branchof(this.tag) == 1),
            ]

        for encoding in (False, True):
            original = graph(Packet, encoding=encoding)
            for plan in (original, optimize(original)):
                tag, n, rows = plan.fields
                inner = plan.sites[plan.results[rows.id].parts[0]]
                item = plan.sites[plan.results[inner.id].parts[0]]
                bounds = {
                    op.site.id: structural_key(op.inputs[0])
                    for block in plan.blocks
                    for op in block.ops
                    if op.type is OpType.INIT
                }
                guards = {
                    structural_key(edge.guard)
                    for block in plan.blocks
                    for edge in block.edges
                }
                self.assertNotEqual(n.index, n.id)
                self.assertEqual(bounds[rows.id], structural_key(n.value))
                self.assertEqual(bounds[inner.id], structural_key(rows.i + 1))
                self.assertIn(structural_key(item.value > inner.i), guards)
                self.assertIn(structural_key(tag.branch == 1), guards)

        raw = bytes.fromhex('01 02 02 01 01 02')
        for encode, decode in self.codecs(Packet):
            obj = decode(raw)
            self.assertEqual(obj.rows, [[1], [1, 2]])
            self.assertEqual(encode(obj), raw)

    def test_later_bytes_reference_keeps_the_original_span(self) -> None:
        class Packet(Struct):
            fields = ['prefix' / UInt8, 'data' / Bytes(2), 'end' / UInt8, Assert(this.data == b'ab')]

        class Bounded(Struct):
            min_len = max_len = 3 + (value.data == b'ab')
            fields = ['prefix' / UInt8, 'data' / Bytes(2), 'end' / UInt8]

        for cls in (Packet, Bounded):
            for encode, decode in self.codecs(cls):
                raw = b'!ab.'
                self.assertEqual(encode(decode(raw)), raw)
                with self.assertRaises(DecodeError):
                    decode(b'!ba.')

    def test_set_rejects_read_only_destinations(self):
        site = Site(0, Role.FIELD, 0, 'n')
        wire = Wire(WireType.INTEGER, 8)
        other = Site(1, Role.FIELD, 1, 'm')
        for dest in (pos, value, site.input, other.value):
            with self.subTest(dest=dest), self.assertRaisesRegex(TypeError, 'writable'):
                SetOp(site, wire, (dest, this.n))

    def test_set_is_an_op_and_the_span_is_an_operand(self):
        class Packet(Struct):
            fields = ['n' / UInt8]

        for encoding in (False, True):
            ops = graph(Packet, encoding=encoding).blocks[0].ops
            transfers = [op for op in ops if op.type is OpType.SET]
            self.assertEqual(
                [op.type for op in ops if op.type not in (OpType.INPUT, OpType.RETURN)],
                [OpType.SET] * len(transfers) + [OpType.ADVANCE],
            )
            self.assertEqual(
                [tuple(map(repr, op.inputs)) for op in transfers],
                [('@0.value', '@0.input'), ('buffer(pos, 8)', '@0.value')]
                if encoding
                else [('@0.value', 'buffer(pos, 8)')],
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
                'tag' / (UInt8 | UInt16),
                'bits' / UInt8 << bitsizeof(this.payload),
                'payload' / Bytes(this.bits // 8),
            ]

        self.assertIn('input_size(@4)', str(graph(Packet, encoding=True)))
        raw = b'\x01\x10ab'
        for encode, decode in self.codecs(Packet):
            self.assertEqual(encode(Packet(tag=1, payload=b'ab')), raw)
            self.assertEqual(decode(raw).bits, 16)
            with self.assertRaises(DecodeError):
                decode(b'\x01\x11ab')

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
