from tempfile import TemporaryDirectory
from unittest import TestCase

from structjit import (
    MANY,
    Align,
    Bytes,
    EncodeError,
    Padding,
    Struct,
    UInt,
    UInt8,
    UInt16,
    pos,
    sizeof,
    this,
)
from structjit.ir import AdvanceOp, InitOp, OpType, SetOp, SiteOp, graph
from structjit.llvm import compile_decoder, compile_encoder
from structjit.python import Search
from structjit.python.search import _Context


class AdvanceTests(TestCase):
    def test_only_advance_moves_the_cursor(self):
        class Packet(Struct):
            fields = [
                'size' / UInt(5) << sizeof(this.items),
                'flags' / UInt(3),
                'items' / (UInt8 * MANY)[this.size],
                'tail' / UInt8 << 255,
            ]

        steps = []

        class Traced(Search):
            def execute(
                self,
                op: SiteOp | SetOp | AdvanceOp | InitOp,
                ctx: _Context,
            ) -> None:
                start = self.at
                super().execute(op, ctx)
                steps.append((op, self.at - start))

        raw = bytes([19, 4, 5, 255])
        for search in (Traced(), Traced(raw)):
            steps.clear()
            obj = Packet(items=[4, 5], flags=3)
            result, end = next(search.struct(Packet, 0, obj, complete=True))
            self.assertEqual(end, 32)
            self.assertEqual(result.size, 2)
            self.assertEqual(bytes(search.data), raw)
            self.assertTrue(all(op.type is OpType.ADVANCE for op, delta in steps if delta))
            size_steps = [
                (op.type, delta)
                for op, delta in steps
                if op.site.name == 'size' and (not isinstance(op, SetOp) or op.wire is not None)
            ]
            self.assertEqual(size_steps.count((OpType.ADVANCE, 5)), 1)
            if search.encoding:
                self.assertEqual(size_steps.count((OpType.SET, 0)), 2)

    def test_dynamic_width_is_bound_once_before_advancing(self):
        class Packet(Struct):
            fields = [
                'tag' / UInt8,
                'data' / Bytes(pos.bits // 8),
                Padding(pos.bits // 4),
                Align(4) == 0,
                'tail' / UInt16,
            ]

        raw = bytes([7, 3, 0, 0, 0, 9])
        obj = Packet(tag=7, data=b'\x03', tail=9)
        for encoding in (True, False):
            plan = graph(Packet, encoding=encoding)
            ops = [op for block in plan.blocks for op in block.ops]
            self.assertEqual(sum(op.type is OpType.ADVANCE for op in ops), 5)
            self.assertTrue(all(
                op.type in (OpType.ADVANCE, OpType.SET)
                for op in ops
                if op.inputs
            ))
            if not encoding:
                transfers = sum(
                    isinstance(op, SetOp) and op.wire is not None
                    for op in ops
                )
                self.assertEqual(transfers, 4)
        self.assertEqual(bytes(obj), raw)
        self.assertEqual(vars(Packet.decode(raw)), vars(obj))
        with TemporaryDirectory() as tmp:
            encode = compile_encoder(Packet, directory=tmp).encode
            decode = compile_decoder(Packet, directory=tmp).decode
            self.assertEqual(encode(obj), raw)
            self.assertEqual(vars(decode(raw)), vars(obj))

    def test_invalid_bytes_length_is_rejected_before_allocating(self):
        class Packet(Struct):
            fields = ['data' / Bytes(1 << 60)]

        with TemporaryDirectory() as tmp:
            for encode in (bytes, compile_encoder(Packet, directory=tmp).encode):
                with self.assertRaises(EncodeError):
                    encode(Packet(data=b'x'))
