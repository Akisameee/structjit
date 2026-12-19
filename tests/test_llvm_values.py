from unittest.mock import patch

from structjit import (
    OPTIONAL, Align, Assert, Bytes, DecodeError, EncodeError, Padding, Repeat, Struct, UInt, UInt8, UInt16,
    branchof, parent, this, value,
)
from structjit.expr import Attr, Slot
from structjit.ir import graph
from structjit.llvm.cache import Layout
from structjit.llvm.compiler import Compiler
from structjit.llvm.scan import ScanEmitter
from tests.support import CodecTestCase


def emitted(
    cls: type[Struct],
    *,
    encoding: bool = False,
) -> tuple[set[Slot], list[tuple[Slot, ...]]]:
    """Observe actual reads and checkpoint frames while compiling a single Struct."""
    with (
        patch.object(ScanEmitter, 'load', autospec=True, side_effect=ScanEmitter.load) as load,
        patch.object(ScanEmitter, 'save', autospec=True, side_effect=ScanEmitter.save) as save,
    ):
        Compiler(Layout(cls, encoding, optimize=False))
    reads = {
        (call.args[1], call.args[2] if len(call.args) > 2 else Attr.VALUE)
        for call in load.call_args_list
    }
    return reads, [call.args[2] for call in save.call_args_list]


class ValueTests(CodecTestCase):
    def test_unreachable_alternative_has_no_value_to_save(self) -> None:
        class Packet(Struct):
            fields = ('n' / UInt8 << 0, Padding(8) | Align(this.n))

        for encode, decode in self.codecs(Packet):
            self.assertEqual(decode(bytes(2)).n, 0)
            self.assertEqual(encode(Packet()), bytes(2))
            with self.assertRaises(DecodeError):
                decode(bytes(1))
        plan = graph(Packet)
        _, invalid = plan.results[plan.fields[1].id].parts
        for encoding in (False, True):
            _, (saved,) = emitted(Packet, encoding=encoding)
            self.assertNotIn((invalid, Attr.VALUE), saved)

    def test_guard_only_read_on_resumed_edge(self) -> None:
        class Packet(Struct):
            fields = [
                'flag' / UInt8,
                'n' / (UInt8 | UInt16 @ this.flag),
                'end' / UInt8 << 255,
            ]

        for encode, decode in self.codecs(Packet):
            raw = b'\x01\x02\x03\xff'
            self.assertEqual(decode(raw).n, 515)
            self.assertEqual(encode(Packet(flag=1, n=515)), raw)
            with self.assertRaises(DecodeError):
                decode(b'\x00' + raw[1:])

    def test_nullable_arguments_survive_child_resume(self) -> None:
        class Child(Struct):
            fields = [
                'data' / (Bytes(1) | Bytes(2)),
                Assert(parent.x == parent.y),
                'copy' / UInt8 @ parent.x,
            ]

        class Packet(Struct):
            fields = [
                'flags' / UInt8,
                'x' / UInt8 @ (this.flags & 1),
                'y' / UInt8 @ (this.flags & 2),
                'child' / Child,
                'end' / UInt8 << 255,
            ]

        for encode, decode in self.codecs(Packet):
            for raw in (
                b'\x00ab\xff',
                b'\x03\x00\x00ab\xff',
                b'\x03\x01\x01ab!\xff',
            ):
                obj = decode(raw)
                self.assertEqual(obj.child.data, b'ab')
                self.assertEqual(encode(obj), raw)
            with self.assertRaises(DecodeError):
                decode(b'\x01\x00ab\xff')
            with self.assertRaises(EncodeError):
                encode(Packet(flags=1, x=0, child=Child(data=b'ab')))

    def test_optional_item_and_nested_choice(self) -> None:
        class Packet(Struct):
            fields = [
                'flag' / UInt8,
                'x' / ((UInt8 * OPTIONAL) @ this.flag),
                'tag' / UInt8 << branchof(this.x),
                'items' / ((UInt8 * OPTIONAL) * 2) & (value[0] == this.x),
            ]

        for encode, decode in self.codecs(Packet):
            for raw in (b'\x00\x01', b'\x01\x00', b'\x01\x00\x00\x00\x01'):
                obj = decode(raw)
                self.assertEqual(obj.x, obj.items[0])
                self.assertEqual(encode(obj), raw)

    def test_value_is_scoped_to_each_occurrence(self) -> None:
        test = value > 0

        class Packet(Struct):
            fields = [
                'a' / (UInt8 & test),
                'b' / ((UInt8 & test) | UInt16) * 3,
                'c' / UInt8 << this.a,
            ]

        for encode, decode in self.codecs(Packet):
            obj = decode(b'\x01\x02\x00\x05\x03\x01')
            self.assertEqual(obj.b, [2, 5, 3])
            self.assertEqual(
                encode(Packet(a=1, b=iter([2, 256, 3]))),
                b'\x01\x02\x01\x00\x03\x01',
            )

    def test_liveness_at_retry_and_commit(self) -> None:
        class Packet(Struct):
            fields = [
                'flag' / UInt8,
                'other' / UInt8,
                'n' / (UInt8 | UInt16 @ this.flag),
                'after' / UInt8,
                'copy' / UInt8 << this.after,
            ]

        class Committed(Struct):
            fields = ['flag' / UInt8, 'n' / (UInt8 @ this.flag | UInt16)]

        plan = graph(Packet, encoding=True)
        reads, (saved,) = emitted(Packet, encoding=True)
        self.assertEqual(
            set(saved),
            {(-1, Attr.INPUT), plan.fields[0].value._args, plan.fields[2].input._args},
        )
        self.assertIn((plan.fields[3].id, Attr.VALUE), reads)
        self.assertNotIn((plan.fields[2].id, Attr.VALUE), reads)
        self.assertFalse(emitted(Committed, encoding=True)[1])

        plan = graph(Packet)
        reads, (saved,) = emitted(Packet)
        self.assertEqual(saved, ((plan.fields[0].id, Attr.VALUE),))
        self.assertNotIn((plan.fields[1].id, Attr.VALUE), reads)

    def test_inner_stop_restores_both_counters_and_result_prefixes(self) -> None:
        class Rows(Struct):
            fields = ['rows' / ((UInt8 * Repeat(1, 3)) * 2), 'end' / UInt8 << 255]

        plan = graph(Rows)
        outer = plan.fields[0].id
        inner, = plan.results[outer].parts
        _, captures = emitted(Rows)
        stop, = [
            slots
            for slots in captures
            if (inner, Attr.INDEX) in slots
        ]
        self.assertIn((outer, Attr.INDEX), stop)
        self.assertIn((outer, Attr.RESULT), stop)
        self.assertIn((inner, Attr.RESULT), stop)
        self.assertNotIn((inner, Attr.HIGH), stop)
        for encode, decode in self.codecs(Rows):
            raw = b'\x01\x02\x03\xff'
            obj = decode(raw)
            self.assertEqual(obj.rows, [[1, 2], [3]])
            self.assertEqual(encode(obj), raw)

    def test_first_item_after_growth_and_child_reentry(self) -> None:
        class Row(Struct):
            fields = [
                'head' / UInt8,
                'body' / (Bytes(1) | Bytes(2)),
                'items' / (UInt8 * 80) & (value[0] == this.head),
                Assert(this.head == parent.flag),
            ]

        class Packet(Struct):
            fields = ['flag' / UInt8, 'row' / Row, 'end' / UInt8 << 255]

        raw = bytes([7, 7]) + b'ab' + bytes(range(7, 87)) + b'\xff'
        for encode, decode in self.codecs(Packet):
            packet = decode(raw)
            self.assertEqual(packet.row.items, list(range(7, 87)))
            self.assertEqual(encode(packet), raw)
            packet.row.items[0] = 86
            with self.assertRaises(EncodeError):
                encode(packet)

    def test_present_maximum_and_empty_branch_are_distinct(self) -> None:
        class Packet(Struct):
            fields = [
                'flag' / UInt(1),
                'x' / (UInt(63) @ this.flag | UInt(7) << 0),
                'optional' / UInt8 @ this.flag,
                Assert(this.x != this.optional),
            ]

        for encode, decode in self.codecs(Packet):
            for raw, x in ((b'\x00', 0), (b'\xff' * 8 + b'\x00', (1 << 63) - 1)):
                obj = decode(raw)
                self.assertEqual(obj.x, x)
                self.assertEqual(encode(obj), raw)
