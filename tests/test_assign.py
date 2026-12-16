from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from structjit import (
    MANY,
    OPTIONAL,
    Assert,
    Bytes,
    DecodeError,
    EncodeError,
    Padding,
    Struct,
    UInt,
    UInt8,
    UInt16,
    branchof,
    countof,
    sizeof,
    this,
    value,
)
from structjit.ir import graph
from structjit.llvm import compile_decoder, compile_encoder


class Assignments(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.tmp = Path(temp.name)

    def codecs(self, cls):
        yield bytes, cls.decode
        for _ in range(2):
            yield (
                compile_encoder(cls, directory=self.tmp).encode,
                compile_decoder(cls, directory=self.tmp).decode,
            )

    def test_default_assignment_and_comparison(self):
        self.assertEqual(UInt8 << 3, UInt8(assign=3))
        self.assertEqual('v' / UInt8 << 3, 'v' / UInt(8, assign=3))
        for invalid in [
            lambda: UInt8(default=3, assign=3),
            lambda: UInt8(default=3) << 4,
            lambda: (UInt8 << 3)(default=4),
        ]:
            with self.assertRaises(ValueError):
                invalid()

        class Frame(Struct):
            fields = [
                'kind' / UInt8 << 7,
                'flags' / UInt8(default=3),
                'v' / UInt8 == 5,
                'other' / UInt8(eq=4),
                'copy' / UInt8 << this.flags + 1,
            ]

        for encode, decode in self.codecs(Frame):
            with self.assertRaises(EncodeError):
                encode(Frame(other=4))
            with self.assertRaises(EncodeError):
                encode(Frame(v=5))
            with self.assertRaises(EncodeError):
                encode(Frame(kind=9, v=5, other=4))
            self.assertEqual(encode(Frame(v=5, other=4)), bytes([7, 3, 5, 4, 4]))
            self.assertEqual(encode(Frame(v=5, other=4, flags=1)), bytes([7, 1, 5, 4, 2]))
            with self.assertRaises(DecodeError):
                decode(bytes([7, 3, 5, 4, 5]))

    def test_input_size_and_count(self):
        class Packet(Struct):
            fields = [
                'length' / UInt16 << sizeof(this.data),
                'data' / Bytes(this.length),
                'count' / UInt8 << countof(this.items),
                'items' / UInt8 * this.count,
            ]

        for encode, decode in self.codecs(Packet):
            packet = Packet(data=b'abc', items=iter([1, 2]))
            raw = b'\0\x03abc\x02\x01\x02'
            self.assertEqual(encode(packet), raw)
            self.assertNotIn('length', vars(packet))
            self.assertEqual(decode(raw).items, [1, 2])
            with self.assertRaises(EncodeError):
                encode(Packet(data=b'abc', length=4, items=[]))
            with self.assertRaises(EncodeError):
                encode(Packet(data=b'', items=[1], count=2))

    def test_backpatch_retried_on_outer_failure(self):
        class Child(Struct):
            fields = [
                'size' / UInt16(endian='little') << sizeof(this.items),
                'items' / ((UInt8 | UInt16) * MANY)[this.size],
            ]

        class Packet(Struct):
            fields = ['child' / Child[5], 'end' / UInt8 << 255]

        for encode, decode in self.codecs(Packet):
            child = Child(items=[1, 2])
            raw = bytes([3, 0, 1, 0, 2, 255])
            self.assertEqual(encode(Packet(child=child)), raw)
            self.assertNotIn('size', vars(child))
            self.assertEqual(decode(raw).child.size, 3)
            self.assertEqual(encode(Packet(child=Child(size=3, items=[1, 2]))), raw)
            with self.assertRaises(EncodeError):
                encode(Packet(child=Child(size=2, items=[1, 2])))
            with self.assertRaises(DecodeError):
                decode(bytes([2, 0, 1, 0, 2, 255]))
        ir = str(graph(Child, encoding=True))
        self.assertEqual(ir.count('ADVANCE 16 @0'), 1)
        self.assertEqual(ir.count('SET buffer(offset(this.size), 16)'), 1)
        self.assertLess(ir.index('FINISH'), ir.index('SET buffer(offset(this.size), 16)'))

    def test_bit_patch_preserves_neighbors_and_range(self):
        class Packet(Struct):
            fields = [
                'a' / UInt(3) << 5,
                'n' / UInt(4) << sizeof(this.items) + 1,
                'b' / UInt(1) << 1,
                'items' / UInt8 * MANY,
            ]

        for encode, decode in self.codecs(Packet):
            raw = bytes([0b10100111, 1, 2])
            self.assertEqual(encode(Packet(items=[1, 2])), raw)
            self.assertEqual(decode(raw).n, 3)
            with self.assertRaises(EncodeError):
                encode(Packet(items=list(range(15))))
            with self.assertRaises(DecodeError):
                decode(bytes([0b10100101, 1, 2]))

    def test_constants_and_shift_expressions(self):
        class Packet(Struct):
            fields = [
                'prefix' / Bytes(2) << b'SJ',
                'kind' / UInt8(default=3),
                'tag' / UInt8(assign=(this.kind << 1) | 1),
            ]

        for encode, decode in self.codecs(Packet):
            self.assertEqual(encode(Packet()), b'SJ\x03\x07')
            self.assertEqual(decode(b'SJ\x04\x09').tag, 9)
            with self.assertRaises(EncodeError):
                encode(Packet(prefix=b'JS'))
            with self.assertRaises(DecodeError):
                decode(b'JS\x03\x07')

    def test_forward_value_and_previous_sizes(self):
        class Packet(Struct):
            fields = [
                'head' / UInt8 << this.last + 1,
                'items' / UInt16 * 2,
                'last' / UInt8 << (sizeof(this.items) + countof(this.items)),
            ]

        for encode, decode in self.codecs(Packet):
            raw = bytes([7, 0, 1, 0, 2, 6])
            self.assertEqual(encode(Packet(items=[1, 2])), raw)
            self.assertEqual(decode(raw).head, 7)
            with self.assertRaises(DecodeError):
                decode(bytes([8]) + raw[1:])

    def test_unresolved_assignment(self):
        class EarlyRead(Struct):
            fields = [
                'size' / UInt8 << sizeof(this.items),
                'items' / UInt8 * this.size,
            ]

        class Cycle(Struct):
            fields = ['a' / UInt8 << this.b, 'b' / UInt8 << this.a]

        for cls in (EarlyRead, Cycle):
            with self.assertRaisesRegex(ValueError, 'assignment'):
                graph(cls, encoding=True)

    def test_assignment_cycle_includes_dependency_path(self):
        class Cycle(Struct):
            fields = ['a' / UInt8 << this.b, 'b' / UInt8 << this.a]

        with self.assertRaisesRegex(ValueError, r'assignment.*a\.value.*b\.value.*a\.value'):
            bytes(Cycle(a=3))
        self.assertEqual(Cycle.decode(b'\x03\x03').b, 3)
        with self.assertRaises(DecodeError):
            Cycle.decode(b'\x03\x04')

    def test_chain_and_diamond_backpatch(self):
        class Packet(Struct):
            fields = [
                'a' / UInt8 << (this.b + this.d),
                'b' / UInt8 << (this.c + 1),
                'd' / UInt8 << (this.c + 2),
                'c' / UInt8,
            ]

        raw = bytes([17, 8, 9, 7])
        for encode, decode in self.codecs(Packet):
            self.assertEqual(encode(Packet(c=7)), raw)
            self.assertEqual(encode(Packet(a=17, b=8, c=7)), raw)
            self.assertEqual(decode(raw).a, 17)
            for wrong in [dict(a=0), dict(b=9), dict(d=0)]:
                with self.assertRaises(EncodeError):
                    encode(Packet(c=7, **wrong))
            with self.assertRaises(DecodeError):
                decode(b'\x01' + raw[1:])

        ir = str(graph(Packet, encoding=True))
        self.assertLess(ir.index('offset(this.b)'), ir.index('offset(this.d)'))
        self.assertLess(ir.index('offset(this.d)'), ir.index('offset(this.a)'))

    def test_previous_pending_field_and_independent_size(self):
        class Packet(Struct):
            fields = [
                'a' / UInt8 << (this.c + 1),
                'b' / UInt8 << (this.a + sizeof(this.a)),
                'width' / UInt8 << sizeof(this.b),
                'c' / UInt8,
            ]

        for encode, decode in self.codecs(Packet):
            raw = bytes([8, 9, 1, 7])
            self.assertEqual(encode(Packet(c=7)), raw)
            self.assertEqual(decode(raw).b, 9)

    def test_measurement_can_supply_last_missing_input_after_a_patch(self):
        class Packet(Struct):
            fields = [
                'total' / UInt8 << (this.delta + countof(this.items)),
                'n' / UInt8 << this.total,
                'delta' / UInt8 << this.flag,
                'flag' / UInt8,
                'items' / UInt8 * this.n,
            ]

        for encode, decode in self.codecs(Packet):
            raw = bytes([2, 2, 0, 0, 4, 5])
            self.assertEqual(encode(Packet(flag=0, items=iter([4, 5]))), raw)
            self.assertEqual(decode(raw).total, 2)
            with self.assertRaises(EncodeError):
                encode(Packet(flag=1, items=[4, 5]))

    def test_layout_cycle_identifies_unavailable_measurement(self):
        class Packet(Struct):
            fields = ['n' / UInt8 << sizeof(this.items), 'items' / UInt8 * this.n]

        with self.assertRaisesRegex(ValueError, r'n\.value.*items\.size.*items\.count.*n\.value'):
            graph(Packet, encoding=True)

    def test_demand_releases_multiple_input_measurements(self):
        class Packet(Struct):
            fields = [
                'n' / UInt8 << (this.prefix + countof(this.xs)),
                'prefix' / UInt8 << (this.zero * countof(this.xs)),
                'zero' / UInt8 << 0,
                'xs' / UInt8 * this.n,
            ]

        for encode, decode in self.codecs(Packet):
            raw = bytes([2, 0, 0, 1, 2])
            self.assertEqual(encode(Packet(xs=iter([1, 2]))), raw)
            self.assertEqual(decode(raw).prefix, 0)

    def test_fixed_count_unblocks_both_conditional_layouts(self):
        class Packet(Struct):
            fields = [
                'n' / UInt8 << (this.flag + countof(this.xs)),
                'flag' / UInt8,
                'body' / (Bytes(this.n) @ this.flag | UInt8),
                'xs' / UInt8 * 2,
            ]

        plan = str(graph(Packet, encoding=True))
        self.assertLess(plan.index('offset(this.n)'), plan.index('ENTER body'))
        for encode, decode in self.codecs(Packet):
            for flag, body, raw in [
                (0, 7, b'\x02\x00\x07\x04\x05'),
                (1, b'abc', b'\x03\x01abc\x04\x05'),
            ]:
                self.assertEqual(encode(Packet(flag=flag, body=body, xs=[4, 5])), raw)
                self.assertEqual(decode(raw).body, body)
                with self.assertRaises(EncodeError):
                    encode(Packet(flag=flag, body=body, xs=[4]))

    def test_dynamic_count_is_not_published_by_one_branch(self):
        class Packet(Struct):
            fields = [
                'n' / UInt8 << (this.flag + countof(this.xs)),
                'flag' / UInt8,
                'body' / (Bytes(this.n) @ this.flag | UInt8),
                'xs' / UInt8 * MANY,
            ]

        with self.assertRaisesRegex(ValueError, 'assignment'):
            graph(Packet, encoding=True)

    def test_check_can_read_a_consumer_of_its_own_assignment(self):
        class Packet(Struct):
            fields = [
                'a' / UInt8 << this.b,
                'b' / UInt8(assign=this.c, match=value == this.a),
                'c' / UInt8,
            ]

        for encode, decode in self.codecs(Packet):
            raw = bytes([3, 3, 3])
            self.assertEqual(encode(Packet(c=3)), raw)
            self.assertEqual(decode(raw).b, 3)
            with self.assertRaises(EncodeError):
                encode(Packet(a=4, c=3))

    def test_late_check_uses_selected_branch_after_retry(self):
        class Packet(Struct):
            fields = [
                'a' / UInt8 << this.tail,
                'b' / (UInt8(assign=this.c, match=value == this.a) | (UInt16 << this.c)),
                'c' / UInt8,
                'tail' / UInt8,
            ]

        for encode, decode in self.codecs(Packet):
            short = bytes([3, 3, 3, 3])
            long = bytes([4, 0, 3, 3, 4])
            self.assertEqual(encode(Packet(c=3, tail=3)), short)
            self.assertEqual(encode(Packet(c=3, tail=4)), long)
            self.assertEqual(decode(long).b, 3)
            with self.assertRaises(DecodeError):
                decode(bytes([4, 3, 3, 4]))

    def test_dependent_patch_recomputed_on_retry_and_guarded_by_branch(self):
        class Child(Struct):
            fields = [
                'flag' / UInt8,
                'a' / ((UInt8 << this.c) @ this.flag | (UInt8 << 4)),
                'b' / UInt8 << (this.a + 1),
                'c' / UInt8 << sizeof(this.word),
                'word' / UInt8 | UInt16,
            ]

        class Packet(Struct):
            fields = ['child' / Child[6]]

        for encode, decode in self.codecs(Packet):
            for flag, a in [(1, 2), (0, 4)]:
                raw = bytes([flag, a, a + 1, 2, 0, 7])
                self.assertEqual(encode(Packet(child=Child(flag=flag, word=7))), raw)
                self.assertEqual(decode(raw).child.b, a + 1)

    def test_assignment_on_selected_branch(self):
        class Packet(Struct):
            fields = [
                'flags' / UInt8,
                'size' / (UInt8 << sizeof(this.data)) @ this.flags | (UInt16 << 1000),
                'data' / UInt16 * 1,
            ]

        for encode, decode in self.codecs(Packet):
            for flags, size, raw in [
                (1, 2, bytes([1, 2, 0, 9])),
                (0, 1000, bytes([0, 3, 232, 0, 9])),
            ]:
                self.assertEqual(encode(Packet(flags=flags, data=[9])), raw)
                self.assertEqual(decode(raw).size, size)
            with self.assertRaises(DecodeError):
                decode(bytes([1, 3, 0, 9]))

    def test_deferred_match_and_width_checks(self):
        class Packet(Struct):
            fields = [
                'size' / UInt8(assign=sizeof(this.data), gt=1),
                'data' / (UInt8 | UInt16),
            ]

        class Impossible(Struct):
            fields = [
                'size' / UInt8(assign=sizeof(this.data), min_len=2),
                'data' / UInt8,
            ]

        for encode, decode in self.codecs(Packet):
            raw = b'\x02\x00\x07'
            self.assertEqual(encode(Packet(data=7)), raw)
            self.assertEqual(decode(raw).data, 7)
        for encode, decode in self.codecs(Impossible):
            with self.assertRaises(EncodeError):
                encode(Impossible(data=1))
            with self.assertRaises(DecodeError):
                decode(b'\x01\x01')

    def test_nested_measurement_after_buffer_growth(self):
        class Body(Struct):
            fields = [
                'count' / UInt16 << countof(this.items),
                'items' / UInt8 * this.count,
            ]

        class Packet(Struct):
            fields = [
                'size' / UInt16 << sizeof(this.body),
                'body' / Body[this.size],
                'tail' / UInt16 << this.size,
            ]

        for encode, decode in self.codecs(Packet):
            raw = b'\x04\x02\x04\x00' + bytes(range(256)) * 4 + b'\x04\x02'
            self.assertEqual(encode(Packet(body=Body(items=iter(raw[4:-2])))), raw)
            self.assertEqual(decode(raw).body.count, 1024)

    def test_choice_of_header_width_retries_patch(self):
        class Packet(Struct):
            fields = [
                'size' / (UInt8 << sizeof(this.data)) | (UInt16 << sizeof(this.data)),
                'data' / UInt8 * 256,
            ]

        for encode, decode in self.codecs(Packet):
            raw = b'\x01\x00' + bytes(range(256))
            self.assertEqual(encode(Packet(data=iter(range(256)))), raw)
            self.assertEqual(decode(raw).size, 256)

    def test_constraint_on_choice_waits_for_patch(self):
        class Packet(Struct):
            fields = [
                'size' / ((UInt8 << sizeof(this.items)) | (UInt16 << 2)) & (value == 1),
                'items' / UInt8 * 1,
            ]

        for encode, decode in self.codecs(Packet):
            raw = b'\x01\x09'
            self.assertEqual(encode(Packet(items=[9])), raw)
            self.assertEqual(decode(raw).size, 1)

    def test_direct_field_references_across_retries(self):
        class Packet(Struct):
            fields = [
                'width' / UInt8 << branchof(this.word),
                'word' / UInt8 | UInt16,
                Assert(sizeof(this.word) == this.width + 1),
                'items' / UInt8 * 2,
                'size' / UInt8 << sizeof(this.word) + sizeof(this.items),
                'count' / UInt8 << countof(this.items),
                'selected' / UInt8 << branchof(this.word),
                Assert(this.selected == 1),
            ]

        for encoding in (False, True):
            ir = str(graph(Packet, encoding=encoding))
            self.assertNotIn('MEASURE', ir)
            self.assertIn('branchof(this.word)', ir)
        for encode, decode in self.codecs(Packet):
            raw = bytes([1, 0, 7, 8, 9, 4, 2, 1])
            self.assertEqual(encode(Packet(word=7, items=[8, 9])), raw)
            self.assertEqual(decode(raw).selected, 1)
            with self.assertRaises(DecodeError):
                decode(bytes([0]) + raw[1:])

    def test_branch_number_for_optional_and_guards(self):
        class Packet(Struct):
            fields = [
                'item' / UInt8 * OPTIONAL,
                'tag' / UInt8 << branchof(this.item),
                'other' / UInt8 @ (branchof(this.item) == 1),
            ]

        for encode, decode in self.codecs(Packet):
            self.assertEqual(encode(Packet(item=3)), b'\x03\x00')
            self.assertEqual(encode(Packet(other=4)), b'\x01\x04')
            self.assertIsNone(decode(b'\x01\x04').item)
            self.assertEqual(decode(b'\x03\x00').item, 3)

    def test_invalid_field_references(self):
        for ref in (countof, branchof):
            class Packet(Struct):
                fields = ['number' / UInt8, Assert(ref(this.number) == 0)]

            with self.assertRaisesRegex(TypeError, ref.__name__):
                graph(Packet)

    def test_sizeof_rejects_partial_bytes_and_retries(self):
        class Packet(Struct):
            fields = [
                'n' / UInt(4) | UInt8,
                'size' / UInt8 << sizeof(this.n),
                'pad' / UInt(4) @ (branchof(this.n) == 0),
            ]

        for encode, decode in self.codecs(Packet):
            self.assertEqual(encode(Packet(n=1)), b'\x01\x01')
            self.assertEqual(decode(b'\x01\x01').n, 1)

    def test_size_boundaries_with_anonymous_padding(self):
        class Body(Struct):
            fields = ['word' / UInt8 | UInt16]

        class Packet(Struct):
            fields = [
                'body' / Body,
                Assert(sizeof(this.body) == 2),
                Padding(8),
                'data' / Bytes(sizeof(this.body)),
                'total' / UInt8 << sizeof(this.body) + sizeof(this.data),
            ]

        for encode, decode in self.codecs(Packet):
            raw = b'\x00\x07\x00ab\x04'
            self.assertEqual(encode(Packet(body=Body(word=7), data=b'ab')), raw)
            self.assertEqual(decode(raw).data, b'ab')
