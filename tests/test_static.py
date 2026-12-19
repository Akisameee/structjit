from structjit import (
    MANY,
    OPTIONAL,
    Align,
    Assert,
    Bytes,
    DecodeError,
    EncodeError,
    Struct,
    UInt,
    UInt8,
    UInt16,
    bitsizeof,
    countof,
    pos,
    sizeof,
    this,
    value,
)
from structjit.ir import graph
from tests.support import CodecTestCase


class StaticTests(CodecTestCase):
    def test_constants_propagate_without_backpatch(self):
        class Chain(Struct):
            fields = [
                'a' / UInt16 << (this.b + 1),
                'b' / UInt16 << (this.c * 2),
                'c' / UInt16 << sizeof(this.items),
                'items' / UInt16 * 4,
            ]

        plan = str(graph(Chain, encoding=True))
        self.assertNotIn('SET buffer(@', plan)
        self.assertNotIn('sizeof(', plan)
        self.assertIn('sizeof', Chain.tree())
        raw = bytes.fromhex('0011 0010 0008 0001 0002 0003 0004')
        for encode, decode in self.codecs(Chain):
            self.assertEqual(encode(Chain(items=[1, 2, 3, 4])), raw)
            self.assertEqual(encode(decode(raw)), raw)
            for name in ('a', 'b', 'c'):
                with self.assertRaises(EncodeError):
                    encode(Chain(items=[1, 2, 3, 4], **{name: 9}))
            with self.assertRaises(DecodeError):
                decode(b'\x01' + raw[1:])

    def test_symbolic_size_is_ready_before_repeat(self):
        class Packet(Struct):
            fields = [
                'n' / UInt16 << sizeof(this.words),
                'count' / UInt8,
                'words' / UInt16 * this.count,
            ]

        plan = str(graph(Packet, encoding=True))
        self.assertLess(plan.index('buffer(@0.start,'), plan.index('INIT'))
        self.assertNotIn('sizeof(', plan)
        for encode, decode in self.codecs(Packet):
            raw = bytes.fromhex('0004 02 0001 0002')
            self.assertEqual(encode(Packet(count=2, words=[1, 2])), raw)
            self.assertEqual(decode(raw).n, 4)
            with self.assertRaises(EncodeError):
                encode(Packet(n=2, count=2, words=[1, 2]))

    def test_early_size_checks_input_and_releases_dependent_patch(self):
        class Frame(Struct):
            fields = [
                'n' / UInt16 << sizeof(this.words),
                'm' / UInt16 << (this.n + 1),
                'count' / UInt8,
                'body' / Bytes(this.m),
                'words' / UInt16 * this.count,
            ]

        plan = str(graph(Frame, encoding=True))
        self.assertLess(plan.index('buffer(@0.start,'), plan.index('buffer(@1.start,'))
        self.assertLess(plan.index('buffer(@1.start,'), plan.index('INPUT body'))
        self.assertNotIn('input_matches', plan)
        self.assertIn('assigned(', plan)
        raw = bytes.fromhex('0004 0005 02 6162636465 0001 0002')
        inputs = dict(count=2, body=b'abcde', words=[1, 2])
        for encode, decode in self.codecs(Frame):
            self.assertEqual(encode(Frame(**inputs)), raw)
            self.assertEqual(encode(decode(raw)), raw)
            for conflict in (dict(n=3), dict(m=4)):
                with self.assertRaises(EncodeError):
                    encode(Frame(**inputs, **conflict))
            with self.assertRaises(DecodeError):
                decode(b'\x01' + raw[1:])

    def test_constant_size_is_available_to_its_own_position_check(self):
        class Frame(Struct):
            fields = [
                'size' / UInt8(assign=sizeof(this.words), match=value * 2 == pos),
                'words' / UInt16 * 2,
            ]

        def broken():
            raise RuntimeError('read words')
            yield 0

        for encode, decode in self.codecs(Frame):
            raw = bytes.fromhex('04 0001 0002')
            self.assertEqual(encode(Frame(words=[1, 2])), raw)
            self.assertEqual(decode(raw).size, 4)
            with self.assertRaises(EncodeError):
                encode(Frame(size=0, words=broken()))
            with self.assertRaisesRegex(RuntimeError, 'read words'):
                encode(Frame(size=4, words=broken()))

    def test_conditional_layout_can_require_a_measurement_through_an_alias(self):
        class Frame(Struct):
            fields = [
                'n' / UInt8 << (this.flag + countof(this.xs)),
                'm' / UInt8 << this.n,
                'flag' / UInt8,
                'body' / (Bytes(this.m) @ this.flag | UInt8),
                'xs' / UInt8 * 2,
            ]

        for encode, decode in self.codecs(Frame):
            for raw in (b'\x02\x02\x00x\x03\x04', b'\x03\x03\x01abc\x03\x04'):
                frame = decode(raw)
                implicit = Frame(flag=frame.flag, body=frame.body, xs=frame.xs)
                self.assertEqual(encode(implicit), raw)
                self.assertEqual(encode(frame), raw)
                frame.m += 1
                with self.assertRaises(EncodeError):
                    encode(frame)

    def test_constant_count_revisits_the_dependent_layout(self):
        class Packet(Struct):
            fields = [
                'n' / UInt16 << sizeof(this.words),
                'count' / UInt8 << (this.kind + 1),
                'kind' / UInt8 << 3,
                'words' / UInt16 * this.count,
            ]

        self.assertNotIn('SET buffer(@', str(graph(Packet, encoding=True)))
        raw = bytes.fromhex('0008 04 03 0001 0002 0003 0004')
        for encode, decode in self.codecs(Packet):
            self.assertEqual(encode(Packet(words=[1, 2, 3, 4])), raw)
            self.assertEqual(decode(raw).n, 8)

    def test_symbolic_measurements_do_not_expand_exponentially(self):
        fields = ['n' / UInt(32) << sizeof(this.x9), 'base' / UInt8, 'x0' / Bytes(this.base)]
        for index in range(1, 10):
            size = sizeof(getattr(this, f'x{index - 1}'))
            fields.append(f'x{index}' / Bytes(size + size))
        frame = type('Frame', (Struct,), {'fields': fields})
        plan = str(graph(frame))
        self.assertIn('sizeof(@11.start, pos)', plan)
        self.assertEqual(frame.decode(bytes(5)).n, 0)

    def test_fixed_count_is_checked_before_taking_the_snapshot(self):
        class Frame(Struct):
            fields = ['n' / UInt8 << countof(this.xs), 'xs' / UInt8 * 2]

        plan = str(graph(Frame, encoding=True))
        self.assertNotIn('input_count', plan)
        self.assertIn('assigned(2)', plan)
        for encode, decode in self.codecs(Frame):
            self.assertEqual(encode(Frame(xs=iter([3, 4]))), b'\x02\x03\x04')
            with self.assertRaises(EncodeError):
                encode(Frame(xs=[1]))
            with self.assertRaises(DecodeError):
                decode(b'\x01\x03\x04')

    def test_wire_range_rejects_before_iteration(self):
        class Tiny(Struct):
            fields = ['n' / UInt(1) << sizeof(this.xs), 'xs' / UInt8 * 2]

        class Variable(Struct):
            fields = [
                'n' / UInt8 << sizeof(this.xs),
                'count' / UInt8,
                'xs' / UInt16 * this.count,
            ]

        def broken():
            raise RuntimeError('consumed')
            yield 1

        for cls in (Tiny, Variable):
            for encode, _ in self.codecs(cls):
                with self.assertRaises(EncodeError):
                    encode(cls(xs=broken(), count=200))
                if cls is Variable:
                    with self.assertRaisesRegex(RuntimeError, 'consumed'):
                        encode(cls(xs=broken(), count=2))

    def test_layout_formula_is_local_to_the_parent(self):
        class Child(Struct):
            fields = ['x' / UInt8, 'payload' / Bytes(this.x)]

        class Packet(Struct):
            fields = ['n' / UInt16 << sizeof(this.child), 'x' / UInt8, 'child' / Child]

        for encode, decode in self.codecs(Packet):
            raw = bytes.fromhex('0003 05 02 6162')
            self.assertEqual(encode(Packet(x=5, child=Child(x=2, payload=b'ab'))), raw)
            self.assertEqual(decode(raw).n, 3)

    def test_local_constant_gives_a_fixed_child_width(self):
        class Child(Struct):
            fields = ['x' / UInt8 << 2, 'payload' / Bytes(this.x)]

        class Parent(Struct):
            fields = ['n' / UInt8 << sizeof(this.child), 'x' / UInt8, 'child' / Child]

        self.assertNotIn('SET buffer(@', str(graph(Parent, encoding=True)))
        for encode, decode in self.codecs(Parent):
            raw = bytes.fromhex('03 05 02 61 62')
            self.assertEqual(encode(Parent(x=5, child=Child(payload=b'ab'))), raw)
            self.assertEqual(decode(raw).n, 3)

    def test_late_constant_restores_alignment_and_parent_size(self):
        class Child(Struct):
            fields = [
                'n' / UInt8 << countof(this.items),
                'data' / Bytes(this.n),
                Align(4),
                'items' / UInt8 * 1,
            ]

        class Parent(Struct):
            fields = [
                'size' / UInt8 << sizeof(this.child),
                'prefix' / Bytes(this.size),
                'child' / Child,
            ]

        raw = b'\x05abcde\x01A\x00\x00\x07'
        obj = Parent(prefix=b'abcde', child=Child(data=b'A', items=[7]))
        for encode, decode in self.codecs(Parent):
            self.assertEqual(encode(obj), raw)
            self.assertEqual(decode(raw).size, 5)

    def test_fixed_layout_operands_share_the_folded_size(self):
        class Frame(Struct):
            fields = [
                'n' / UInt8 << 2,
                'body' / Bytes(this.n + 1),
                'items' / UInt8 * this.n,
            ]

        for encoding in (False, True):
            text = str(graph(Frame, encoding=encoding))
            self.assertIn('ADVANCE Bytes(3)', text)
            self.assertIn('buffer(pos, byte_bits(3))', text)
            self.assertIn('INIT Repeat(2, 2)', text)
        for encode, decode in self.codecs(Frame):
            raw = bytes.fromhex('02 61 62 63 01 02')
            self.assertEqual(encode(Frame(body=b'abc', items=[1, 2])), raw)
            with self.assertRaises(DecodeError):
                decode(b'\x03' + raw[1:])

    def test_deferred_checks_must_reference_stable_scalars(self):
        class Packet(Struct):
            fields = ['tag' / UInt8(match=value == this.data[0]), 'data' / Bytes(1)]

        for encoding in (False, True):
            with self.assertRaisesRegex(ValueError, 'scalar'):
                graph(Packet, encoding=encoding)

    def test_fixed_and_ambiguous_widths(self):
        class Fixed(Struct):
            fields = [
                'n' / UInt8 << sizeof(this.items),
                'items' / (((UInt(4) == 1) | UInt(4)) * 2),
            ]

        class Mixed(Struct):
            fields = [
                'n' / UInt8 << sizeof(this.items),
                'items' / ((UInt8 | UInt16) * 2),
            ]

        self.assertNotIn('SET buffer(@', str(graph(Fixed, encoding=True)))
        self.assertIn('SET buffer(@', str(graph(Mixed, encoding=True)))
        for encode, decode in self.codecs(Fixed):
            self.assertEqual(encode(Fixed(items=[2, 3])), b'\x01\x23')
            self.assertEqual(decode(b'\x01\x23').n, 1)
        for encode, decode in self.codecs(Mixed):
            for n in (2, 3, 4):
                obj = Mixed(items=[2, 3], n=n)
                self.assertEqual(decode(encode(obj)).n, n)

    def test_child_summary_is_immutable_across_parents(self):
        class Leaf(Struct):
            fields = ['v' / UInt8]

        class Child(Struct):
            fields = ['leaf' / Leaf]

        class Packet(Struct):
            fields = ['n' / UInt8 << sizeof(this.items), 'items' / Child * 2]

        class Wide(Struct):
            fields = ['v' / UInt16]

        first = graph(Packet, encoding=True)
        self.assertNotIn('SET buffer(@', str(first))
        self.assertIs(first, graph(Packet, encoding=True))
        obj = Packet(items=[Child(leaf=Leaf(v=1))] * 2)
        self.assertEqual(bytes(obj), bytes([2, 1, 1]))
        with self.assertRaises(AttributeError):
            Leaf.fields = Wide.fields
        self.assertIs(first, graph(Packet, encoding=True))
        for encode, decode in self.codecs(Packet):
            raw = bytes([2, 1, 1])
            self.assertEqual(encode(obj), raw)
            self.assertEqual(decode(raw).n, 2)

    def test_deep_summaries_are_iterative(self):
        class Leaf(Struct):
            fields = ['v' / UInt8]

        child = Leaf
        for _ in range(1100):
            child = type('Nested', (Struct,), {'fields': ['child' / child]})

        class Packet(Struct):
            fields = ['n' / UInt8 << sizeof(this.body), 'body' / child]

        self.assertNotIn('SET buffer(@', str(graph(Packet, encoding=True)))
        self.assertEqual(bytes(Packet.decode(b'\x01\x02')), b'\x01\x02')

    def test_conflicting_measurement_skips_iterator_but_valid_input_propagates_errors(self):
        def broken():
            yield 1
            raise RuntimeError('consumed')

        for measurement in (sizeof, countof):
            class Frame(Struct):
                fields = ['n' / UInt8 << measurement(this.xs), 'xs' / UInt8 * 2]

            for encode, _ in self.codecs(Frame):
                with self.assertRaises(EncodeError):
                    encode(Frame(n=4, xs=broken()))
                with self.assertRaisesRegex(RuntimeError, 'consumed'):
                    encode(Frame(n=2, xs=broken()))
                with self.assertRaises(EncodeError):
                    encode(Frame(n=4, xs=[1, 2]))

    def test_conflicting_alias_rejects_as_soon_as_the_size_is_known(self):
        def broken():
            raise RuntimeError('read words first')
            yield 0

        aliases = ['a' / UInt16 << (this.b + 1), 'b' / UInt16 << sizeof(this.words)]
        for count in (2, this.count):
            for pair in (aliases, aliases[::-1]):
                class Frame(Struct):
                    fields = [*pair, 'count' / UInt8, 'words' / UInt16 * count]

                for encode, _ in self.codecs(Frame):
                    with self.assertRaises(EncodeError):
                        encode(Frame(a=3, count=2, words=broken()))
                    with self.assertRaisesRegex(RuntimeError, 'read words first'):
                        encode(Frame(a=5, count=2, words=broken()))
                    with self.assertRaises(EncodeError):
                        encode(Frame(a=3, count=2, words=[1, 2]))

    def test_pending_sibling_does_not_delay_a_position_check(self):
        class Frame(Struct):
            fields = [
                'x' / ((UInt8 << this.tail) | UInt16(match=pos == value)),
                'tail' / UInt8,
            ]

        for encode, decode in self.codecs(Frame):
            self.assertEqual(encode(Frame(x=16, tail=1)), bytes([0, 16, 1]))
            self.assertEqual(decode(bytes([0, 16, 1])).x, 16)
            with self.assertRaises(EncodeError):
                encode(Frame(x=8, tail=1))

    def test_invalid_body_rejects_before_fixed_count_iteration(self):
        class Frame(Struct):
            fields = [
                'n' / UInt16 << (this.flag + countof(this.xs)),
                'flag' / UInt8,
                'body' / Bytes(this.n),
                'xs' / UInt8 * 2,
            ]

        def broken():
            yield 1
            raise RuntimeError('consumed before body')

        for encode, _ in self.codecs(Frame):
            with self.assertRaises(EncodeError):
                encode(Frame(flag=0, body=b'', xs=broken()))
            self.assertEqual(
                encode(Frame(flag=0, body=b'ab', xs=iter([1, 2]))),
                b'\x00\x02\x00ab\x01\x02',
            )

    def test_checked_length_can_fold_without_admitting_forward_layout_references(self):
        class Frame(Struct):
            fields = [
                'n' / UInt8 << countof(this.xs),
                'body' / Bytes(this.n),
                'xs' / UInt8 * 2,
            ]

        class Future(Struct):
            fields = ['body' / Bytes(this.n), 'n' / UInt8 << 2]

        for encoding in (False, True):
            self.assertIn('Bytes(2)', str(graph(Frame, encoding=encoding)))
            with self.assertRaisesRegex(NameError, 'this.n'):
                graph(Future, encoding=encoding)
        for encode, decode in self.codecs(Frame):
            with self.assertRaises(DecodeError):
                decode(b'\x01ab\x03\x04')
            with self.assertRaises(EncodeError):
                encode(Frame(n=1, body=b'ab', xs=[3, 4]))
        with self.assertRaises(NameError):
            Future.decode(b'ab\x02')

    def test_fixed_count_propagates_through_an_alias_before_payload(self):
        class Frame(Struct):
            fields = [
                'a' / UInt8 << this.n,
                'n' / UInt8 << countof(this.xs),
                'data' / Bytes(this.a),
                'ys' / UInt8 * 2,
                'xs' / UInt8 * 2,
            ]

        def broken():
            raise RuntimeError('before count check')
            yield 1

        for encode, decode in self.codecs(Frame):
            with self.assertRaises(EncodeError):
                encode(Frame(data=b'X', xs=[1], ys=broken()))
            with self.assertRaisesRegex(RuntimeError, 'before count check'):
                encode(Frame(data=b'XY', xs=[1], ys=broken()))
            raw = bytes.fromhex('02 02 61 62 01 02 03 04')
            self.assertEqual(encode(decode(raw)), raw)
            with self.assertRaises(DecodeError):
                decode(bytes.fromhex('01 01 61 01 02 03 04'))

    def test_forward_measurement_still_supports_an_earlier_layout(self):
        class Frame(Struct):
            fields = [
                'n' / UInt8 << countof(this.xs),
                'body' / Bytes(this.n),
                'count' / UInt8,
                'xs' / UInt8 * this.count,
            ]

        decode_plan = str(graph(Frame))
        self.assertLess(decode_plan.index('@0.value == @2.value'), decode_plan.index('INIT Repeat'))
        for encode, decode in self.codecs(Frame):
            raw = b'\x02ab\x02\x03\x04'
            self.assertEqual(encode(Frame(body=b'ab', count=2, xs=iter([3, 4]))), raw)
            self.assertEqual(decode(raw).xs, [3, 4])
            with self.assertRaises(EncodeError):
                encode(Frame(body=b'ab', count=1, xs=[3, 4]))

    def test_rejected_alternative_does_not_consume_the_iterator_twice(self):
        class Frame(Struct):
            fields = [
                'n' / ((UInt8 << sizeof(this.xs)) | (UInt16 << 9)),
                'xs' / UInt8 * 2,
            ]

        class Once:
            calls = 0

            def __iter__(self):
                self.calls += 1
                if self.calls > 1:
                    raise AssertionError('second iteration')
                return iter([3, 4])

        for encode, decode in self.codecs(Frame):
            xs = Once()
            raw = b'\x00\x09\x03\x04'
            self.assertEqual(encode(Frame(n=9, xs=xs)), raw)
            self.assertEqual(xs.calls, 1)
            self.assertEqual(decode(raw).n, 9)
            rejected = Once()
            with self.assertRaises(EncodeError):
                encode(Frame(n=7, xs=rejected))
            self.assertEqual(rejected.calls, 0)

    def test_only_selected_branch_requests_a_dynamic_snapshot(self):
        class Frame(Struct):
            fields = [
                'flag' / UInt8,
                'n' / ((UInt8 << countof(this.xs)) @ this.flag | UInt8),
                'body' / Bytes(1),
                'xs' / UInt8 * MANY,
            ]

        def broken():
            raise RuntimeError('active iterator')
            yield 1

        for encode, _ in self.codecs(Frame):
            with self.assertRaises(EncodeError):
                encode(Frame(flag=0, n=1, body=b'', xs=broken()))
            with self.assertRaisesRegex(RuntimeError, 'active iterator'):
                encode(Frame(flag=1, n=1, body=b'', xs=broken()))

    def test_dynamic_snapshot_is_reused_after_retrying_an_earlier_choice(self):
        class Frame(Struct):
            fields = [
                'tag' / (UInt8 | UInt16),
                'n' / UInt8 << countof(this.xs),
                'xs' / UInt8 * this.n,
                Assert(pos == 40),
            ]

        for encode, decode in self.codecs(Frame):
            raw = bytes.fromhex('0007 02 03 04')
            self.assertEqual(encode(Frame(tag=7, xs=iter([3, 4]))), raw)
            self.assertEqual(decode(raw).xs, [3, 4])

    def test_forward_match_and_assert_retry(self):
        class Packet(Struct):
            fields = [
                Assert(this.tail > 0),
                'word' / (UInt8(match=value == this.tail) | UInt16),
                'tail' / UInt8,
            ]

        for encode, decode in self.codecs(Packet):
            self.assertEqual(encode(Packet(word=1, tail=1)), b'\x01\x01')
            self.assertEqual(encode(Packet(word=1, tail=2)), b'\0\x01\x02')
            self.assertEqual(decode(b'\0\x01\x02').word, 1)
            with self.assertRaises(EncodeError):
                encode(Packet(word=1, tail=0))
            with self.assertRaises(DecodeError):
                decode(b'\x01\x02')

    def test_unselected_and_absent_checks_are_inactive(self):
        class Packet(Struct):
            fields = [
                'x' / ((UInt8 * OPTIONAL) & (value == this.limit)),
                'limit' / UInt8,
            ]

        for encode, decode in self.codecs(Packet):
            self.assertEqual(encode(Packet(limit=2)), b'\x02')
            self.assertIsNone(decode(b'\x02').x)
            self.assertEqual(decode(b'\x02\x02').x, 2)
            with self.assertRaises(EncodeError):
                encode(Packet(x=1, limit=2))

    def test_assert_on_pending_value_and_future_measure(self):
        class Packet(Struct):
            fields = [
                'a' / UInt8 << this.b,
                Assert(this.a > 0),
                Assert(bitsizeof(this.payload) == 16),
                'b' / UInt8,
                'payload' / UInt8 | UInt16,
            ]

        for encode, decode in self.codecs(Packet):
            self.assertEqual(encode(Packet(b=1, payload=2)), b'\x01\x01\x00\x02')
            self.assertEqual(decode(b'\x01\x01\x00\x02').a, 1)
            with self.assertRaises(EncodeError):
                encode(Packet(b=0, payload=2))

    def test_forward_checks_do_not_escape_dynamic_context(self):
        for field in [
            'a' / UInt8(match=(value + pos) == this.b),
            'a' / UInt8(match=value == this.b) * MANY,
        ]:
            class Packet(Struct):
                fields = [field, 'b' / UInt8]

            for encoding in (True, False):
                with self.assertRaisesRegex(ValueError, 'assertion'):
                    graph(Packet, encoding=encoding)
