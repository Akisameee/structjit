from unittest import TestCase

from structjit import MANY, Assert, Bytes, Struct, UInt8, UInt16, sizeof, this
from structjit.ir import OpType, graph
from structjit.optimizer import Interval, analyze, optimize


class ConstraintsTests(TestCase):
    def test_repeat_suffix_checks_with_measured_and_explicit_lengths(self):
        class Mixed(Struct):
            fields = ['n' / UInt8, 'xs' / ((UInt8 | UInt16) * 4)[this.n]]

        class Assigned(Struct):
            fields = ['n' / UInt8 << sizeof(this.xs), 'xs' / ((UInt8 | UInt16) * 4)[this.n]]

        for cls in (Mixed, Assigned):
            for encoding in (False, True):
                with self.subTest(cls=cls, encoding=encoding):
                    plan = optimize(graph(cls, encoding=encoding))
                    self.assertIn('bitsizeof(@1.start, pos) +', str(plan))
                    if cls is Assigned and encoding:
                        self.assertIn('input_hint(@0.input)', str(plan))
                        self.assertIn('buffer(@0.start,', str(plan))

    def test_decoding_size_relation_tightens_prior_value(self):
        class Packet(Struct):
            fields = ['n' / UInt8 << sizeof(this.xs), 'xs' / (UInt16 * 4)]

        self.assertEqual(analyze(graph(Packet)).fields[0].value, Interval(8, 8))

    def test_later_opaque_checks_allow_length_pruning(self):
        from structjit import value

        class Packet(Struct):
            fields = [
                'n' / UInt8,
                'xs' / ((UInt8 | UInt16) * 4)[this.n],
                'tail' / (UInt8 * MANY) & (value[0] > 0),
            ]

        self.assertIn('bitsizeof(@1.start, pos) +', str(optimize(graph(Packet))))

    def test_size_assignment_supplies_decode_target_without_redundant_bounds(self):
        class Packet(Struct):
            fields = ['n' / UInt8 << sizeof(this.xs), 'xs' / (UInt8 | UInt16) * 4]

        self.assertIn('bitsizeof(@1.start, pos) +', str(optimize(graph(Packet))))

    def test_nested_repeat_skips_unsupported_suffix_rewrite(self):
        class Packet(Struct):
            fields = ['n' / UInt8, 'xs' / ((UInt8 * this.n) * 4)[this.n]]

        self.assertNotIn('bitsizeof(@1.start, pos) +', str(optimize(graph(Packet, encoding=True))))

    def test_relations_propagate_in_both_directions(self):
        class Packet(Struct):
            fields = [
                'n' / UInt8,
                'items' / UInt16 * this.n,
                'end' / UInt8,
            ]
            max_len = 22

        facts = analyze(graph(Packet))
        self.assertEqual(facts.fields[0].value, Interval(0, 10))
        self.assertEqual(facts.fields[1].count, Interval(0, 10))
        self.assertEqual(facts.fields[1].size, Interval(0, 160))
        self.assertEqual(facts.fields[2].start, Interval(8, 168))
        self.assertEqual(facts.size, Interval(16, 176))

    def test_mixed_widths_do_not_assume_identical_items(self):
        class Packet(Struct):
            fields = ['data' / ((UInt8 | UInt16) * 3)[4]]

        facts = analyze(graph(Packet))
        self.assertTrue(facts.feasible)
        self.assertEqual(facts.size, Interval(32, 32))

    def test_exact_length_tightens_init_without_changing_raw_graph(self):
        class Packet(Struct):
            fields = ['n' / UInt8, 'xs' / (UInt16 * MANY)[this.n]]

        raw = graph(Packet)
        plan = optimize(raw)
        self.assertIs(graph(Packet), raw)
        self.assertIn('Repeat(0, None)', str(raw))
        self.assertIn('@0.value // 2', str(plan))
        self.assertIn('@1.i < @1.hi', str(plan))
        self.assertIn('@0.value % 2', str(plan))

    def test_constant_inputs_use_only_prior_successes(self):
        class Data(Struct):
            fields = [
                'a' / UInt8 == 2,
                'n' / UInt8,
                'first' / Bytes(this.a * 4),
                'second' / Bytes(this.n),
                Assert(this.n == 3),
            ]

        for encoding in (True, False):
            plan = optimize(graph(Data, encoding=encoding))
            inputs = [
                op.inputs[0]
                for block in plan.blocks
                for op in block.ops
                if op.type is OpType.ADVANCE and op.inputs
            ]
            self.assertEqual(inputs[0], 8)
            self.assertEqual(repr(inputs[1]), '@1.value')
            self.assertIn('buffer(pos, byte_bits(8))', str(plan))
            self.assertIn('buffer(pos, byte_bits(@1.value))', str(plan))

    def test_unsatisfiable_layout_still_compiles(self):
        class Impossible(Struct):
            fields = ['n' / UInt8, 'xs' / (UInt16 * this.n)[3]]

        self.assertFalse(analyze(graph(Impossible)).feasible)

    def test_branch_or_item_equality_cannot_replace_an_unrelated_field(self):
        class Data(Struct):
            fields = [
                'n' / UInt8,
                'tag' / (UInt8 == 1) | UInt16,
                'xs' / (UInt8 == 2) * 1,
                'body' / Bytes(this.n),
            ]

        for encoding in (False, True):
            plan = optimize(graph(Data, encoding=encoding))
            self.assertIn('Bytes(@0.value)', str(plan))

    def test_enclosing_bounds_limit_an_unannotated_repeat(self):
        class Block(Struct):
            max_len = 10
            fields = ['n' / UInt8, 'items' / UInt16 * MANY, 'tail' / UInt8]

        raw = graph(Block)
        self.assertEqual(analyze(raw).fields[1].count, Interval(0, 4))
        self.assertIn('Repeat(0, 4)', str(optimize(raw)))

    def test_count_and_byte_size_have_different_units(self):
        class Packet(Struct):
            fields = ['n' / UInt8, 'items' / UInt16 * this.n, Assert(this.n * 2 <= 7)]

        facts = analyze(graph(Packet))
        self.assertEqual(facts.fields[0].value, Interval(0, 3))
        self.assertEqual(facts.size, Interval(8, 56))

    def test_later_index_access_does_not_block_early_rejection(self):
        from structjit import value

        class Data(Struct):
            fields = [
                'n' / UInt8,
                'xs' / (UInt8 * MANY) & (value[0] > 0),
                Assert(this.n < 1),
            ]

        self.assertIn('@0.value <= 0', str(optimize(graph(Data))))
