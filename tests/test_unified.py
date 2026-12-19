"""Shared declaration facts, scheduling safety and search pruning."""

from unittest import TestCase

from structjit import MANY, Assert, Bytes, Struct, UInt, UInt8, UInt16, sizeof, this
from structjit.analysis.expressions import Ref
from structjit.analysis.domain import Interval, Measure, measure, number
from structjit.expr import Attr, Expr, ExprOp
from structjit.ir import graph
from structjit.optimizer import analyze, optimize


class UnifiedTests(TestCase):
    def test_unbounded_aligned_size_stays_unbounded_in_bytes(self):
        ref = Ref(0, Attr.SIZE)
        field = Expr(ExprOp.FIELD, (0, 'data'))
        size = Expr(ExprOp.SIZEOF, (field,))
        bits = Measure(Interval(8), aligned=True)
        self.assertEqual(measure(size, {ref: bits}).bounds, Interval(1))

    def test_exact_interval_is_not_a_replacement(self):
        key = Ref(0, Attr.VALUE)
        n = Expr(ExprOp.FIELD, (0, 'n'))
        inferred = Measure(Interval(3, 3))
        for expr in (n, n + 1, n * 2, n // 2, n % 2, n & 7):
            with self.subTest(expr=expr):
                self.assertIsNone(measure(expr, {key: inferred}).formula)
        self.assertEqual(measure(n + 2, {key: number(3)}).formula, 5)
        self.assertEqual(measure(n // 2, {key: number(3)}).formula, 1)

    def test_unchanged_composites_reuse_the_declaration_width(self):
        class Packet(Struct):
            fields = ['xs' / (UInt8 | UInt16) * 2]

        plan = graph(Packet)
        facts = analyze(plan)
        for shape, width in zip(plan.shapes, facts.widths, strict=True):
            self.assertIs(shape.width, width)

    def test_only_checks_already_passed_can_supply_constants(self):
        class Early(Struct):
            fields = ['tag' / (UInt8 | UInt16), 'n' / UInt8 == 3, 'data' / Bytes(this.n)]

        class Late(Struct):
            fields = ['tag' / (UInt8 | UInt16), 'n' / UInt8, 'data' / Bytes(this.n), Assert(this.n == 3)]

        for encoding in (False, True):
            for cls, expected in ((Early, 'Bytes(3)'), (Late, 'Bytes(@3.value)')):
                plan = graph(cls, encoding=encoding)
                self.assertEqual(analyze(plan).fields[1].value, Interval(3, 3))
                self.assertIn(expected, str(optimize(plan)))

    def test_shared_assignment_and_enclosing_length(self):
        class Frame(Struct):
            max_len = 7
            fields = [
                'n' / UInt8 << sizeof(this.items),
                'items' / (UInt8 | UInt16) * 4,
            ]

        encoder = graph(Frame, encoding=True)
        decoder = graph(Frame)
        for plan in (encoder, decoder):
            facts = analyze(plan)
            self.assertEqual(facts.fields[0].value, Interval(4, 6))
            self.assertEqual(facts.fields[1].size, Interval(32, 48))
        self.assertIs(encoder.constraints, decoder.constraints)
        self.assertIs(analyze(encoder), analyze(decoder))

    def test_assignment_chain_is_bidirectional(self):
        class Frame(Struct):
            max_len = 17
            fields = [
                'n' / UInt16 << sizeof(this.words),
                'm' / UInt16 << (this.n + 1),
                'count' / UInt8,
                'body' / Bytes(this.m),
                'words' / UInt16 * this.count,
                Assert(this.count <= 2),
            ]

        for encoding in (True, False):
            facts = analyze(graph(Frame, encoding=encoding))
            self.assertEqual(facts.fields[0].value, Interval(0, 4))
            self.assertEqual(facts.fields[1].value, Interval(1, 5))
            self.assertEqual(facts.fields[3].size, Interval(8, 40))
            self.assertEqual(facts.size, Interval(48, 112))

    def test_branch_and_item_constraints_stay_local(self):
        class Packet(Struct):
            fields = [
                'tag' / UInt8,
                'x' / ((UInt8 == 3) | (UInt16 << 512)),
                'xs' / ((UInt8 << this.tag) * 0),
            ]

        for encoding in (False, True):
            facts = analyze(graph(Packet, encoding=encoding))
            self.assertEqual(facts.fields[0].value, Interval(0, 255))
            self.assertEqual(facts.fields[1].value, Interval(3, 512))

    def test_child_constraints_are_shared_without_a_lowered_child(self):
        class Child(Struct):
            fields = ['n' / UInt8, 'data' / Bytes(this.n), Assert(this.n == 2)]

        class Parent(Struct):
            fields = ['data' / (Child | UInt16) * 2]

        plan = graph(Parent)
        self.assertIsNone(Child._decode_graph)
        self.assertEqual(analyze(plan).size, Interval(32, 48))
        self.assertIsNone(Child._decode_graph)
        self.assertEqual(analyze(plan, children={0: Interval(16, 16)}).size, Interval(32, 32))
        self.assertEqual(analyze(plan).size, Interval(32, 48))

    def test_deep_summary_is_lazy_and_iterative(self):
        class Leaf(Struct):
            fields = ['x' / UInt8]

        root = Leaf
        for _ in range(1050):
            root = type('Chain', (Struct,), dict(fields=['next_item' / root]))
        plan = graph(root)
        self.assertIsNone(plan.constraints._facts)
        self.assertEqual(analyze(plan).size, Interval(8, 8))
        self.assertIs(analyze(plan), analyze(graph(root, encoding=True)))

    def test_static_suffix_limit_is_independent_of_the_input_hint(self):
        class Frame(Struct):
            max_len = 7
            fields = [
                'n' / UInt8 << sizeof(this.items),
                'items' / (UInt8 | UInt16) * 4,
            ]

        for encoding in (False, True):
            plan = optimize(graph(Frame, encoding=encoding))
            self.assertIn('48 + (@1.i * 8)', str(plan))
            if encoding:
                self.assertIn('input_hint(@0.input)', str(plan))

    def test_multiple_assignments_use_one_length_hint(self):
        class Frame(Struct):
            fields = [
                'tag' / (UInt8 | UInt16),
                'n' / UInt8 << sizeof(this.items),
                'm' / UInt8 << (sizeof(this.items) + 1),
                'items' / (UInt8 | UInt16) * 4,
            ]

        self.assertIn('input_hint(@3.input)', str(optimize(graph(Frame, encoding=True))))

    def test_sizeof_establishes_alignment_only_on_success(self):
        class Frame(Struct):
            fields = [
                'n' / UInt8 << sizeof(this.items),
                'items' / (UInt(4) | UInt8) * 3,
            ]

        for encoding in (False, True):
            facts = analyze(graph(Frame, encoding=encoding))
            self.assertEqual(facts.fields[0].value, Interval(2, 3))
            self.assertEqual(facts.fields[1].size, Interval(16, 24))

    def test_prior_measurement_remains_a_repeat_limit(self):
        class Frame(Struct):
            fields = [
                'n' / UInt8,
                'payload' / Bytes(this.n),
                'data' / (UInt16 * MANY)[sizeof(this.payload)],
            ]

        self.assertIn('sizeof(@1.start, @2.start) // 2', str(optimize(graph(Frame))))

    def test_conditional_constraints_do_not_escape(self):
        class Packet(Struct):
            fields = [
                'n' / UInt8,
                'x' / ((UInt8 & (this.n == 7)) | UInt16),
                'items' / ((UInt8 & (this.n == 8)) * 0),
            ]

        self.assertEqual(analyze(graph(Packet)).fields[0].value, Interval(0, 255))
