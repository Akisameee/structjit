from tempfile import TemporaryDirectory
from unittest import TestCase

from structjit import MANY, Struct, UInt8, UInt16, pos, this
from structjit.llvm import compile_decoder, compile_encoder


class SearchIRTests(TestCase):
    def test_declarations_no_longer_execute_search(self):
        self.assertFalse(hasattr(UInt8, 'next'))
        self.assertFalse(hasattr(Struct, 'next'))

    def test_inline_loop_and_independent_child(self):
        from structjit.ir import OpType, graph

        class Child(Struct):
            fields = ['x' / UInt8 | UInt16]

        class Frame(Struct):
            fields = ['count' / UInt8, 'items' / (Child * this.count)[3]]

        plan = graph(Frame)
        self.assertIs(plan, graph(Frame))
        self.assertIsNot(plan, graph(Frame, encoding=True))
        ops = [op for block in plan.blocks for op in block.ops]
        kinds = [op.type for op in ops]
        self.assertEqual(kinds.count(OpType.CALL), 1)
        self.assertEqual(kinds.count(OpType.RESUME), 1)
        self.assertEqual(kinds.count(OpType.APPEND), 1)
        append = next(op for op in ops if op.type is OpType.APPEND)
        self.assertIs(append.site, plan.fields[1])
        self.assertEqual(plan.children, ('Child',))
        head = next(
            block
            for block in plan.blocks
            if block.edges and repr(block.edges[0].guard) == '(@1.i < @1.lo)'
        )
        self.assertTrue(head.edges[0].commit)
        self.assertFalse(head.edges[1].commit)
        self.assertEqual(head.edges[0].target, head.edges[1].target)
        self.assertEqual(len(head.edges), 3)
        init = next(op for op in ops if op.type is OpType.INIT)
        self.assertEqual(init.inputs[0]._op, 'var')
        self.assertEqual(init.inputs[0]._args, (0, 'value'))

    def test_position_bound_evaluated_at_entry_and_again_on_reentry(self):
        class Row(Struct):
            fields = ['tag' / UInt8 | UInt16, 'xs' / UInt8 * (pos.bits // 8)]

        with TemporaryDirectory() as cache:
            decode = compile_decoder(Row, directory=cache).decode
            encode = compile_encoder(Row, directory=cache).encode
            for raw in (b'\x07\x01', b'\x01\x02\x03\x04'):
                expected = Row.decode(raw)
                self.assertEqual(vars(decode(raw)), vars(expected))
                self.assertEqual(encode(expected), raw)

    def test_child_rejected_by_caller_then_retried_across_two_levels(self):
        class Leaf(Struct):
            fields = ['v' / UInt8 | UInt16]

        class Middle(Struct):
            fields = ['leaf' / Leaf]

        class Root(Struct):
            fields = ['items' / (Middle[2] * MANY), 'end' / UInt8 == 255]

        raw = bytes.fromhex('0001 0002 ff')
        with TemporaryDirectory() as cache:
            obj = Root.decode(raw)
            self.assertEqual([item.leaf.v for item in obj.items], [1, 2])
            self.assertEqual(repr(compile_decoder(Root, directory=cache).decode(raw)), repr(obj))
            self.assertEqual(bytes(obj), raw)
            self.assertEqual(compile_encoder(Root, directory=cache).encode(obj), raw)

    def test_deep_child_resume_uses_no_python_recursion(self):
        class Leaf(Struct):
            fields = ['n' / UInt8 | UInt16]

        root = Leaf
        for _ in range(1100):
            root = type('Nested', (Struct,), {'fields': ['child' / root]})
        raw = bytes.fromhex('01 02')
        self.assertEqual(bytes(root.decode(raw)), raw)

    def test_graph_display_keeps_branch_order_and_call_boundaries(self):
        from structjit.ir import graph

        class Child(Struct):
            fields = ['n' / UInt8]

        class Packet(Struct):
            fields = [
                'tag' / UInt8,
                'item' / Child @ this.tag | UInt16,
            ]

        text = str(graph(Packet, encoding=True))
        self.assertIn('encode Packet', text)
        self.assertIn('if @0.value commit', text)
        self.assertIn('commit', text)
        self.assertIn('CALL Child', text)
        self.assertIn('RESUME Child', text)
        self.assertEqual(text.count('SET buffer(pos, 8)'), 1)

    def test_graph_cache_tracks_layout_and_subclasses(self):
        from structjit.ir import graph

        class Small(Struct):
            fields = ['x' / UInt8]

        class Wide(Small):
            fields = ['x' / UInt16]

        original = graph(Small)
        self.assertEqual(graph(Wide).name, 'Wide')
        self.assertEqual(Small.decode(b'a').x, 97)
        with self.assertRaises(AttributeError):
            Small.fields = Wide.fields
        self.assertIs(graph(Small), original)
        self.assertEqual(Wide.decode(b'ab').x, 0x6162)

    def test_conditional_edges_only_reference_expressions(self):
        from structjit import OPTIONAL, Assert, Expr, Repeat, value
        from structjit.ir import graph

        class Item(Struct):
            fields = ['n' / UInt8]

        class Frame(Struct):
            fields = [
                'flag' / UInt8,
                'x' / (UInt8 @ this.flag | UInt16) & (value > 0),
                'opt' / UInt8 * OPTIONAL,
                'xs' / (Item * Repeat(1, 3))[1:4],
                'ys' / UInt8 * MANY,
                Assert(True),
            ]

        for encoding in (False, True):
            plan = graph(Frame, encoding=encoding)
            guards = [
                edge.guard
                for block in plan.blocks
                for edge in block.edges
                if edge.guard is not None
            ]
            for guard in guards:
                self.assertIsInstance(guard, Expr)
            text = str(plan)
            loop = plan.fields[3].id
            self.assertIn(f'@{loop}.i < @{loop}.lo', text)
            self.assertIn(f'@{loop}.i < @{loop}.hi', text)
            self.assertIn(f'bitsizeof(@{loop}.start, pos)', text)
            self.assertIn(f'@{plan.results[loop].parts[0]}.pending', text)
            if encoding:
                self.assertIn(f'input_absent(@{plan.fields[2].id}.input)', text)

    def test_item_index_nested_choice_and_retry(self):
        from structjit import i, value

        class Frame(Struct):
            fields = [
                'rows' / (((UInt8 | UInt16) & (value > i)) * (i + 1)) * 2,
            ]

        raw = bytes.fromhex('01 02 00 03')
        with TemporaryDirectory() as cache:
            obj = Frame.decode(raw)
            self.assertEqual(obj.rows, [[1], [2, 3]])
            self.assertEqual(compile_decoder(Frame, directory=cache).decode(raw).rows, obj.rows)
            self.assertEqual(bytes(obj), bytes.fromhex('01 02 03'))
            self.assertEqual(compile_encoder(Frame, directory=cache).encode(obj), bytes(obj))

    def test_index_drives_branches_and_widths(self):
        from structjit import Bytes, i

        class Frame(Struct):
            fields = [
                'xs' / ((UInt8 @ (i == 0) | UInt16) * 2),
                'chunks' / Bytes(i + 1) * 2,
            ]

        raw = bytes.fromhex('01 0002 61 6263')
        with TemporaryDirectory() as cache:
            obj = Frame.decode(raw)
            self.assertEqual(obj.xs, [1, 2])
            self.assertEqual(obj.chunks, [b'a', b'bc'])
            self.assertEqual(bytes(obj), raw)
            self.assertEqual(compile_encoder(Frame, directory=cache).encode(obj), raw)
            self.assertEqual(repr(compile_decoder(Frame, directory=cache).decode(raw)), repr(obj))

    def test_index_is_local_to_struct(self):
        from structjit import i

        class Child(Struct):
            fields = ['v' / UInt8 @ (i == 0)]

        class Outer(Struct):
            fields = ['items' / Child * 2]

        with self.assertRaisesRegex(NameError, 'Repeat'):
            Outer.decode(b'aa')
        with TemporaryDirectory() as cache:
            with self.assertRaisesRegex(NameError, 'Repeat'):
                compile_decoder(Outer, directory=cache)

    def test_absent_candidate_skips_postcondition_evaluation(self):
        from structjit import OPTIONAL, value

        class Frame(Struct):
            fields = [
                'items' / UInt8 * 0,
                'x' / ((UInt8 * OPTIONAL) & (value > 0))[1:2],
            ]

        with TemporaryDirectory() as cache:
            obj = Frame.decode(b'')
            self.assertIsNone(obj.x)
            self.assertIsNone(compile_decoder(Frame, directory=cache).decode(b'').x)
            self.assertEqual(bytes(obj), b'')
            self.assertEqual(compile_encoder(Frame, directory=cache).encode(obj), b'')

    def test_struct_bounds_still_see_the_completed_candidate(self):
        from structjit import value

        class Frame(Struct):
            min_len = max_len = value.length
            fields = ['length' / UInt8]

        raw = b'\x01'
        self.assertEqual(bytes(Frame.decode(raw)), raw)
        with TemporaryDirectory() as cache:
            decode = compile_decoder(Frame, directory=cache).decode
            encode = compile_encoder(Frame, directory=cache).encode
            self.assertEqual(encode(decode(raw)), raw)

    def test_index_survives_branch_retries_and_partial_bit_limits(self):
        from structjit import UInt, i

        class Pair(Struct):
            fields = [
                'items' / ((UInt(4)[1:] | UInt8(eq=i)) * 2)[:1 << 62],
            ]

        with TemporaryDirectory() as cache:
            raw = bytes.fromhex('00 01')
            obj = Pair.decode(raw)
            self.assertEqual(obj.items, [0, 1])
            self.assertEqual(bytes(obj), raw)
            self.assertEqual(compile_decoder(Pair, directory=cache).decode(raw).items, obj.items)
            self.assertEqual(compile_encoder(Pair, directory=cache).encode(obj), raw)
