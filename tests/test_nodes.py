from dataclasses import fields
from unittest import TestCase
from weakref import ref

from structjit import (
    MANY,
    Align,
    Assert,
    Bytes,
    DecodeError,
    Field,
    Int,
    Int8,
    Node,
    Padding,
    Struct,
    UInt,
    UInt8,
    UInt16,
    branchof,
    countof,
    pos,
    sizeof,
    this,
    value,
)
from structjit.expr import Attr
from structjit.fields import Field as BoundField
from structjit.ir import AdvanceOp, InitOp, OpType, SetOp, SiteOp, graph
from structjit.ir.lower import BoundGraph
from structjit.nodes import ChoiceNode, RepeatNode
from structjit.python import Search
from structjit.python.search import _Context


class NodeTests(TestCase):
    def test_field_binding_and_mixed_operators(self):
        self.assertIs(Field, BoundField)
        named = 'number' / UInt16
        self.assertEqual(UInt8 | named, 'number' / (UInt8 | UInt16))
        self.assertEqual(named | UInt8, 'number' / (UInt16 | UInt8))
        self.assertNotEqual(named, UInt16)
        self.assertNotEqual(UInt16, named)

        class Record(Struct):
            fields = ['item' / (Padding(8) + named + Align(4))]

        raw = bytes.fromhex('00 0102 00')
        obj = Record.decode(raw)
        self.assertEqual(vars(obj.item), {'number': 258})
        self.assertEqual(bytes(obj), raw)

    def test_comparison_delegates_to_node_operator(self):
        class Special(Node):
            def __gt__(self, other):
                return UInt8

        self.assertIs(('x' / Special() > 0).node, UInt8)

    def test_assertion_equality_does_not_evaluate_expressions(self):
        self.assertIn(Assert(value > 10), (UInt8 > 10).assertions)
        self.assertNotIn(Assert(value > 9), (UInt8 > 10).assertions)

    def test_types_and_operators_build_nodes_until_named(self):
        self.assertEqual([f.name for f in fields(Field)], ['name', 'node'])
        for cls in (UInt, Int, Bytes, Align, Padding):
            self.assertTrue(issubclass(cls, Node))
        self.assertIsInstance(UInt8, UInt)
        self.assertIsInstance(Int8, Int)
        self.assertEqual(UInt8, UInt(8))
        self.assertNotEqual(Int8, UInt8)
        for node in (UInt8, Bytes(2), Align(1), Padding(3), UInt8 | UInt16, UInt8 * MANY):
            self.assertIsInstance(node, Node)
            self.assertFalse(hasattr(node, 'name'))
            self.assertIs(('x' / node).node, node)

        for apply in [
            lambda a: a > 10,
            lambda a: a == 5,
            lambda a: a @ this.present,
            lambda a: a & (value != 1),
            lambda a: a * 3,
            lambda a: a[1:2],
        ]:
            self.assertEqual(apply('n' / UInt8), 'n' / apply(UInt8))
        self.assertEqual(UInt8 | 'n' / UInt16, 'n' / (UInt8 | UInt16))
        self.assertIsInstance(UInt8 + UInt16, Node)

    def test_only_slash_names_nodes_and_fields(self):
        for make in (UInt8, 'x' / UInt8, UInt, Int, Bytes, Padding, Align):
            with self.assertRaises(TypeError):
                make('n')
            with self.assertRaises(TypeError):
                make(name='n')
        self.assertEqual('new' / ('old' / UInt8), 'new' / UInt8)

    def test_constraints_work_on_types_and_instances(self):
        self.assertEqual(UInt(8, gt=0, when=this.flags), (UInt8 > 0) @ this.flags)
        self.assertEqual(Bytes(2, match=value != b'aa'), Bytes(2) & (value != b'aa'))
        self.assertEqual(UInt16(endian='little'), UInt(16, endian='little'))
        self.assertEqual(UInt16.endian, 'big')
        self.assertEqual(UInt(8, eq=3, default=4), UInt8(eq=3, default=4))
        with self.assertRaises(ValueError):
            UInt(8, endian='invalid')
        with self.assertRaises(TypeError):
            Bytes(1, endian='little')

    def test_shared_node_has_separate_sites_and_runtime_state(self):
        calls = []

        class Probe(Search):
            def execute(
                self,
                op: SiteOp | SetOp | AdvanceOp | InitOp,
                ctx: _Context,
            ) -> None:
                if (
                    isinstance(op, SetOp)
                    and op.wire is not None
                    and op.inputs[0]._op == 'var'
                    and op.wire.bits == 8
                ):
                    start = ctx.start + ctx.get(op.site.id, Attr.START)
                    calls.append((self.encoding, start, self.at))
                super().execute(op, ctx)

        shared = UInt8[1] | UInt16

        class Pair(Struct):
            fields = ['a' / shared, 'b' / shared]

        sites = [
            op.site.id
            for block in graph(Pair).blocks
            for op in block.ops
            if isinstance(op, SetOp) and op.wire is not None and op.wire.bits == 8
        ]
        self.assertEqual(len(set(sites)), 2)
        raw = bytes.fromhex('01 0203')
        obj, _ = next(Probe(raw).struct(Pair, 0, complete=True))
        self.assertEqual((obj.a, obj.b), (1, 515))
        encoder = Probe()
        next(encoder.struct(Pair, 0, obj, complete=True))
        self.assertEqual(encoder.data, raw)
        self.assertEqual(
            calls, [(False, 0, 0), (False, 8, 8), (True, 0, 0), (True, 8, 8)],
        )

    def test_unnamed_node_can_precede_a_struct_branch(self):
        class Child(Struct):
            fields = ['n' / UInt16]

        class Packet(Struct):
            fields = ['item' / (UInt8 | Child)]

        self.assertEqual(Packet.decode(b'a').item, 97)
        self.assertEqual(Packet.decode(b'ab').item.n, 0x6162)

    def test_struct_and_guard_normalization(self):
        class Record(Struct):
            fields = [
                'flags' / UInt8,
                'n' / (UInt8 @ (this.flags & 1) | UInt16 @ (this.flags & 2)),
                Padding(0),
                Assert(this.flags < 5),
            ]

        self.assertIsInstance(Record, Node)
        self.assertIs(('child' / Record).node, Record)
        self.assertFalse(hasattr(Record, 'node'))
        self.assertIsInstance(Record * MANY, RepeatNode)
        self.assertIs((Record * MANY).node, Record)
        self.assertTrue(all(isinstance(field, Field) for field in Record.fields[:-1]))
        self.assertIsInstance(Record.fields[-1], Assert)
        choice = Record.fields[1].node
        self.assertIsInstance(choice, ChoiceNode)
        self.assertEqual(len(choice.branches), 3)
        self.assertEqual(
            [type(node).__name__ for _, node in choice.branches],
            ['UIntNode', 'UIntNode', 'EmptyNode'],
        )
        self.assertIsNone(choice.branches[-1][0])
        self.assertIsNone(Record.decode(b'\x00').n)
        with self.assertRaises(DecodeError):
            Record.decode(b'\x02\x01')

    def test_struct_class_is_the_node_for_root_and_child(self):
        calls = []

        class Child(Struct):
            fields = ['n' / UInt8 | UInt16]

        class Probe(Search):
            def open_struct(
                self,
                plan: BoundGraph,
                source: object,
                arguments: tuple[int | None, ...] = (),
            ) -> _Context | None:
                if plan.root is Child:
                    calls.append((self.encoding, self.at))
                return super().open_struct(plan, source, arguments)

        class Container(Struct):
            fields = ['a' / Child, 'b' / Child[2], 'end' / UInt8 << 255]

        self.assertIs(Container.fields[0].node, Child)
        self.assertIsInstance(Child, Node)
        self.assertNotIsInstance(Child(n=1), Node)
        self.assertEqual(next(Probe(b'a').struct(Child, 0, complete=True))[0].n, 97)
        raw = bytes.fromhex('01 0203 ff')
        obj, _ = next(Probe(raw).struct(Container, 0, complete=True))
        self.assertIs(type(obj.b), Child)
        self.assertEqual((obj.a.n, obj.b.n), (1, 515))
        encoder = Probe()
        next(encoder.struct(Container, 0, obj, complete=True))
        self.assertEqual(encoder.data, raw)
        self.assertEqual(calls, [(False, 0), (False, 0), (False, 8), (True, 0), (True, 8)])

    def test_struct_reference_options_do_not_construct_records(self):
        class Child(Struct):
            fields = ['n' / UInt8]

        child = 'child' / Child
        self.assertEqual(child(when=this.flag), child @ this.flag)
        self.assertEqual(child == this.expected, child(eq=this.expected))
        self.assertEqual(hash(child), hash('child' / Child))
        self.assertEqual(Child.assertions, ())

    def test_legacy_declarations_do_not_silently_define_empty_structs(self):
        with self.assertRaisesRegex(TypeError, 'fields'):
            class Legacy(Struct):
                layers = ['n' / UInt8]

    def test_postconditions_stay_inside_guard(self):
        class Data(Struct):
            fields = [
                'flags' / UInt8,
                'n' / ((UInt8 @ this.flags) > 10)[1] | UInt16,
            ]

        self.assertTrue(hasattr(Data.fields[1], 'node'))
        branches = Data.fields[1].node.branches
        self.assertEqual(len(branches), 2)
        self.assertIsNotNone(branches[0][0])
        self.assertTrue(all(isinstance(check, Assert) for check in branches[0][1].assertions))
        self.assertEqual(Data.decode(bytes.fromhex('00 0002')).n, 2)
        with self.assertRaises(DecodeError):
            Data.decode(bytes.fromhex('01 0002'))

    def test_choice_can_be_constrained_as_a_whole(self):
        class Data(Struct):
            fields = ['n' / ((UInt8 | UInt16) & (value > 256)) | UInt8]

        self.assertTrue(hasattr(Data.fields[0], 'node'))
        self.assertEqual(len(Data.fields[0].node.branches), 2)
        self.assertEqual(Data.decode(b'\x01').n, 1)

    def test_branch_defaults_are_local(self):
        class Record(Struct):
            fields = [
                'flags' / UInt8,
                'kind' / (UInt8 << 7) @ this.flags | (UInt8 << 8),
            ]

        self.assertEqual(bytes(Record(flags=0)), b'\0\x08')
        self.assertEqual(bytes(Record(flags=1)), b'\1\x07')


class StackTests(TestCase):
    def test_one_repeat_buffer_across_failed_suffixes(self):
        class Block(Struct):
            fields = ['items' / UInt8 * MANY, 'end' / UInt8 << 255]

        class Probe(Search):
            buffers = []

            def execute(
                self,
                op: SiteOp | SetOp | AdvanceOp | InitOp,
                ctx: _Context,
            ) -> None:
                super().execute(op, ctx)
                if op.type is OpType.FINISH:
                    self.buffers.append(ctx.get(op.site.id))

        search = Probe(b'abc\xff')
        obj, _ = next(search.struct(Block, 0, complete=True))
        self.assertEqual(len(search.buffers), 2)
        self.assertIs(search.buffers[0], obj.items)
        self.assertIs(search.buffers[1], obj.items)
        self.assertEqual(obj.items, [97, 98, 99])

    def test_shared_stack_and_prefix_reuse(self):
        class Child(Struct):
            fields = ['n' / UInt8 | UInt16]

        class Block(Struct):
            fields = ['items' / Child * 2, 'end' / UInt8 << 255]

        class Observed(Search):
            reads = []

            def advance(self, width: int) -> None:
                self.reads.append(self.at)
                return super().advance(width)

        search = Observed(bytes.fromhex('01 02 03 ff'))
        self.assertTrue(hasattr(search, 'stack'))
        results = list(search.struct(Block, 0))
        self.assertEqual([[x.n for x in obj.items] for obj, _ in results], [[1, 515], [258, 3]])
        self.assertEqual(search.reads.count(0), 2)
        self.assertEqual(search.stack, [])

    def test_nested_repeat_snapshots_and_stale_fields(self):
        class Item(Struct):
            fields = ['x' / UInt8 | UInt16, 'y' / UInt8 @ (this.x > 255)]

        class Block(Struct):
            fields = ['items' / (Item * 1) * MANY]

        results = list(Search(b'\x01\x02\x03').struct(Block, 0))
        self.assertEqual(
            [([(row[0].x, row[0].y) for row in obj.items], end) for obj, end in results],
            [
                ([(1, None), (2, None), (3, None)], 24),
                ([(1, None), (2, None)], 16),
                ([(1, None)], 8),
                ([(258, 3)], 24),
                ([], 0),
            ],
        )

    def test_nested_resume_restores_rows_and_child_offsets(self):
        class Child(Struct):
            fields = [
                'n' / UInt8 | UInt16,
                'tag' / UInt8 << (sizeof(this.n) + branchof(this.n)),
            ]

        class Table(Struct):
            fields = ['rows' / (Child * 1) * 2]

        raw = bytes.fromhex('99 01 01 03 01 03 03')
        paths = list(Search(raw).struct(Table, 8))
        self.assertEqual(
            [
                ([row[0].n for row in obj.rows], end)
                for obj, end in paths
            ],
            [([1, 3], 40), ([1, 0x0301], 48), ([0x0101, 0x0103], 56)],
        )

    def test_nested_encode_resumes_defaults_and_reopens_later_children(self):
        calls = []

        def make():
            calls.append(len(calls) + 1)
            return iter([calls[-1]])

        class Child(Struct):
            fields = [
                'n' / UInt8 | UInt16,
                'count' / UInt8 << countof(this.data),
                'data' / (UInt8 * this.count)(default_factory=make),
            ]

        class Table(Struct):
            fields = ['rows' / (Child * 1) * 2, Assert(pos.bits == 56)]

        search = Search()
        paths = [
            (bytes(search.data[:end // 8]), obj)
            for obj, end in search.struct(Table, 0, {'rows': [[{'n': 4}], [{'n': 5}]]})
        ]
        self.assertEqual(calls, [1, 2, 3])
        self.assertEqual(
            [
                (wire.hex(), [row[0].data for row in obj.rows])
                for wire, obj in paths
            ],
            [('04010100050102', [[1], [2]]), ('00040101050103', [[1], [3]])],
        )

    def test_no_future_fields_leak_on_backtrack(self):
        class Frame(Struct):
            fields = [
                'n' / UInt8 | UInt16,
                'x' / UInt8 @ (this.n > 255) @ this.tail,
                'tail' / UInt8 == 255,
            ]

        with self.assertRaisesRegex(NameError, 'tail'):
            Frame.decode(b'\x01\xff\xff')

    def test_repeat_does_not_retain_input_until_cyclic_gc(self):
        class Block(Struct):
            fields = ['items' / UInt8 * MANY]

        search = Search(b'abc')
        weak = ref(search)
        paths = search.struct(Block, 0, complete=True)
        self.assertEqual(next(paths)[0].items, [97, 98, 99])
        paths.close()
        del search
        self.assertIsNone(weak())
