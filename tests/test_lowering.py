from dataclasses import fields, is_dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from structjit import OPTIONAL, Assert, Bytes, Node, Repeat, Struct, UInt8, UInt16, this, value
from structjit.ir import AdvanceOp, InitOp, OpType, ReturnOp, SetOp, SiteOp, graph
from structjit.llvm import compile_decoder, compile_encoder
from structjit.nodes import ChoiceNode, EmptyNode


class LoweringTests(TestCase):
    def test_operation_shapes(self):
        class Child(Struct):
            fields = ['x' / UInt8]

        class Packet(Struct):
            fields = ['n' / UInt8, 'children' / Child * this.n]

        for encoding in (False, True):
            plan = graph(Packet, encoding=encoding)
            ops = {op.type: op for block in plan.blocks for op in block.ops}
            self.assertEqual(set(ops), set(OpType) if encoding else set(OpType) - {OpType.INPUT})
            self.assertIsInstance(ops[OpType.RETURN], ReturnOp)
            self.assertFalse(hasattr(ops[OpType.RETURN], 'site'))
            self.assertIsInstance(ops[OpType.SET], SetOp)
            self.assertIsInstance(ops[OpType.ADVANCE], AdvanceOp)
            self.assertIsInstance(ops[OpType.INIT], InitOp)
            for kind in (OpType.APPEND, OpType.FINISH, OpType.CALL, OpType.RESUME):
                self.assertIsInstance(ops[kind], SiteOp)
                self.assertFalse(hasattr(ops[kind], 'wire'))
            with self.assertRaises(TypeError):
                SiteOp(OpType.SET, plan.fields[0])

    def test_patch_uses_the_reserved_integer_format(self):
        class Packet(Struct):
            fields = ['copy' / UInt16(endian='little') << this.tail, 'tail' / UInt16]

        plan = graph(Packet, encoding=True)
        ops = [
            op
            for block in plan.blocks
            for op in block.ops
            if isinstance(op, (AdvanceOp, SetOp))
            and op.wire is not None
            and op.site is plan.fields[0]
        ]
        self.assertEqual([op.type for op in ops], [OpType.ADVANCE, OpType.SET, OpType.SET])
        self.assertIs(ops[0].wire, ops[1].wire)
        self.assertIs(ops[0].wire, ops[2].wire)
        self.assertEqual(bytes(Packet(tail=0x1234)), b'\x34\x12\x12\x34')

    def test_reused_nested_declaration_has_distinct_sites(self):
        pair = (UInt8 | UInt16) * 2

        class Packet(Struct):
            fields = ['a' / pair, Assert(True), 'b' / pair]

        for encoding in (False, True):
            plan = graph(Packet, encoding=encoding)
            self.assertEqual(tuple(site.id for site in plan.fields), plan.constraints.field_sites)
            self.assertEqual([site.id for site in plan.sites], list(range(len(plan.results))))
            for site in plan.sites:
                for child in plan.results[site.id].parts:
                    self.assertEqual(plan.sites[child].parent, site.id)
            for field in plan.fields:
                item, = plan.results[field.id].parts
                self.assertEqual(len(plan.results[item].parts), 2)

    def test_standalone_assert_only_generates_guards(self):
        class Frame(Struct):
            fields = [Assert(True), 'n' / UInt8, Assert(this.n == 2), Assert(True)]

        for encoding in (False, True):
            plan = graph(Frame, encoding=encoding)
            self.assertEqual(len(plan.fields), 1)
            self.assertEqual(len(plan.results), 1)
            self.assertEqual(sum(len(b.edges) for b in plan.blocks), 3)
            self.assertEqual(sum(len(b.ops) for b in plan.blocks), 5 if encoding else 3)

    def test_assert_does_not_displace_the_next_field_or_child_default(self):
        class Frame(Struct):
            fields = [
                'head' / ('a' / UInt8 + Assert(this.a > 0) + 'b' / UInt8(default=2)),
                Assert(True),
                'size' / UInt8,
                Assert(this.size == 1),
                'body' / Bytes(this.size),
            ]

        self.assertIn('Assert(', Frame.tree())
        obj = Frame(head={'a': 3}, size=1, body=b'x')
        raw = b'\x03\x02\x01x'
        with TemporaryDirectory() as tmp:
            self.assertEqual(bytes(obj), raw)
            self.assertEqual(compile_encoder(Frame, directory=tmp).encode(obj), raw)
            decoded = compile_decoder(Frame, directory=tmp).decode(raw)
            self.assertEqual(vars(decoded.head), {'a': 3, 'b': 2})
            self.assertEqual(decoded.body, b'x')

    def test_optional_lowers_to_an_independent_choice(self):
        node = (UInt8 == 1) * OPTIONAL
        self.assertIsInstance(node, ChoiceNode)
        self.assertIsInstance(node.branches[1][1], EmptyNode)
        self.assertIsInstance((node | UInt16).branches[0][1], ChoiceNode)

        class Packet(Struct):
            fields = ['opt' / node, 'xs' / UInt8 * Repeat(0, 1)]

        with TemporaryDirectory() as cache:
            encode = compile_encoder(Packet, directory=cache).encode
            decode = compile_decoder(Packet, directory=cache).decode
            for raw, opt, xs in [(b'', None, []), (b'a', None, [97]), (b'\x01', 1, [])]:
                self.assertEqual(encode(Packet(opt=opt, xs=xs)), raw)
                self.assertEqual(vars(decode(raw)), dict(opt=opt, xs=xs))
            self.assertEqual(encode(Packet(xs=[])), b'')

    def test_graph_contains_no_declaration_objects(self):
        class Child(Struct):
            fields = ['n' / UInt8]

        class Parent(Struct):
            fields = [
                'k' / UInt8,
                'data' / (((Child | Bytes(this.k)) * 2) & (value != [])),
                'extra' / (UInt16 > 2) * OPTIONAL,
            ]

        def visit(obj):
            self.assertNotIsInstance(obj, Node)
            if is_dataclass(obj):
                for field in fields(obj):
                    visit(getattr(obj, field.name))
            elif isinstance(obj, (tuple, list)):
                for item in obj:
                    visit(item)

        for encoding in (False, True):
            visit(graph(Parent, encoding=encoding))

    def test_compile_from_lowered_layout_after_declarations_disappear(self):
        from structjit.llvm.cache import Layout
        from structjit.llvm.compiler import Compiler
        from structjit.llvm.emitter import API, ENCODE_API
        from structjit.llvm.jit import NativeModule

        class Child(Struct):
            fields = ['kind' / UInt8(default=7), 'n' / UInt8 | UInt16]

        class Frame(Struct):
            fields = ['children' / Child * 2, 'end' / UInt8 << 255]

        encoder, decoder = Layout(Frame, True), Layout(Frame, False)
        # Deliberately bypass the public freeze to detect backend declaration reads.
        for cls in (Frame, Child):
            type.__setattr__(cls, 'fields', None)
        with TemporaryDirectory() as tmp:
            for warm in (False, True):
                enc = NativeModule(encoder, API | ENCODE_API, Path(tmp), Compiler)
                dec = NativeModule(decoder, API, Path(tmp), Compiler)
                self.assertEqual(enc.hit, warm)
                self.assertEqual(dec.hit, warm)
                raw = b'\x07\x01\x07\x01\x02\xff'
                data = {'children': [{'n': 1}, {'n': 258}]}
                self.assertEqual(enc.function('encode')(data), raw)
                obj = dec.function('decode')(raw)
                self.assertIs(type(obj.children[1]), Child)
                self.assertEqual(obj.children[1].n, 258)
