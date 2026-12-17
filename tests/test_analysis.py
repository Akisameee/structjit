"""Behavior shared by Python and both native search graphs."""

from collections import UserDict
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from structjit import (
    MANY, OPTIONAL, Align, Assert, Bytes, DecodeError, EncodeError, Padding,
    Struct, UInt8, UInt16, countof, i, sizeof, this, value,
)
from structjit.ir import graph
from structjit.llvm.cache import Layout
from structjit.llvm.compiler import Compiler
from structjit.llvm.emitter import API, ENCODE_API
from structjit.llvm.jit import NativeModule


class AnalysisTests(TestCase):
    def codecs(self, cls):
        yield bytes, cls.decode
        with TemporaryDirectory() as tmp:
            for optimize in (False, True):
                pair = []
                for encoding in (True, False):
                    layout = Layout(cls, encoding, optimize=optimize)
                    api = API | ENCODE_API if encoding else API
                    module = NativeModule(layout, api, Path(tmp), Compiler)
                    pair.append(module.function('encode' if encoding else 'decode'))
                yield tuple(pair)

    def check_error(self, error, label, expr, func, arg):
        with self.assertRaises(error) as caught:
            func(arg)
        exc = caught.exception
        message = ' '.join([str(exc), *getattr(exc, '__notes__', ())])
        self.assertIn(label, message)
        self.assertIn(expr, message)

    def test_forward_missing_operand_and_diagnostic(self):
        class Header(Struct):
            fields = ['a' / UInt8 << (this.b + 1), 'b' / UInt8 * OPTIONAL]

        for encode, decode in self.codecs(Header):
            self.check_error(TypeError, 'Header.a', 'this.b', encode, Header())
            self.check_error(TypeError, 'Header.a', 'this.b', decode, bytes([0]))
            self.assertEqual(encode(Header(b=0)), bytes([1, 0]))
            self.assertEqual(decode(bytes([1, 0])).b, 0)

    def test_forward_truth_of_absent_field(self):
        class Checked(Struct):
            fields = [Assert(this.b), 'b' / UInt8 * OPTIONAL]

        for encode, decode in self.codecs(Checked):
            with self.assertRaises(EncodeError):
                encode(Checked())
            with self.assertRaises(DecodeError):
                decode(b'')
            self.assertEqual(decode(bytes([1])).b, 1)

    def test_nested_missing_match_keeps_activation(self):
        class Frame(Struct):
            fields = [
                'x' / (((UInt8 * OPTIONAL) | UInt16) & (value == this.tail)),
                'tail' / UInt8,
            ]

        for encode, decode in self.codecs(Frame):
            self.assertEqual(encode(Frame(tail=3)), bytes([3]))
            self.assertIsNone(decode(bytes([3])).x)
            self.assertEqual(decode(bytes([0, 0])).x, 0)
            self.assertEqual(decode(bytes([0, 3, 3])).x, 3)
            with self.assertRaises(DecodeError):
                decode(bytes([0, 3]))

    def test_missing_length_and_incompatible_input(self):
        class Frame(Struct):
            fields = ['f' / UInt8, 'n' / UInt8 @ this.f, 'x' / (Bytes(this.n) | UInt8)]

        for encode, decode in self.codecs(Frame):
            self.assertEqual(encode(Frame(f=0, x=1)), bytes([0, 1]))
            self.check_error(TypeError, 'Frame.x', 'this.n', encode, Frame(f=0, x=b''))
            self.check_error(TypeError, 'Frame.x', 'this.n', decode, bytes([0, 1]))

    def test_nested_expression_error_does_not_retry(self):
        class Row(Struct):
            fields = ['xs' / (UInt8 * MANY) & (value[0] > 0)]

        class Frame(Struct):
            fields = ['item' / (Row | UInt8)]

        for encode, decode in self.codecs(Frame):
            self.check_error(IndexError, 'Row.xs', 'value[0]', encode, Frame(item=Row(xs=[])))
            self.check_error(IndexError, 'Row.xs', 'value[0]', decode, bytes([0]))

    def test_native_overflow_retains_branch_origin(self):
        class Packet(Struct):
            fields = [
                'n' / UInt8,
                'data' / (UInt8 | UInt16 @ (this.n << 62)),
            ]

        for index, (encode, decode) in enumerate(self.codecs(Packet)):
            if index == 0:
                # Python integers have no corresponding fixed width limit.
                self.assertEqual(decode(bytes([2, 0, 0])).data, 0)
                continue
            self.assertEqual(decode(bytes([2, 0])).data, 0)
            self.assertEqual(encode(Packet(n=2, data=0)), bytes([2, 0]))
            self.check_error(
                OverflowError, 'Packet.data', 'fields[1] when (this.n << 62)',
                decode, bytes([2, 0, 0]),
            )
            self.check_error(
                OverflowError, 'Packet.data', 'fields[1] when (this.n << 62)',
                encode, Packet(n=2, data=256),
            )

    def test_zero_alignment_after_folding(self):
        class Bad(Struct):
            fields = ['n' / UInt8 << 0, Align(this.n)]

        for encoding in (False, True):
            for optimize in (False, True):
                module = Compiler(Layout(Bad, encoding, optimize=optimize)).module
                self.assertNotRegex(str(module), r'urem i64 [^,]+, 0\b')
        for encode, decode in self.codecs(Bad):
            with self.assertRaises(EncodeError):
                encode(Bad())
            with self.assertRaises(DecodeError):
                decode(bytes([0]))

    def test_structural_errors_have_one_binding_phase(self):
        for fields in [
            ['x' / (UInt8 | UInt16 @ this.y), 'y' / UInt8],
            ['x' / UInt8 @ this.unknown],
            ['x' / UInt8 @ (i == 0)],
            [Assert(value > 1)],
        ]:
            cls = type('Invalid', (Struct,), dict(fields=fields))
            for encoding in (False, True):
                with self.subTest(fields=fields), self.assertRaises(NameError):
                    graph(cls, encoding=encoding)

    def test_ambiguous_field_declarations(self):
        with self.assertRaises(TypeError):
            this['n']
        for item in [
            '_op' / UInt8,
            '_args' / UInt8,
            'x' / (UInt8 | Padding(8)),
            'x' / ((UInt8 | Align(1)) * MANY),
            'x' / (Padding(8) * 2),
        ]:
            with self.subTest(item=item), self.assertRaises(ValueError):
                type('Invalid', (Struct,), dict(fields=[item]))

    def test_nested_dict_contract(self):
        class Child(Struct):
            fields = ['v' / UInt8]

        class Frame(Struct):
            fields = ['child' / Child]

        for encode, _ in self.codecs(Frame):
            self.assertEqual(encode(Frame(child=dict(v=7))), bytes([7]))
            with self.assertRaises(EncodeError):
                encode(Frame(child=UserDict(v=7)))

    def test_freeze_layout(self):
        class Header(Struct):
            fields = ['v' / UInt8]

        for name in ('fields', 'min_len', 'max_len'):
            with self.assertRaises(AttributeError):
                setattr(Header, name, ())
            with self.assertRaises(AttributeError):
                delattr(Header, name)

        class Wide(Header):
            fields = ['v' / UInt16]

        self.assertEqual(bytes(Wide(v=1)), bytes([0, 1]))

    def test_shared_facts_by_scope(self):
        size = this.n * 2

        class Small(Struct):
            fields = ['n' / UInt8, 'xs' / Bytes(size)]

        class Fixed(Struct):
            fields = ['n' / UInt8 << 3, 'xs' / Bytes(size)]

        graph(Small)
        info = Small._analysis
        graph(Small, encoding=True)
        self.assertIs(info, Small._analysis)
        graph(Fixed)
        self.assertEqual(info.sizes[1].bounds.hi, 510 * 8)
        self.assertEqual(Fixed._analysis.sizes[1].exact, 48)
        self.assertIsNone(info.sizes[1].exact)

    def test_direct_child_summaries_only(self):
        class Leaf(Struct):
            fields = ['x' / UInt8]

        cls = Leaf
        for _ in range(80):
            cls = type('Nest', (Struct,), dict(fields=['k' / UInt8 << 0, 'item' / cls]))
        graph(cls, encoding=True)
        for depth in range(80, 0, -1):
            self.assertEqual(cls._analysis.size.exact, 8 * (depth + 1))
            cls, = cls._analysis.children
        self.assertIs(cls, Leaf)

    def test_encoded_layout_requires_dominating_values(self):
        class Conditional(Struct):
            fields = [
                'flag' / UInt8,
                'n' / ((UInt8 << this.tail) @ this.flag | (UInt8 << 1)),
                'body' / (Bytes(this.n) @ (this.flag == 0) | UInt8),
                'tail' / UInt8,
            ]

        with self.assertRaisesRegex(ValueError, 'n.value.*tail.value'):
            graph(Conditional, encoding=True)
        self.assertEqual(Conditional.decode(bytes([1, 7, 3, 7])).body, 3)

    def test_operators_and_expression_visitors(self):
        from structjit.expr import ExprOp, rewrite, structural_key, walk

        expr = this.n + this.n
        self.assertIs(expr._op, ExprOp.ADD)
        self.assertEqual(structural_key(expr), structural_key(this.n + this.n))
        self.assertEqual(sum(term._op == ExprOp.MEMBER for term in walk(expr)), 2)
        self.assertIs(rewrite(expr, lambda term: None), expr)

    def test_optimizer_consumes_child_summary_without_declarations(self):
        from structjit.optimizer import analyze

        class Child(Struct):
            fields = ['n' / UInt16]

        class Parent(Struct):
            fields = ['body' / Child * 3]

        plan = graph(Parent)
        self.assertEqual(analyze(plan).size.exact, 48)
        self.assertIs(plan.shapes, graph(Parent, encoding=True).shapes)

    def test_shared_arithmetic_does_not_skip_errors(self):
        class Packet(Struct):
            fields = [
                'n' / UInt8 << 7,
                'xs' / UInt8 * (this.n // 2),
                'tail' / Bytes(this.n % 2),
            ]

        plan = graph(Packet)
        self.assertEqual(Packet._analysis.size.exact, 40)
        self.assertIn('Repeat(3, 3)', str(plan))
        for encode, decode in self.codecs(Packet):
            raw = bytes([7, 0, 1, 2, 3])
            self.assertEqual(encode(decode(raw)), raw)

        class Error(Struct):
            fields = ['n' / UInt8 << 0, 'xs' / UInt8 * (1 // this.n)]

        graph(Error)
        with self.assertRaises(ZeroDivisionError):
            Error.decode(bytes([0]))

    def test_missing_direct_assignment_retries_but_arithmetic_raises(self):
        class Frame(Struct):
            fields = [
                'f' / UInt8,
                'n' / UInt8 @ this.f,
                'x' / ((UInt8 << this.n) | (UInt16 << 2)),
            ]

        for encode, decode in self.codecs(Frame):
            self.assertEqual(encode(Frame(f=0)), bytes([0, 0, 2]))
            self.assertEqual(decode(bytes([0, 0, 2])).x, 2)

    def test_repeat_diagnostic_identifies_upper_bound(self):
        from structjit import Repeat

        class Ranges(Struct):
            fields = [
                'lo' / UInt8, 'hi' / UInt8 * OPTIONAL,
                'items' / UInt8 * Repeat(this.lo, this.hi + 1),
            ]

        for encode, decode in self.codecs(Ranges):
            self.check_error(TypeError, 'Ranges.items', 'this.hi', encode, Ranges(lo=0, items=[]))
            self.check_error(TypeError, 'Ranges.items', 'this.hi', decode, bytes([0]))

    def test_folded_alignment_can_backtrack(self):
        class Packet(Struct):
            fields = ['n' / UInt8 << 0, Align(this.n) | Padding(8)]

        for encode, decode in self.codecs(Packet):
            self.assertEqual(encode(Packet()), bytes(2))
            self.assertEqual(decode(bytes(2)).n, 0)

    def test_dual_scope_index_and_origin(self):
        class Frame(Struct):
            fields = ['v' / ((UInt8 & (value == i)) * 2) * 2]

        for encode, decode in self.codecs(Frame):
            raw = bytes([0, 1, 0, 1])
            self.assertEqual(encode(decode(raw)), raw)

    def test_long_chain_of_sites_reuses_one_analysis(self):
        class Frame(Struct):
            fields = [
                'n' / UInt8 << countof(this.items),
                'data' / Bytes(this.n),
                'items' / UInt16 * 3,
            ]

        decode = graph(Frame)
        encode = graph(Frame, encoding=True)
        self.assertIs(encode.shapes, decode.shapes)
        self.assertIs(encode.shapes, Frame._analysis.shapes)
        self.assertIn('Bytes(3)', str(encode))

    def test_optional_bytes_skip_delayed_check_without_retaining_content(self):
        class Frame(Struct):
            fields = [
                'data' / ((Bytes(1) * OPTIONAL) & (this.tail > 0)),
                'tail' / UInt8,
            ]

        for encode, decode in self.codecs(Frame):
            self.assertEqual(encode(Frame(tail=0)), bytes([0]))
            self.assertIsNone(decode(bytes([0])).data)
            self.assertEqual(decode(bytes([4, 1])).data, bytes([4]))
            with self.assertRaises(DecodeError):
                decode(bytes([4, 0]))

    def test_unreachable_nested_unknown_field_is_rejected(self):
        class Child(Struct):
            fields = ['n' / UInt8]

        class Invalid(Struct):
            fields = ['child' / Child, 'v' / (UInt8 | UInt16 @ (this.child.typo == 1))]

        with self.assertRaisesRegex(NameError, 'typo'):
            graph(Invalid)

    def test_llvm_cache_keeps_original_deferred_diagnostic(self):
        class Packet(Struct):
            fields = ['n' / UInt8 << (this.tail + 1), 'tail' / UInt8 * OPTIONAL]

        with TemporaryDirectory() as tmp:
            for warm in (False, True):
                layout = Layout(Packet, True)
                module = NativeModule(layout, API | ENCODE_API, Path(tmp), Compiler)
                self.assertEqual(module.hit, warm)
                self.check_error(
                    TypeError, 'Packet.n', 'fields[0] assign (this.tail + 1)',
                    module.function('encode'), Packet(),
                )
