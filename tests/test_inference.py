from tempfile import TemporaryDirectory
from unittest import TestCase

from structjit import (
    OPTIONAL,
    Align,
    Assert,
    Bytes,
    Padding,
    Struct,
    UInt8,
    UInt16,
    bitsizeof,
    branchof,
    countof,
    i,
    pos,
    sizeof,
    this,
    value,
)
from structjit.ir import graph
from structjit.llvm import compile_decoder, compile_encoder


class InferenceTests(TestCase):
    def test_shared_expression_is_bound_once_but_checked_at_each_use(self):
        length = this.n + 1

        class Packet(Struct):
            fields = ['n' / UInt8, 'a' / Bytes(length), 'b' / Bytes(length)]

        self.assertEqual(bytes(Packet(n=1, a=b'ab', b=b'cd')), b'\x01abcd')
        self.assertEqual(len(Packet._analysis.expressions), 1)

        class Other(Struct):
            fields = ['k' / UInt8]

        check = value.n > 0

        class Invalid(Struct):
            fields = ['first' / (Packet & check), 'second' / (Other & check)]

        with self.assertRaisesRegex(NameError, 'value.n'):
            graph(Invalid)

    def test_non_integer_sizes_rejected_in_both_directions(self):
        predicate = this.n == 1
        for bad in [
            'data' / Bytes(predicate),
            'xs' / UInt8 * predicate,
            Padding(predicate),
            Align(predicate),
            'v' / UInt8[:predicate],
            'v' / UInt8[(predicate & (this.n < 3)):],
            'data' / Bytes(this.n / 2),
            'data' / Bytes(this.payload),
        ]:
            class Packet(Struct):
                fields = ['n' / UInt8, 'payload' / Bytes(1), bad]

            for encoding in (False, True):
                with self.subTest(bad=bad), self.assertRaisesRegex(TypeError, 'integer'):
                    graph(Packet, encoding=encoding)

    def test_boolean_length_error_is_shared_by_python_and_llvm(self):
        class Packet(Struct):
            fields = ['flag' / UInt8, 'data' / Bytes(this.flag == 1)]

        with TemporaryDirectory() as tmp:
            for invoke in [
                lambda: Packet.decode(b'\x01a'),
                lambda: bytes(Packet(flag=1, data=b'a')),
                lambda: compile_decoder(Packet, directory=tmp),
                lambda: compile_encoder(Packet, directory=tmp),
            ]:
                with self.assertRaisesRegex(TypeError, 'integer.*bool'):
                    invoke()

    def test_contextual_expression_types(self):
        from structjit.analysis.expressions import ExprType as T, ExprScope

        class Child(Struct):
            fields = ['size' / UInt8]

        class Packet(Struct):
            fields = [
                'flag' / UInt8,
                'width' / UInt8 * OPTIONAL,
                'child' / Child,
                'data' / Bytes(2),
                'rows' / Child * 2,
                'mixed' / (UInt16 | Bytes(2)),
            ]

        types = ExprScope(Packet)
        for expr in [
            this.flag & 8, this.child.size, this.data[0], this.rows[0].size,
            pos, i, sizeof(this.data), bitsizeof(this.flag), branchof(this.width),
            countof(this.rows), this.flag // 2,
        ]:
            self.assertEqual(types.infer(expr), T.INT, repr(expr))
        self.assertEqual(types.infer(this.flag / 2), T.FLOAT)
        self.assertEqual(types.infer(this.rows), T.LIST)
        self.assertEqual(types.infer(this.child), T.STRUCT)
        self.assertEqual(types.infer(this.width), T.INT | T.NONE)
        self.assertEqual(types.infer(this.mixed), T.INT | T.BYTES)
        self.assertEqual(types.infer((this.flag == 1) & (this.flag < 3)), T.BOOL)
        self.assertEqual(types.infer(value, UInt8), T.INT)
        self.assertEqual(types.infer(value, Bytes(1)), T.BYTES)
        self.assertEqual(types.infer(value[0], UInt8 * 3), T.INT)

    def test_valid_optional_length_and_bitmask_guard(self):
        class Packet(Struct):
            fields = [
                'flag' / UInt8,
                'n' / UInt8 @ (this.flag & 1),
                'data' / Bytes(this.n) @ (this.flag & 1),
                Assert(pos > 0),
            ]

        with TemporaryDirectory() as tmp:
            decode = compile_decoder(Packet, directory=tmp).decode
            for raw in (b'\x00', b'\x01\x02ab'):
                self.assertEqual(bytes(Packet.decode(raw)), raw)
                self.assertEqual(bytes(decode(raw)), raw)
