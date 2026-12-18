from structjit import (
    Assert, Bytes, DecodeError, EncodeError, Struct, UInt, UInt8, UInt16, parent, sizeof, this,
)
from structjit.ir import graph
from structjit.llvm import compile_decoder, compile_encoder
from tests.support import CodecTestCase


class ParentTests(CodecTestCase):
    def test_conditional_tlv_length(self) -> None:
        class Content(Struct):
            fields = [
                'length' / (
                    (UInt16 << sizeof(this.data)) @ (parent.flags & 8)
                    | (UInt8 << sizeof(this.data))
                ),
                'data' / Bytes(this.length),
            ]

        class TLV(Struct):
            fields = ['kind' / UInt8, 'flags' / UInt8, 'content' / Content @ (this.flags & 16)]

        for encode, decode in self.codecs(TLV):
            self.assertEqual(encode(TLV(kind=1, flags=0)), b'\x01\x00')
            for length in (0, 1, 255, 256, 500):
                width = 1 if length < 256 else 2
                flags = 16 if width == 1 else 24
                data = b'X' * length
                raw = bytes([1, flags]) + length.to_bytes(width) + data
                self.assertEqual(encode(TLV(kind=1, flags=flags, content=Content(data=data))), raw)
                self.assertEqual(decode(raw).content.length, length)

    def test_compressed_addresses(self) -> None:
        class Block(Struct):
            fields = [
                'count' / UInt8,
                'flags' / UInt8 << 0x80,
                'head_length' / UInt8,
                Assert(this.head_length <= parent.address_length + 1),
                'head' / Bytes(this.head_length),
                'mids' / Bytes(parent.address_length + 1 - this.head_length) * this.count,
            ]

        class Message(Struct):
            fields = ['flags' / UInt(4), 'address_length' / UInt(4), 'block' / Block]

        raw = bytes.fromhex('83 02 80 03 0a0000 01 02')
        for encode, decode in self.codecs(Message):
            msg = decode(raw)
            self.assertEqual(msg.block.mids, [b'\x01', b'\x02'])
            self.assertEqual(encode(msg), raw)
            with self.assertRaises(DecodeError):
                decode(b'\x81' + raw[1:])
            msg.address_length = 1
            with self.assertRaises(EncodeError):
                encode(msg)

    def test_native_subtraction_does_not_wrap(self) -> None:
        class Size(Struct):
            fields = ['n' / UInt8, 'x' / UInt8 @ (this.n - 1)]

        encode, decode = self.compiled(Size)
        for func, arg in ((encode, Size(n=0)), (decode, b'\x00')):
            with self.assertRaisesRegex(OverflowError, 'Size.x'):
                func(arg)
        self.assertEqual(encode(Size(n=1)), b'\x01')
        self.assertEqual(decode(b'\x02a').x, 97)

    def test_address_width_and_flags_inside_repeat(self) -> None:
        class Block(Struct):
            fields = [
                'n' / UInt8,
                'addresses' / Bytes(parent.address_length + 1) * this.n,
                'tag' / UInt8 @ (parent.flags & 1),
            ]

        class Message(Struct):
            fields = ['flags' / UInt8, 'address_length' / UInt8, 'blocks' / Block * 2]

        for encode, decode in self.codecs(Message):
            for raw in (b'\x01\x01\x02abcd!\x01ef?', b'\x00\x03\x01abcd\x01efgh'):
                obj = decode(raw)
                self.assertEqual(obj.blocks[0].addresses[0], raw[3:4 + obj.address_length])
                self.assertEqual(encode(obj), raw)

    def test_resume_inside_choice_and_reuse_with_different_parent_slots(self) -> None:
        class Payload(Struct):
            fields = ['data' / (Bytes(parent.n) | Bytes(parent.n + 1))]

        class First(Struct):
            fields = ['n' / UInt8, 'v' / (Payload | UInt8), 'end' / UInt8 << 255]

        class Second(Struct):
            fields = ['padding' / UInt8, 'n' / UInt16, 'v' / Payload]

        class Both(Struct):
            fields = ['n' / UInt8, 'first' / First, 'second' / Second]

        raw = b'\x07\x01ab\xff\x06\0\x03xyz'
        for encode, decode in self.codecs(Both):
            obj = decode(raw)
            self.assertEqual(obj.first.v.data, b'ab')
            self.assertEqual(obj.second.v.data, b'xyz')
            self.assertEqual(encode(obj), raw)

    def test_parent_uses_resolved_values_in_assignments_and_checks(self) -> None:
        class Child(Struct):
            fields = [
                'copy' / UInt8 << parent.n,
                Assert(parent.n == this.copy),
            ]

        class Wrapper(Struct):
            fields = ['n' / UInt8 << (this.x + 1), 'x' / UInt8, 'child' / Child]

        for encode, decode in self.codecs(Wrapper):
            self.assertEqual(encode(Wrapper(x=6, child={})), b'\x07\x06\x07')
            self.assertEqual(decode(b'\x07\x06\x07').child.copy, 7)

    def test_missing_unavailable_and_noninteger_parents(self) -> None:
        class Child(Struct):
            fields = ['data' / Bytes(parent.n)]

        class Missing(Struct):
            fields = ['child' / Child]

        class Late(Struct):
            fields = ['child' / Child, 'n' / UInt8]

        class Pending(Struct):
            fields = ['n' / UInt8 << this.last, 'child' / Child, 'last' / UInt8]

        class Incompatible(Struct):
            fields = ['n' / Bytes(1), 'child' / Child]

        for compile_fn in (compile_encoder, compile_decoder):
            with self.assertRaisesRegex(NameError, 'parent.n'):
                compile_fn(Child, directory=self.directory)
        with self.assertRaisesRegex(NameError, 'parent.n'):
            Child.decode(b'')
        for encoding in (True, False):
            for cls in (Missing, Late):
                with self.assertRaisesRegex(NameError, 'parent.n'):
                    graph(cls, encoding=encoding)
            with self.assertRaisesRegex(TypeError, 'parent.n'):
                graph(Incompatible, encoding=encoding)
        with self.assertRaisesRegex(ValueError, 'n.value'):
            graph(Pending, encoding=True)
