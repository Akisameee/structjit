"""Compare native bit spans with the independent Python codec."""

from random import Random

from structjit import Align, Bytes, DecodeError, EncodeError, Padding, Struct, UInt, UInt8, this
from structjit.llvm import compile_decoder, compile_encoder
from tests.support import CodecTestCase


class BitIOTests(CodecTestCase):
    def test_every_width_and_bit_offset(self):
        rng = Random(3181)
        # Varying the initial padding moves every integer through all 8 offsets.
        for first in range(1, 64, 7):
            widths = range(first, first + 7)

            class Packet(Struct):
                fields = [
                    'shift' / UInt8,
                    Padding(this.shift),
                    *(f'x{w}' / UInt(w) for w in widths),
                    'tail' / UInt(7),
                    Align(1),
                ]

            encode, decode = self.compiled(Packet)
            zeros = {f'x{w}': 0 for w in widths}
            for shift in range(8):
                cases = [
                    zeros,
                    {f'x{w}': (1 << w) - 1 for w in widths},
                    {f'x{w}': rng.getrandbits(w) for w in widths},
                ]
                for values in cases:
                    obj = Packet(shift=shift, tail=0x55, **values)
                    raw = bytes(obj)
                    with self.subTest(first=first, shift=shift, values=values):
                        self.assertEqual(encode(obj), raw)
                        self.assertEqual(vars(decode(raw)), vars(Packet.decode(raw)))
                with self.assertRaises(DecodeError):
                    decode(raw[:-1])
            for w in widths:
                for bad in (-1, 1 << w):
                    with self.assertRaises(EncodeError):
                        encode(Packet(shift=0, tail=0, **(zeros | {f'x{w}': bad})))

    def test_unaligned_little_endian_and_nine_byte_span(self):
        class Packet(Struct):
            fields = [
                'start' / UInt(7),
                'wide' / UInt(63),
                *(f'x{w}' / UInt(w, endian='little') for w in range(8, 64, 8)),
                'tail' / UInt(2),
            ]

        encode, decode = self.compiled(Packet)
        rng = Random(712)
        for _ in range(100):
            raw = rng.randbytes(37)
            expected = Packet.decode(raw)
            self.assertEqual(vars(decode(raw)), vars(expected))
            self.assertEqual(encode(expected), raw)

    def test_shared_child_and_relative_alignment(self):
        class Child(Struct):
            fields = ['x' / UInt(5), Align(1) == 0, 'y' / UInt(3)]

        class Packet(Struct):
            fields = ['a' / Child, 'b' / Child, 'tail' / UInt(2)]

        encode, decode = self.compiled(Packet)
        obj = Packet(a=Child(x=31, y=1), b=Child(x=13, y=7), tail=3)
        raw = bytes(obj)
        self.assertEqual(encode(obj), raw)
        self.assertEqual(repr(decode(raw)), repr(Packet.decode(raw)))

    def test_resume_child_and_rewrite_partial_byte(self):
        class Child(Struct):
            fields = ['x' / (UInt(3) | UInt(11))]

        class Packet(Struct):
            fields = ['head' / UInt(2), 'child' / Child, 'tail' / UInt(3)]

        encode, decode = self.compiled(Packet)
        for raw in (b'\xff', b'\xe1\x07', b'\xff\xff'):
            expected = Packet.decode(raw)
            self.assertEqual(repr(decode(raw)), repr(expected))
            self.assertEqual(encode(expected), raw)

    def test_repeated_choice_moves_between_byte_and_bit_boundaries(self):
        class Packet(Struct):
            fields = ['values' / (UInt(3) | UInt(13)) * 4, 'tail' / UInt8 << 255]

        encode, decode = self.compiled(Packet)
        for raw in (bytes.fromhex('ff ff ff ff ff'), bytes.fromhex('a3 58 7c d2 ff')):
            expected = Packet.decode(raw)
            self.assertEqual(vars(decode(raw)), vars(expected))
            self.assertEqual(encode(expected), bytes(expected))
        with self.assertRaises(DecodeError):
            decode(raw[:-1])

    def test_deferred_write_after_growth_preserves_both_neighbors(self):
        class Packet(Struct):
            fields = [
                'prefix' / UInt(7),
                'copy' / UInt(63) << this.tail,
                'suffix' / UInt(2),
                'payload' / Bytes(2048),
                'tail' / UInt8,
            ]

        encode, decode = self.compiled(Packet)
        obj = Packet(prefix=101, suffix=3, payload=b'a' * 2048, tail=195)
        raw = bytes(obj)
        self.assertEqual(encode(obj), raw)
        self.assertEqual(vars(decode(raw)), vars(Packet.decode(raw)))
        with self.assertRaises(EncodeError):
            encode(Packet(**vars(obj), copy=0))

    def test_aligned_word_at_odd_address(self):
        class Packet(Struct):
            fields = [
                'prefix' / UInt8,
                'x' / UInt(16),
                'y' / UInt(24, endian='little'),
                'z' / UInt(56),
            ]

        encoder = compile_encoder(Packet, directory=self.directory)
        decoder = compile_decoder(Packet, directory=self.directory)
        raw = bytes(range(13))
        expected = Packet.decode(raw)
        self.assertEqual(encoder.encode(expected), raw)
        self.assertEqual(vars(decoder.decode(raw)), vars(expected))
        # The address is byte-aligned, but is not necessarily a multiple of two.
        self.assertRegex(decoder.native.ir, r'load i16, .*align 1\b')
        self.assertRegex(encoder.native.ir, r'store i16 .*align 1\b')

    def test_zero_and_wide_padding_with_nonzero_default(self):
        class Packet(Struct):
            fields = [
                'n' / UInt8,
                'x' / UInt(5),
                Padding(0) == 0,
                Padding(this.n, default=(1 << 64) - 1),
                'tail' / UInt(3),
                Align(1),
            ]

        encode, decode = self.compiled(Packet)
        for width in (64, 65, 72, 73, 255):
            obj = Packet(n=width, x=29, tail=7)
            raw = bytes(obj)
            self.assertEqual(encode(obj), raw)
            self.assertEqual(vars(decode(raw)), vars(obj))
