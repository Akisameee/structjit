import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import structjit
from structjit import DecodeError, Int8, Struct, UInt8, UInt16
from structjit.llvm import CompiledDecoder, CompiledEncoder


class DecoratorTests(TestCase):
    def setUp(self):
        cache = TemporaryDirectory()
        self.addCleanup(cache.cleanup)
        self.directory = Path(cache.name)

    def test_native_methods_reuse_class_codecs(self):
        with patch.dict(os.environ, STRUCTJIT_CACHE_DIR=str(self.directory)):
            @structjit.complie_struct
            class Frame(Struct):
                fields = ['n' / UInt8 | UInt16]

        encoder, decoder = Frame._encoder, Frame._decoder
        self.assertIsInstance(encoder, CompiledEncoder)
        self.assertIsInstance(decoder, CompiledDecoder)
        self.assertEqual(encoder.native.path, decoder.native.path)
        self.assertEqual(list(self.directory.iterdir()), [encoder.native.path])
        with (
            patch('structjit.fields.encode_struct', side_effect=AssertionError),
            patch('structjit.fields.decode_struct', side_effect=AssertionError),
        ):
            for n, raw in [(1, b'\x01'), (258, b'\x01\x02')]:
                obj = Frame(n=n)
                self.assertEqual(obj.encode(), raw)
                self.assertEqual(bytes(obj), raw)
                self.assertEqual(Frame.decode(data=raw).n, n)
                self.assertIs(Frame._encoder, encoder)
                self.assertIs(Frame._decoder, decoder)

    def test_nested_calls_and_decode_into(self):
        class Item(Struct):
            fields = ['n' / UInt8 | UInt16]

        @structjit.complie_struct(directory=self.directory)
        class Packet(Struct):
            fields = ['items' / Item * 2, 'end' / UInt8 == 255]

        raw = bytes.fromhex('01 02 03 ff')
        obj = Packet.decode(memoryview(raw))
        self.assertEqual([x.n for x in obj.items], [1, 515])
        self.assertEqual(bytes(obj), raw)
        with self.assertRaises(DecodeError):
            obj.decode_into(b'\x01')
        self.assertEqual(bytes(obj), raw)
        obj.decode_into(bytearray.fromhex('03 04 ff'))
        self.assertEqual(obj.encode(), b'\x03\x04\xff')
        self.assertIs(Item.encode, Struct.encode)

    def test_undecorated_subclass_does_not_use_parent_layout(self):
        @structjit.complie_struct(directory=self.directory)
        class Header(Struct):
            fields = ['n' / UInt8]

        class Extended(Header):
            fields = [*Header.fields, 'delta' / Int8]

        @structjit.complie_struct(directory=self.directory)
        class Wide(Header):
            fields = ['n' / UInt16]

        obj = Extended.decode(b'\x02\xff')
        self.assertIs(type(obj), Extended)
        self.assertEqual(obj.delta, -1)
        self.assertEqual(obj.encode(), b'\x02\xff')
        self.assertEqual(bytes(obj), b'\x02\xff')
        self.assertIs(type(Wide.decode(b'\x00\x02')), Wide)
        self.assertEqual(bytes(Wide(n=2)), b'\x00\x02')
        self.assertEqual(bytes(Header(n=2)), b'\x02')

    def test_failed_compilation_keeps_python_methods(self):
        class Signed(Struct):
            fields = ['x' / Int8]

        with self.assertRaises(NotImplementedError):
            structjit.complie_struct(Signed, directory=self.directory)
        self.assertIs(Signed.encode, Struct.encode)
        self.assertIs(Signed.decode.__func__, Struct.decode.__func__)
        self.assertEqual(bytes(Signed.decode(b'\x80')), b'\x80')

    def test_decorating_an_existing_base_does_not_change_child_layout(self):
        class Header(Struct):
            fields = ['n' / UInt8]

        class Packet(Header):
            fields = [*Header.fields, 'tail' / UInt8]

        self.assertIs(structjit.complie_struct(Header, directory=self.directory), Header)
        obj = Packet(n=1, tail=2)
        self.assertEqual(bytes(obj), b'\x01\x02')
        self.assertIs(type(Packet.decode(bytes(obj))), Packet)

    def test_disk_hit_rebinds_classes_and_defaults(self):
        def make(default):
            @structjit.complie_struct(directory=self.directory)
            class Marker(Struct):
                fields = ['kind' / UInt8(default=default)]

            return Marker

        first, second = make(7), make(8)
        self.assertTrue(second._encoder.native.hit)
        self.assertTrue(second._decoder.native.hit)
        self.assertEqual(bytes(first()), b'\x07')
        self.assertEqual(bytes(second()), b'\x08')
        self.assertIs(type(second.decode(b'\x07')), second)

    def test_child_layout_changes_both_native_modules(self):
        def make(width):
            class Child(Struct):
                fields = ['n' / width]

            @structjit.complie_struct(directory=self.directory)
            class Packet(Struct):
                fields = ['item' / Child]

            return Packet

        short, wide = make(UInt8), make(UInt16)
        for previous, current in (
            (short._encoder, wide._encoder),
            (short._decoder, wide._decoder),
        ):
            self.assertEqual(previous.native.path, current.native.path)
            self.assertNotEqual(previous.native.fingerprint, current.native.fingerprint)
            self.assertFalse(current.native.hit)
        self.assertEqual(list(self.directory.iterdir()), [wide._encoder.native.path])
        self.assertEqual(bytes(short(item={'n': 1})), b'\x01')
        self.assertEqual(bytes(wide(item={'n': 1})), b'\x00\x01')
