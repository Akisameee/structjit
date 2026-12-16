from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from structjit import MANY, Assert, Struct, UInt8, UInt16, countof, sizeof, sjit, this
from structjit.llvm import compile_encoder


class Defaults(TestCase):
    def setUp(self):
        cache = TemporaryDirectory()
        self.addCleanup(cache.cleanup)
        self.path = Path(cache.name)

    def test_names_reserve_class_api_and_inherited_members(self):
        class Base(Struct):
            def custom(self):
                pass

        for name in ('encode', 'decode', 'fields', '__dict__', '_encoder', 'custom'):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, name):
                type('Bad', (Base,), {'fields': [name / UInt8]})

        class Good(Base):
            fields = ['name' / UInt8, 'value' / UInt8, 'items' / UInt8]

        with self.assertRaisesRegex(TypeError, 'encode'):
            Good(encode=1)
        self.assertEqual(bytes(Good(name=1, value=2, items=3)), b'\x01\x02\x03')

    def test_direct_factory_is_per_instance_and_decode_skips_it(self):
        calls = []

        def make():
            calls.append(None)
            return []

        @sjit(directory=self.path)
        class Packet(Struct):
            fields = ['items' / (UInt8 * MANY)(default_factory=make)]

        a, b = Packet(), Packet()
        a.items.append(7)
        self.assertEqual(b.items, [])
        self.assertEqual(bytes(a), b'\x07')
        self.assertEqual(Packet.decode(bytes(a)).items, [7])
        self.assertEqual(bytes(Packet(items=[1])), b'\x01')
        self.assertIsNone(Packet(items=None).items)
        self.assertEqual(len(calls), 2)
        self.assertIn('default_factory', Packet.tree())

    def test_branch_factory_only_when_selected_and_reused_on_retry(self):
        calls = []

        def make():
            calls.append(None)
            return 9

        class Packet(Struct):
            fields = [
                'flags' / UInt8,
                'n' / (UInt8 | UInt16),
                'opt' / UInt8(default_factory=make, when=this.flags),
                'tail' / UInt8 == this.n,
                Assert(sizeof(this.n) == 2),
            ]

        for encode in (bytes, compile_encoder(Packet, directory=self.path).encode):
            self.assertEqual(encode(Packet(flags=0, n=2, tail=2)), b'\x00\x00\x02\x02')
            self.assertEqual(encode(Packet(flags=1, n=2, tail=2, opt=3)), b'\x01\x00\x02\x03\x02')
            self.assertFalse(calls)
            self.assertEqual(encode(Packet(flags=1, n=2, tail=2)), b'\x01\x00\x02\x09\x02')
            self.assertEqual(len(calls), 1)
            calls.clear()

    def test_mapping_forward_reference_and_nested_scopes(self):
        calls = []

        def make():
            calls.append(None)
            return iter([len(calls)])

        class Child(Struct):
            fields = [
                'n' / UInt8 << countof(this.data),
                'data' / (UInt8 * this.n)(default_factory=make),
            ]

        class Packet(Struct):
            fields = ['items' / (Child * 2)]

        for encode in (bytes, compile_encoder(Packet, directory=self.path).encode):
            calls.clear()
            shared = {}
            self.assertEqual(encode(Packet(items=[shared, shared])), b'\x01\x01\x01\x02')
            self.assertEqual(shared, {})
            self.assertEqual(len(calls), 2)

    def test_cache_binds_current_factory_and_propagates_errors(self):
        def compile_with(factory):
            class Record(Struct):
                fields = ['v' / UInt8(default_factory=factory)]

            return compile_encoder(Record, directory=self.path)

        def fail():
            raise RuntimeError('factory failed')

        self.assertEqual(compile_with(lambda: 5).encode({}), b'\x05')
        second = compile_with(lambda: 6)
        self.assertTrue(second.native.hit)
        self.assertEqual(second.encode({}), b'\x06')
        with self.assertRaisesRegex(RuntimeError, 'factory failed'):
            compile_with(fail).encode({})

    def test_invalid_factory(self):
        with self.assertRaisesRegex(TypeError, 'callable'):
            UInt8(default_factory=1)
        for kwargs in ({'default': 0}, {'assign': 1}):
            with self.assertRaisesRegex(ValueError, 'default'):
                UInt8(default_factory=int, **kwargs)
