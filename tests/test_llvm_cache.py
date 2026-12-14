import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from structjit import Struct, UInt, UInt8, UInt16, this
from structjit.llvm import compile_decoder, compile_encoder


class CacheTests(TestCase):
    def setUp(self):
        cache = TemporaryDirectory()
        self.addCleanup(cache.cleanup)
        self.directory = Path(cache.name)

    def test_hit_skips_compiler_and_rebinds_in_another_process(self):
        script = """
import sys
from structjit import DecodeError, Struct, UInt8, UInt16, sjit, this
from structjit.llvm import compiler
from llvmlite import binding as llvm

warm = bool(int(sys.argv[1]))
if warm:
    def forbidden(*args, **kwargs):
        raise AssertionError('cache hit entered LLVM compilation')
    compiler.Compiler = forbidden
    llvm.parse_assembly = forbidden
    llvm.TargetMachine.emit_object = forbidden


def make():
    class Child(Struct):
        fields = [
            'a' / UInt8(default=7),
            'b' / UInt8(default=8 if warm else 7),
            'n' / UInt8 | UInt16,
        ]

    @sjit
    class Frame(Struct):
        fields = [
            'count' / UInt8,
            'items' / Child * this.count,
            'end' / UInt8 == 255,
        ]

    return Child, Frame


Child, Frame = make()
for codec in (Frame._encoder, Frame._decoder):
    assert codec.native.hit == warm
    assert 'switch i64' in codec.native.ir
    print(codec.native.path.name)
raw = bytes([1, 7, 8 if warm else 7, 1, 2, 255])
assert bytes(Frame(count=1, items=[{'n': 258}])) == raw
obj = Frame.decode(raw)
assert type(obj) is Frame and type(obj.items[0]) is Child
assert obj.items[0].n == 258 and bytes(obj) == raw
try:
    Frame.decode(raw[:-1])
except DecodeError as exc:
    assert 'Frame' in str(exc)
else:
    raise AssertionError('bad input was accepted')
"""
        paths = []
        for warm in ('0', '1'):
            env = dict(
                os.environ, STRUCTJIT_CACHE_DIR=str(self.directory),
                PYTHONHASHSEED=str(123 + int(warm)),
            )
            result = subprocess.run(
                [sys.executable, '-X', 'dev', '-c', script, warm],
                env=env, capture_output=True, text=True, timeout=45,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            paths.append(result.stdout)
        self.assertEqual(paths[0], paths[1])

    def test_damaged_or_misplaced_cache_is_recompiled(self):
        class Header(Struct):
            fields = ['n' / UInt8]

        first = compile_decoder(Header, directory=self.directory)
        path = first.native.path
        other = compile_encoder(Header, directory=self.directory).native.path.read_bytes()
        for invalid in (b'', path.read_bytes()[:-1], other):
            path.write_bytes(invalid)
            rebuilt = compile_decoder(Header, directory=self.directory)
            self.assertFalse(rebuilt.native.hit)
            self.assertEqual(rebuilt.decode(b'a').n, 97)
            self.assertTrue(compile_decoder(Header, directory=self.directory).native.hit)

    def test_fingerprint_includes_order_encoding_and_expression(self):
        def make(node):
            class Data(Struct):
                fields = ['flag' / UInt8, 'n' / node]

            return Data

        layouts = [
            UInt8 | UInt16,
            UInt16 | UInt8,
            UInt16,
            UInt(16, endian='little'),
            UInt16 @ (this.flag & 1) | UInt8,
            UInt16 @ (this.flag & 2) | UInt8,
            UInt16[2],
            UInt16[:2],
        ]
        for compile_fn in (compile_encoder, compile_decoder):
            paths = {
                compile_fn(make(node), directory=self.directory).native.path
                for node in layouts
            }
            self.assertEqual(len(paths), len(layouts))

    def test_same_named_children_are_bound_by_position_and_shape(self):
        def child(node):
            class Child(Struct):
                fields = ['n' / node]

            return Child

        def make(left, right):
            class Frame(Struct):
                fields = ['a' / left, 'b' / right]

            return Frame

        for warm in (False, True):
            left, right = child(UInt8), child(UInt16)
            frame = make(left, right)
            codec = compile_decoder(frame, directory=self.directory)
            self.assertEqual(codec.native.hit, warm)
            obj = codec.decode(bytes([1, 2, 3]))
            self.assertIs(type(obj.a), left)
            self.assertIs(type(obj.b), right)
            self.assertEqual((obj.a.n, obj.b.n), (1, 515))

        changed = compile_decoder(make(right, left), directory=self.directory)
        self.assertFalse(changed.native.hit)
        obj = changed.decode(bytes([1, 2, 3]))
        self.assertEqual((obj.a.n, obj.b.n), (258, 3))

    def test_site_defaults_do_not_share_slots_by_identity(self):
        def make(a, b):
            class Frame(Struct):
                fields = [
                    'flag' / UInt8,
                    'x' / UInt8(default=a) @ this.flag | UInt8(default=b),
                ]

            return Frame

        compile_encoder(make(1, 1), directory=self.directory)
        current = make(2, 3)
        with patch('structjit.llvm.compiler.Compiler', side_effect=AssertionError):
            codec = compile_encoder(current, directory=self.directory)
        self.assertTrue(codec.native.hit)
        self.assertEqual(codec.encode(current(flag=1)), b'\x01\x02')
        self.assertEqual(codec.encode(current(flag=0)), b'\x00\x03')
