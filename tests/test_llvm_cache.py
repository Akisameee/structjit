import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from structjit import Struct, UInt, UInt8, UInt16, this
from structjit.llvm import compile_decoder, compile_encoder
from structjit.llvm.cache import Layout
from structjit.llvm.compiler import Compiler
from structjit.llvm.emitter import API, ENCODE_API
from structjit.llvm.jit import NativeModule


class CacheTests(TestCase):
    def setUp(self):
        cache = TemporaryDirectory()
        self.addCleanup(cache.cleanup)
        self.directory = Path(cache.name)

    def test_named_file_preserves_both_directions_and_full_fingerprints(self):
        class Header(Struct):
            fields = ['n' / UInt8]

        Header.__module__ = 'olsrv2.message'
        Header.__qualname__ = 'Outer.Header'
        path = self.directory / 'olsrv2.message.Outer.Header.sjc'
        decoder = compile_decoder(Header, directory=self.directory)
        self.assertEqual(decoder.native.path, path)
        encoder = compile_encoder(Header, directory=self.directory)
        self.assertEqual(encoder.native.path, path)
        self.assertEqual(list(self.directory.iterdir()), [path])
        for codec in (encoder, decoder):
            self.assertIn(bytes.fromhex(codec.native.fingerprint), path.read_bytes())
        self.assertTrue(compile_decoder(Header, directory=self.directory).native.hit)
        self.assertTrue(compile_encoder(Header, directory=self.directory).native.hit)

        Header.__module__ = 'other.message'
        other = compile_encoder(Header, directory=self.directory)
        self.assertNotEqual(other.native.path, path)
        self.assertFalse(other.native.hit)

    def test_changed_search_abi_replaces_both_directions(self) -> None:
        from structjit.llvm import cache

        class Rows(Struct):
            fields = ['rows' / ((UInt8 | UInt16) * 2)]

        for build in (compile_encoder, compile_decoder):
            with patch.object(cache, 'ABI', cache.ABI - 1):
                old = build(Rows, directory=self.directory).native
            new = build(Rows, directory=self.directory).native
            self.assertFalse(new.hit)
            self.assertEqual(old.path, new.path)
            self.assertNotEqual(old.fingerprint, new.fingerprint)
        for build in (compile_encoder, compile_decoder):
            self.assertTrue(build(Rows, directory=self.directory).native.hit)

    def test_default_cache_uses_source_name_for_main(self):
        script = self.directory / 'message.py'
        script.write_text("""
from structjit import Struct, UInt8, complie_struct

@complie_struct
class TLV(Struct):
    fields = ['kind' / UInt8]

print(TLV._encoder.native.hit, TLV._decoder.native.hit)
""")
        env = os.environ.copy()
        env.pop('STRUCTJIT_CACHE_DIR', None)
        for expected in ('False False', 'True True'):
            output = subprocess.check_output([sys.executable, str(script)], env=env, text=True)
            self.assertEqual(output.strip(), expected)
        folder = self.directory / '__pycache__' / 'structjit'
        self.assertEqual(list(folder.iterdir()), [folder / 'message.TLV.sjc'])

    def test_llvm_pipelines_replace_only_their_direction(self):
        class Packet(Struct):
            fields = ['n' / UInt8, 'items' / ((UInt8 | UInt16) * 2)[this.n]]

        obj = Packet(n=3, items=[1, 2])
        raw = b'\x03\x01\x00\x02'
        for encoding in (False, True):
            layout = Layout(Packet, encoding)
            symbols = API | ENCODE_API if encoding else API
            fingerprints = set()
            for level in (None, 1, 2, 3):
                for warm in (False, True):
                    module = NativeModule(
                        layout, symbols, self.directory, Compiler, speed_level=level,
                    )
                    self.assertEqual(module.hit, warm)
                    fingerprints.add(module.fingerprint)
                    if encoding:
                        self.assertEqual(module.function('encode')(obj), raw)
                    else:
                        self.assertEqual(vars(module.function('decode')(raw)), vars(obj))

            compile_fn = compile_encoder if encoding else compile_decoder
            default = compile_fn(Packet, directory=self.directory).native
            self.assertTrue(default.hit)
            self.assertEqual(default.path, module.path)
            self.assertEqual(len(fingerprints), 4)
            self.assertEqual(list(self.directory.iterdir()), [default.path])

    def test_hit_skips_compiler_and_rebinds_in_another_process(self):
        script = """
import sys
from structjit import (
    DecodeError, EncodeError, Struct, UInt8, UInt16, complie_struct, countof, sizeof, this, value,
)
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
            'c' / UInt8(default_factory=lambda: 44 if warm else 33),
            'n' / UInt8 | UInt16,
        ]

    @complie_struct
    class Frame(Struct):
        fields = [
            'count' / UInt8 << countof(this.items),
            'size' / UInt8 << sizeof(this.items),
            'items' / Child * this.count,
            'end' / UInt8 << 255,
        ]

    return Child, Frame


Child, Frame = make()

@complie_struct
class Measured(Struct):
    fields = [
        'n' / UInt8 << sizeof(this.items),
        'items' / (UInt8 | UInt16) * 3,
        'a' / UInt8 << (this.b + 1),
        'b' / UInt8 << (this.c + 1),
        'c' / UInt8,
        'k' / UInt8 << sizeof(this.last),
        'mark' / UInt8(match=value == this.last),
        'last' / UInt8,
    ]

for codec in (Frame._encoder, Frame._decoder, Measured._encoder, Measured._decoder):
    assert codec.native.hit == warm
    assert 'switch i64' in codec.native.ir
    print(codec.native.path.name)
record = Measured(n=6, items=[1, 2, 3], c=7, k=1, mark=5, last=5)
wire = bytes([6, 0, 1, 0, 2, 0, 3, 9, 8, 7, 1, 5, 5])
assert bytes(record) == wire and Measured.decode(wire).a == 9
assert bytes(Measured(items=[1, 2, 3], c=7, mark=5, last=5)) == bytes([3, 1, 2, 3, 9, 8, 7, 1, 5, 5])
record.k = 2
try:
    bytes(record)
except EncodeError:
    pass
else:
    raise AssertionError('conflicting header was accepted')
try:
    Measured.decode(wire[:-1] + bytes([4]))
except DecodeError:
    pass
else:
    raise AssertionError('forward match was skipped')
raw = bytes([1, 5, 7, 8 if warm else 7, 44 if warm else 33, 1, 2, 255])
assert bytes(Frame(items=[{'n': 258}])) == raw
assert bytes(Frame(items=({'n': 258},))) == raw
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

        class Other(Struct):
            fields = ['n' / UInt16]

        path = compile_decoder(Header, directory=self.directory).native.path
        other = compile_decoder(Other, directory=self.directory).native.path.read_bytes()
        for invalid in (b'', path.read_bytes()[:-1], other, b'SJC\x01\xff\xff\xff\xff'):
            path.write_bytes(invalid)
            rebuilt = compile_decoder(Header, directory=self.directory)
            self.assertFalse(rebuilt.native.hit)
            self.assertEqual(rebuilt.decode(b'a').n, 97)
            self.assertTrue(compile_decoder(Header, directory=self.directory).native.hit)

    def test_repair_preserves_the_other_direction(self):
        class Header(Struct):
            fields = ['n' / UInt8]

        encoder = compile_encoder(Header, directory=self.directory)
        decoder = compile_decoder(Header, directory=self.directory)
        path = encoder.native.path
        for codec, rebuild, untouched in (
            (encoder, compile_encoder, compile_decoder),
            (decoder, compile_decoder, compile_encoder),
        ):
            data = bytearray(path.read_bytes())
            offset = data.index(bytes.fromhex(codec.native.fingerprint))
            data[offset + 32] ^= 1
            path.write_bytes(data)
            self.assertFalse(rebuild(Header, directory=self.directory).native.hit)
            self.assertTrue(untouched(Header, directory=self.directory).native.hit)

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
            modules = [
                compile_fn(make(node), directory=self.directory).native
                for node in layouts
            ]
            self.assertEqual(len({m.path for m in modules}), 1)
            self.assertEqual(len({m.fingerprint for m in modules}), len(layouts))
            self.assertFalse(any(m.hit for m in modules))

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
