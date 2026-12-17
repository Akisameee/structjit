"""Run the same input through the reference and native codecs."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from structjit import DecodeError
from structjit.llvm import compile_decoder, compile_encoder
from structjit.llvm.cache import Layout
from structjit.llvm.compiler import Compiler
from structjit.llvm.emitter import API, ENCODE_API
from structjit.llvm.jit import NativeModule


class CodecTestCase(TestCase):
    def setUp(self):
        self.directory = Path(self.enterContext(TemporaryDirectory()))

    def native(self, cls, optimized, encoding=False):
        layout = Layout(cls, encoding, optimize=optimized)
        symbols = API | ENCODE_API if encoding else API
        return NativeModule(layout, symbols, self.directory, Compiler)

    def compiled(self, cls):
        return (
            compile_encoder(cls, directory=self.directory).encode,
            compile_decoder(cls, directory=self.directory).decode,
        )

    def codecs(self, cls):
        yield bytes, cls.decode
        yield (
            self.native(cls, False, encoding=True).function('encode'),
            self.native(cls, False).function('decode'),
        )
        yield self.compiled(cls)

    def compare_decoders(self, before, after, inputs, *, errors=(DecodeError,), encode=None):
        for raw in inputs:
            try:
                expected = before(raw)
            except errors as exc:
                with self.assertRaises(type(exc), msg=raw.hex()):
                    after(raw)
            else:
                actual = after(raw)
                self.assertEqual(repr(actual), repr(expected), raw.hex())
                if encode is not None:
                    data = bytes(expected)
                    self.assertEqual(bytes(actual), data)
                    self.assertEqual(encode(actual), data, raw.hex())
