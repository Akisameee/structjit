"""Declare the layout functions and bind native codec entry points."""

import ctypes as ct
import os
import sys
from collections.abc import Callable
from pathlib import Path

from llvmlite import ir

from ..errors import DecodeError, EncodeError
from ..fields import Struct
from ..ir import DefaultType
from ..nodes import StructNode
from .build import BuildEmitter
from .cache import Layout
from .emitter import (
    API,
    BITS,
    BUFFER,
    CONTEXT,
    DATA,
    ENCODE_API,
    ENCODE_CONTEXT,
    HEADER,
    I1,
    I32,
    I64,
    INPUT,
    NULL,
    OUTPUT,
    OWNERS,
    POS,
    PTR,
    REFS,
    SEQUENCES,
    STACK,
    START,
    TAPE,
    Emitter,
    emit_reserve,
    function,
)
from .encode import EncodeEmitter
from .jit import NativeModule
from .scan import ScanEmitter


class EntryEmitter(Emitter):
    def emit(self, root: StructNode) -> None:
        b = self.b
        encoding = self.compiler.encoding
        context = self.compiler.context
        self.refs, argv, count = self.fn.args
        with b.if_then(b.icmp_unsigned('!=', count, I64(1)), likely=False):
            message = 'encode expects an object' if encoding else 'decode expects bytes'
            self.call('PyErr_SetObject', self.ref(TypeError), self.ref(message))
            b.ret(NULL)
        data = b.load(argv)
        self.ctx = b.alloca(context)
        b.store(ir.Constant(context, None), self.ctx)
        if not encoding:
            size = self.call('PyBytes_Size', data)
            with b.if_then(b.icmp_signed('<', size, I64(0)), likely=False):
                b.ret(NULL)
            with b.if_then(b.icmp_unsigned('>=', size, I64(1 << 60)), likely=False):
                self.call('PyErr_NoMemory')
                b.ret(NULL)
            self.set(DATA, self.call('PyBytes_AsString', data))
            self.set(BITS, b.shl(size, I64(3)))

        plan = self.compiler.plans[root]
        size = HEADER + len(plan.fields)
        base = b.call(self.compiler.reserve, [self.ptr(TAPE), I64(size)])
        with b.if_then(b.icmp_signed('<', base, I64(0)), likely=False):
            b.ret(NULL)
        self.write(base, START, I64(0))
        if encoding:
            self.set(REFS, self.refs)
            self.write(base, INPUT, b.ptrtoint(data, I64))
            owners = self.call('PyList_New', I64(0))
            with b.if_then(b.icmp_unsigned('==', owners, NULL), likely=False):
                self.call('PyMem_Free', b.bitcast(self.get(TAPE, BUFFER), PTR))
                b.ret(NULL)
            self.set(OWNERS, owners)
            if self.compiler.uses_sequences:
                sequences = self.call('PyDict_New')
                with b.if_then(b.icmp_unsigned('==', sequences, NULL), likely=False):
                    self.call('Py_DecRef', owners)
                    self.call('PyMem_Free', b.bitcast(self.get(TAPE, BUFFER), PTR))
                    b.ret(NULL)
                self.set(SEQUENCES, sequences)
        status = b.call(self.compiler.scans[root], [self.ctx, base, I64(0), I1(0)])
        success, release = self.block('matched'), self.block('release')
        dispatch = b.switch(status, release)
        dispatch.add_case(I32(1), success)
        failures = [
            ((EncodeError, f'{plan.name}: no byte-aligned encoding'), 0)
            if encoding else ((DecodeError, f'{plan.name}: no complete match'), 0),
            *self.compiler.failures.items(),
        ]
        paths = [(NULL, b.block)]
        for (exc, message), code in failures:
            target = self.block('raise')
            dispatch.add_case(I32(code), target)
            b.position_at_end(target)
            self.call('PyErr_SetObject', self.ref(exc), self.ref(message))
            paths.append((NULL, target))
            b.branch(release)
        b.position_at_end(success)
        if encoding:
            address = b.bitcast(self.get(OUTPUT, BUFFER), PTR)
            obj = self.call('PyBytes_FromStringAndSize', address, b.lshr(self.get(POS), I64(3)))
        else:
            obj = b.call(self.compiler.builders[root], [self.ctx, base, self.refs])
        paths.append((obj, success))
        b.branch(release)
        b.position_at_end(release)
        result = b.phi(PTR)
        for obj, block in paths:
            result.add_incoming(obj, block)
        if encoding:
            if self.compiler.uses_sequences:
                self.call('Py_DecRef', self.get(SEQUENCES))
            self.call('Py_DecRef', self.get(OWNERS))
            self.call('PyMem_Free', b.bitcast(self.get(OUTPUT, BUFFER), PTR))
        for vector in (STACK, TAPE):
            self.call('PyMem_Free', b.bitcast(self.get(vector, BUFFER), PTR))
        b.ret(result)


class Compiler:
    def __init__(self, layout: Layout) -> None:
        self.layout = layout
        cls = layout.root
        self.encoding = encoding = layout.encoding
        self.context = ENCODE_CONTEXT if encoding else CONTEXT
        self.api = API | ENCODE_API if encoding else API
        self.root = cls
        self.references: dict[tuple, int] = {}
        self.failures: dict[tuple[type[Exception], str], int] = {}
        self.module = ir.Module(name='StructEncode' if encoding else 'StructSearch')
        self.plans = layout.plans
        self.uses_sequences = False
        self.factories = {
            shape
            for shape, plan in self.plans.items()
            if encoding and any(
                op.site is not None and op.site.default_type is DefaultType.FACTORY
                for block in plan.blocks
                for op in block.ops
            )
        }
        if encoding and not self.factories:
            del self.api['PyObject_CallNoArgs']
        self.scans: dict[StructNode, ir.Function] = {}
        self.builders: dict[StructNode, ir.Function] = {}
        for symbol, signature in self.api.items():
            function(self.module, symbol, *signature)
        self.reserve = emit_reserve(self.module)
        for shape in self.plans:
            self.declare(shape)
        for shape, fn in self.scans.items():
            if encoding:
                EncodeEmitter(self, fn).emit(shape)
            else:
                ScanEmitter(self, fn).emit(shape)
                BuildEmitter(self, self.builders[shape]).emit(shape)
        name = 'encode' if encoding else 'decode'
        entry = function(self.module, name, PTR, PTR, PTR.as_pointer(), I64)
        EntryEmitter(self, entry).emit(cls)

    def declare(self, cls: StructNode) -> None:
        name = f'{len(self.scans)}_{self.plans[cls].name}'
        ctx = self.context.as_pointer()
        scan = function(self.module, 'scan_' + name, I32, ctx, I64, I64, I1)
        scan.attributes.add('noinline')
        self.scans[cls] = scan
        if not self.encoding:
            self.builders[cls] = function(self.module, 'build_' + name, PTR, ctx, I64, PTR)


class _CompiledCodec[S: Struct]:
    """Explicit opt-in. Unsupported constructs never silently fall back to Python."""

    operation: str

    def __init__(self, cls: type[S], directory: str | os.PathLike[str] | None = None) -> None:
        if sys.implementation.name != 'cpython' or ct.sizeof(ct.c_ssize_t) != 8:
            raise RuntimeError('structjit requires 64-bit CPython')
        if not isinstance(cls, type) or not issubclass(cls, Struct) or cls is Struct:
            raise TypeError('expected a Struct subclass')
        if directory is None:
            source = getattr(sys.modules.get(cls.__module__), '__file__', None)
            parent = Path(source).parent if source else Path.cwd()
            directory = os.environ.get('STRUCTJIT_CACHE_DIR', parent / '__pycache__' / 'structjit')
        layout = Layout(cls, encoding=self.operation == 'encode')
        symbols = API | ENCODE_API if layout.encoding else API
        self.native = NativeModule(layout, symbols, Path(directory), Compiler)
        setattr(self, self.operation, self.native.function(self.operation))


class CompiledDecoder[S: Struct](_CompiledCodec[S]):
    operation = 'decode'
    decode: Callable[[bytes], S]


class CompiledEncoder[S: Struct](_CompiledCodec[S]):
    operation = 'encode'
    encode: Callable[[S | dict], bytes]


def compile_encoder[S: Struct](
    cls: type[S],
    *,
    directory: str | os.PathLike[str] | None = None,
) -> CompiledEncoder[S]:
    """Compile a native encoder without replacing Struct.encode or __bytes__."""
    return CompiledEncoder(cls, directory)


def compile_decoder[S: Struct](
    cls: type[S],
    *,
    directory: str | os.PathLike[str] | None = None,
) -> CompiledDecoder[S]:
    """Compile a Struct decoder without changing its Python implementation."""
    return CompiledDecoder(cls, directory)
