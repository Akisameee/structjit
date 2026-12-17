"""One MCJIT module per layout. Cache relocatable objects, never process addresses."""

from __future__ import annotations

import ctypes as ct
import sys
import zlib
from collections.abc import Callable, Iterable
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING

import llvmlite
from llvmlite import binding as llvm

from . import cache

if TYPE_CHECKING:
    from .compiler import Compiler

llvm.initialize_native_target()
llvm.initialize_native_asmprinter()

TRIPLE = llvm.get_process_triple()
CPU = llvm.get_host_cpu_name()
FEATURES = llvm.get_host_cpu_features().flatten()
TARGET = llvm.Target.from_triple(TRIPLE)

PLATFORM = (
    sys.implementation.cache_tag, getattr(sys, 'abiflags', ''), llvmlite.__version__,
    llvm.llvm_version_info, TRIPLE, CPU, FEATURES,
)
_EMPTY_MODULE = llvm.parse_assembly('')

METH_FASTCALL = 0x0080


class _MethodDef(ct.Structure):
    _fields_ = [
        ('ml_name', ct.c_char_p),
        ('ml_meth', ct.c_void_p),
        ('ml_flags', ct.c_int),
        ('ml_doc', ct.c_char_p),
    ]


_new_function = ct.PYFUNCTYPE(
    ct.py_object, ct.POINTER(_MethodDef), ct.py_object, ct.py_object,
)(('PyCFunction_NewEx', ct.pythonapi))


class NativeModule:
    def __init__(
        self,
        layout: cache.Layout,
        symbols: Iterable[str],
        directory: Path,
        compiler_factory: Callable[[cache.Layout], Compiler],
        *,
        speed_level: int | None = 3,
    ) -> None:
        platform = PLATFORM if speed_level is None else (*PLATFORM, speed_level)
        self.fingerprint = layout.fingerprint(platform)
        name = 'StructEncode' if layout.encoding else 'StructSearch'
        self.path = directory / f'{name}-{self.fingerprint[:32]}.fpobj'
        record = cache.load(self.path, self.fingerprint, layout)
        self.hit = record is not None
        machine = TARGET.create_target_machine(cpu=CPU, features=FEATURES, jit=True)
        if record is None:
            compiler = compiler_factory(layout)
            module = compiler.module
            module.triple = TRIPLE
            module.data_layout = str(machine.target_data)
            self.ir = str(module)
            with llvm.parse_assembly(self.ir) as parsed:
                parsed.verify()
                if speed_level is not None:
                    with (
                        llvm.create_pipeline_tuning_options(speed_level=speed_level) as options,
                        llvm.create_pass_builder(machine, options) as builder,
                        builder.getModulePassManager() as passes,
                    ):
                        passes.run(parsed, builder)
                    parsed.verify()
                obj = machine.emit_object(parsed)
            keys = tuple(compiler.references)
            self.constants = tuple(map(layout.resolve, keys))
            cache.save(self.path, self.fingerprint, keys, self.ir, obj)
        else:
            self.constants, self._compressed_ir, obj = record

        # Only the relocatable object is shared. Link it against this interpreter.
        for symbol in symbols:
            address = ct.cast(getattr(ct.pythonapi, symbol), ct.c_void_p).value
            llvm.add_symbol(symbol, address)
        self.engine = llvm.create_mcjit_compiler(_EMPTY_MODULE.clone(), machine)
        with llvm.ObjectFileRef.from_data(obj) as binary:
            self.engine.add_object_file(binary)
            self.engine.finalize_object()

    @cached_property
    def ir(self):
        return zlib.decompress(self._compressed_ir).decode()

    def function(self, name: str):
        address = self.engine.get_function_address(name)
        if not address:
            raise RuntimeError(f'no address for {name}')
        method = _MethodDef(name.encode('ascii'), address, METH_FASTCALL, None)
        # CPython borrows ml_meth and the definition. The bound self tuple owns
        # both, even if the caller keeps this function after dropping the codec.
        state = (*self.constants, method, self.engine)
        return _new_function(ct.byref(method), state, 'structjit')
