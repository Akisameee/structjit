"""Shared LLVM types, CPython ABI declarations and result/stack storage."""

from __future__ import annotations

from types import EllipsisType
from typing import TYPE_CHECKING

from llvmlite import ir

from ..nodes import StructNode

if TYPE_CHECKING:
    from .compiler import Compiler

I1, I8, I32, I64 = (ir.IntType(n) for n in (1, 8, 32, 64))
PTR = I8.as_pointer()
NULL = ir.Constant(PTR, None)
VOID = ir.VoidType()
API = {
    'PyMem_Realloc': (PTR, PTR, I64),
    'PyMem_Free': (VOID, PTR),
    'PyErr_NoMemory': (PTR,),
    'PyErr_SetObject': (VOID, PTR, PTR),
    'PyTuple_GetItem': (PTR, PTR, I64),
    'PyBytes_Size': (I64, PTR),
    'PyBytes_AsString': (PTR, PTR),
    'PyBytes_FromStringAndSize': (PTR, PTR, I64),
    'PyLong_FromUnsignedLongLong': (PTR, I64),
    'PyList_New': (PTR, I64),
    'PyList_SetItem': (I32, PTR, I64, PTR),
    'PyType_GenericAlloc': (PTR, PTR, I64),
    'PyObject_GenericGetDict': (PTR, PTR, PTR),
    'PyDict_SetItem': (I32, PTR, PTR, PTR),
    'Py_IncRef': (VOID, PTR),
    'Py_DecRef': (VOID, PTR),
}

ENCODE_API = {
    'PyObject_Type': (PTR, PTR),
    'PyLong_AsUnsignedLongLongMask': (I64, PTR),
    'PyObject_CallNoArgs': (PTR, PTR),
    'PyObject_IsInstance': (I32, PTR, PTR),
    'PyDict_New': (PTR,),
    'PyDict_GetItemWithError': (PTR, PTR, PTR),
    'PyList_Append': (I32, PTR, PTR),
    'PyList_Size': (I64, PTR),
    'PyList_SetSlice': (I32, PTR, I64, I64, PTR),
    'PyTuple_Size': (I64, PTR),
    'PyTuple_Pack': (PTR, I64, ...),
    'PySequence_Tuple': (PTR, PTR),
    'PyLong_AsUnsignedLongLong': (I64, PTR),
    'PyLong_FromVoidPtr': (PTR, PTR),
    'PyErr_Occurred': (PTR,),
    'PyErr_ExceptionMatches': (I32, PTR),
    'PyErr_Clear': (VOID,),
}

# All indices, including checkpoints, survive reallocations. A record's fields
# hold offsets of their values. A repeat interleaves prefix counts and items.
VECTOR = ir.LiteralStructType([I64.as_pointer(), I64, I64])
CONTEXT = ir.LiteralStructType([PTR, I64, I64, I64, VECTOR, VECTOR])
DATA, BITS, POS, CUR, TAPE, STACK = range(6)
ENCODE_CONTEXT = ir.LiteralStructType([*CONTEXT.elements, VECTOR, PTR, PTR, PTR])
OUTPUT, REFS, OWNERS, SEQUENCES = range(6, 10)
BUFFER, USED, CAPACITY = range(3)
PARENT, START, END, VALUE, TAG = range(5)
# An encoder never builds a result tree. Reuse the subtree end slot for input.
INPUT = END
# A Struct record never holds a Choice tag. Keep its per-call factory memo here.
FACTORIES = TAG
HEADER = 5
# Bounds are captured once on entry. Every item follows its own prefix count.
LOW, HIGH, COUNT = range(HEADER, HEADER + 3)
FIRST_ITEM = COUNT + 1
FRAME = 5  # resume label, bit position, tape length, current cell, child stack floor


def _index(n: int | ir.Value) -> ir.Value:
    return I64(n) if isinstance(n, int) else n


def function(
    module: ir.Module,
    name: str,
    result: ir.Type,
    *args: ir.Type | EllipsisType,
) -> ir.Function:
    variadic = bool(args) and args[-1] is ...
    signature = ir.FunctionType(result, args[:-1] if variadic else args, var_arg=variadic)
    return ir.Function(module, signature, name=name)


def emit_reserve(module: ir.Module) -> ir.Function:
    """Append words to a per-call vector. Return the old length, or -1 on OOM."""
    fn = function(module, 'reserve', I64, VECTOR.as_pointer(), I64)
    vec, amount = fn.args
    b = ir.IRBuilder(fn.append_basic_block('entry'))
    buf, used, cap = (b.gep(vec, [I32(0), I32(i)]) for i in range(3))
    old, capacity = b.load(used), b.load(cap)
    needed = b.add(old, amount)
    oom = fn.append_basic_block('oom')
    # The previous allocation and each constant request are below 2**60 words.
    with b.if_then(b.icmp_unsigned('>', needed, capacity), likely=False):
        doubled = b.add(b.shl(capacity, I64(1)), I64(64))
        target = b.select(b.icmp_unsigned('>', needed, doubled), needed, doubled)
        with b.if_then(b.icmp_unsigned('>=', target, I64(1 << 60))):
            b.branch(oom)
        data = b.call(
            module.get_global('PyMem_Realloc'),
            [b.bitcast(b.load(buf), PTR), b.mul(target, I64(8))],
        )
        with b.if_then(b.icmp_unsigned('==', data, NULL)):
            b.branch(oom)
        b.store(b.bitcast(data, I64.as_pointer()), buf)
        b.store(target, cap)
    b.store(needed, used)
    b.ret(old)
    b.position_at_end(oom)
    b.call(module.get_global('PyErr_NoMemory'), [])
    b.ret(I64(-1))
    return fn


class Emitter:
    refs: ir.Value

    def __init__(self, compiler: Compiler, fn: ir.Function) -> None:
        self.compiler = compiler
        self.fn = fn
        self.ctx = fn.args[0]
        self.b = ir.IRBuilder(self.block('entry'))

    def block(self, name: str) -> ir.Block:
        return self.fn.append_basic_block(name)

    def call(self, name: str, *args: ir.Value) -> ir.Value:
        return self.b.call(self.compiler.module.get_global(name), args)

    def ref(self, obj: object) -> ir.Value:
        return self.reference(self.compiler.layout.reference(obj))

    def reference(self, key: tuple) -> ir.Value:
        # Slot identity follows the source, even if two defaults are the same object.
        table = self.compiler.references
        idx = table.setdefault(key, len(table))
        return self.call('PyTuple_GetItem', self.refs, I64(idx))

    def field_name(self, cls: StructNode, index: int) -> ir.Value:
        return self.reference(('field', self.compiler.layout.ids[cls], index))

    def ptr(self, *indices: int) -> ir.Value:
        return self.b.gep(self.ctx, [I32(0), *map(I32, indices)])

    def get(self, *indices: int) -> ir.Value:
        return self.b.load(self.ptr(*indices))

    def set(self, index: int, val: ir.Value) -> None:
        self.b.store(val, self.ptr(index))

    def addr(self, cell: ir.Value, offset: int | ir.Value = 0, vector: int = TAPE) -> ir.Value:
        base = self.get(vector, BUFFER)
        return self.b.gep(base, [self.b.add(cell, _index(offset))])

    def read(self, cell: ir.Value, offset: int | ir.Value = 0, vector: int = TAPE) -> ir.Value:
        return self.b.load(self.addr(cell, offset, vector))

    def write(
        self,
        cell: ir.Value,
        offset: int | ir.Value,
        val: ir.Value,
        vector: int = TAPE,
    ) -> None:
        self.b.store(val, self.addr(cell, offset, vector))
