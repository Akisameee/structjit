"""Native Struct input, counted repetition and bit writes for the shared search."""

from collections.abc import Iterable, Mapping

from ..expr import MISSING
from ..ir import WireType
from .emitter import (
    BUFFER,
    CUR,
    FRAME,
    I1,
    I8,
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
    USED,
    VALUE,
)
from .scan import ScanEmitter


class EncodeEmitter(ScanEmitter):
    frame_size = FRAME + 1

    @property
    def refs(self):
        return self.get(REFS)

    def check_error(self, bad):
        with self.b.if_then(bad, likely=False):
            self.b.branch(self.error)

    def checked(self, obj):
        self.check_error(self.b.icmp_unsigned('==', obj, NULL))
        return obj

    def instance(self, obj, cls):
        result = self.call('PyObject_IsInstance', obj, self.ref(cls))
        self.check_error(self.b.icmp_signed('<', result, I32(0)))
        return self.b.icmp_signed('>', result, I32(0))

    def pin(self, obj, *, owned=False):
        # Borrowed field values must survive arbitrary iterator side effects.
        status = self.call('PyList_Append', self.get(OWNERS), obj)
        if owned:
            self.call('Py_DecRef', obj)
        self.check_error(self.b.icmp_signed('<', status, I32(0)))

    def save_inputs(self, frame):
        self.write(frame, FRAME, self.call('PyList_Size', self.get(OWNERS)), STACK)

    def restore_inputs(self, frame):
        owners = self.get(OWNERS)
        start = self.read(frame, FRAME, STACK)
        end = self.call('PyList_Size', owners)
        with self.b.if_then(self.b.icmp_unsigned('<', start, end)):
            status = self.call('PyList_SetSlice', owners, start, end, NULL)
            self.check_error(self.b.icmp_signed('<', status, I32(0)))

    def get_input(self, cell):
        return self.b.inttoptr(self.read(cell, INPUT), PTR)

    def set_input(self, cell, obj):
        self.write(cell, INPUT, self.b.ptrtoint(obj, I64))

    def open_struct(self, root):
        source = self.get_input(self.base)
        with self.b.if_else(self.instance(source, root)) as (record, mapping):
            with record:
                attrs = self.checked(self.call('PyObject_GenericGetDict', source, NULL))
                self.pin(attrs, owned=True)
                self.set_input(self.base, attrs)
            with mapping:
                self.require(self.instance(source, dict))

    def field_input(self, site):
        b = self.b
        missing = self.ref(MISSING)
        if site.name is None:
            return missing
        name = self.field_name(self.fn_root, site.index)
        obj = self.call('PyDict_GetItemWithError', self.get_input(self.base), name)
        absent = b.icmp_unsigned('==', obj, NULL)
        with b.if_else(absent) as (empty, found):
            with empty:
                self.check_error(b.icmp_unsigned('!=', self.call('PyErr_Occurred'), NULL))
            with found:
                self.pin(obj)
        return b.select(absent, missing, obj)

    def input_value(self, site, supplied):
        if supplied is None:
            supplied = self.get_input(self.get(CUR))
        if site.has_default:
            absent = self.b.icmp_unsigned('==', supplied, self.ref(MISSING))
            key = ('default', self.compiler.layout.ids[self.fn_root], site.id)
            supplied = self.b.select(absent, self.reference(key), supplied)
        return supplied

    def absent(self, obj):
        return self.b.or_(
            self.b.icmp_unsigned('==', obj, self.ref(MISSING)),
            self.b.icmp_unsigned('==', obj, self.ref(None)),
        )

    def sequence(self, source):
        """Retain both the original and snapshot across retries, keyed by identity."""
        b = self.b
        cache = self.get(SEQUENCES)
        key = self.checked(self.call('PyLong_FromVoidPtr', source))
        self.pin(key, owned=True)
        pair = self.call('PyDict_GetItemWithError', cache, key)
        with b.if_else(b.icmp_unsigned('==', pair, NULL)) as (first, retry):
            with first:
                self.check_error(b.icmp_unsigned('!=', self.call('PyErr_Occurred'), NULL))
                with b.if_then(b.not_(self.instance(source, (list, tuple)))):
                    self.require(b.not_(self.instance(source, (Mapping, str))))
                    self.require(self.instance(source, Iterable))
                snapshot = self.checked(self.call('PySequence_Tuple', source))
                entry = self.call('PyTuple_New', I64(2))
                with b.if_then(b.icmp_unsigned('==', entry, NULL), likely=False):
                    self.call('Py_DecRef', snapshot)
                    b.branch(self.error)
                self.call('Py_IncRef', source)
                self.call('PyTuple_SetItem', entry, I64(0), source)
                self.call('PyTuple_SetItem', entry, I64(1), snapshot)
                status = self.call('PyDict_SetItem', cache, key, entry)
                self.call('Py_DecRef', entry)
                self.check_error(b.icmp_signed('<', status, I32(0)))
                first_block = b.block
            with retry:
                saved = self.call('PyTuple_GetItem', pair, I64(1))
                retry_block = b.block
        result = b.phi(PTR)
        result.add_incoming(snapshot, first_block)
        result.add_incoming(saved, retry_block)
        return result

    def prepare_items(self, low, high):
        cell = self.get(CUR)
        items = self.sequence(self.get_input(cell))
        length = self.call('PyTuple_Size', items)
        self.require(self.b.icmp_unsigned('>=', length, low))
        self.require(self.b.icmp_unsigned('<=', length, high))
        self.set_input(cell, items)
        return length

    def output(self, width):
        """Grow in words. POS alone controls which bits are valid after a retry."""
        b = self.b
        pos = self.get(POS)
        end = b.add(pos, width)
        with b.if_then(b.icmp_unsigned('>=', end, I64(1 << 63)), likely=False):
            b.ret(I32(-4))
        needed = b.lshr(b.add(end, I64(63)), I64(6))
        used = self.get(OUTPUT, USED)
        with b.if_then(b.icmp_unsigned('>', needed, used)):
            result = b.call(self.compiler.reserve, [self.ptr(OUTPUT), b.sub(needed, used)])
            self.check_error(b.icmp_signed('<', result, I64(0)))
        self.set(POS, end)
        return b.bitcast(self.get(OUTPUT, BUFFER), PTR), pos, end

    def write_bits(self, width, number):
        b = self.b
        data, pos, end = self.output(width)
        before = b.block
        test, write, done = self.block('bits'), self.block('write'), self.block('written')
        b.branch(test)
        b.position_at_end(test)
        at = b.phi(I64)
        at.add_incoming(pos, before)
        b.cbranch(b.icmp_unsigned('<', at, end), write, done)
        b.position_at_end(write)
        ptr = b.gep(data, [b.lshr(at, I64(3))])
        offset = b.and_(at, I64(7))
        # A new octet starts at zero. Preserve only the preceding bits on retry.
        shift = b.trunc(b.sub(I64(7), offset), I8)
        mask = b.shl(I8(1), shift)
        old = b.select(b.icmp_unsigned('==', offset, I64(0)), I8(0), b.load(ptr))
        index = b.sub(b.sub(end, at), I64(1))
        bit = b.and_(b.lshr(number, b.and_(index, I64(63))), I64(1))
        bit = b.select(b.icmp_unsigned('<', index, I64(64)), bit, I64(0))
        out = b.or_(b.and_(old, b.not_(mask)), b.shl(b.trunc(bit, I8), shift))
        b.store(out, ptr)
        at.add_incoming(b.add(at, I64(1)), write)
        b.branch(test)
        b.position_at_end(done)

    def unsigned(self, source, width):
        b = self.b
        self.require(self.instance(source, int))
        number = self.call('PyLong_AsUnsignedLongLong', source)
        with b.if_then(b.icmp_unsigned('==', number, I64(-1)), likely=False):
            # Negative or oversized Python integers reject this path.
            with b.if_then(b.icmp_unsigned('!=', self.call('PyErr_Occurred'), NULL)):
                overflow = self.call('PyErr_ExceptionMatches', self.ref(OverflowError))
                self.check_error(b.icmp_signed('==', overflow, I32(0)))
                self.call('PyErr_Clear')
                b.branch(self.fail)
        limit = b.shl(I64(1), b.and_(width, I64(63)))
        fits = b.icmp_unsigned('<', number, limit)
        self.require(b.or_(b.icmp_unsigned('>=', width, I64(64)), fits))
        return number

    def primitive(self, wire, inputs):
        b = self.b
        cell = self.get(CUR)
        source = self.get_input(cell)
        if wire.type is WireType.EMPTY:
            self.require(self.absent(source))
            self.write(cell, VALUE, I64(-1))
            return
        if wire.type is WireType.BYTES:
            length = self.expr(inputs[0])
            self.require(self.instance(source, bytes))
            size = self.call('PyBytes_Size', source)
            self.check_error(b.icmp_signed('<', size, I64(0)))
            self.require(b.icmp_unsigned('==', length, size))
            with b.if_then(self.truth(b.and_(self.get(POS), I64(7))), likely=False):
                b.ret(I32(-5))
            with b.if_then(b.icmp_unsigned('>=', length, I64(1 << 60)), likely=False):
                b.ret(I32(-4))
            buf, pos, _ = self.output(b.shl(length, I64(3)))
            with b.if_then(self.truth(length)):
                dest = b.gep(buf, [b.lshr(pos, I64(3))])
                src = self.checked(self.call('PyBytes_AsString', source))
                copy = self.compiler.module.declare_intrinsic('llvm.memcpy', [PTR, PTR, I64])
                b.call(copy, [dest, src, length, I1(0)])
            self.write(cell, VALUE, length)
            return
        width = self.width(wire, inputs)
        if wire.type in (WireType.PADDING, WireType.ALIGN):
            source = b.select(b.icmp_unsigned('==', source, self.ref(MISSING)), self.ref(0), source)
        number = self.unsigned(source, width)
        self.write(cell, VALUE, number)
        self.write_bits(width, self.byte_order(wire, number))
