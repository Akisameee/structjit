"""Native Struct input, counted repetition and bit writes for the shared search."""

from __future__ import annotations

from collections.abc import Iterable, Mapping

from llvmlite import ir

from ..expr import MISSING, Attr, Expr, ExprOp, is_var
from ..ir import DefaultType, Role, SetOp, Site, Wire, WireType
from ..nodes import StructNode
from .bits import transfer
from .emitter import (
    BUFFER,
    I1,
    I8,
    I32,
    I64,
    NULL,
    OUTPUT,
    OWNERS,
    PTR,
    REFS,
    SEQUENCES,
    USED,
)
from .scan import ScanEmitter


class EncodeEmitter(ScanEmitter):
    @property
    def refs(self):
        return self.get(REFS)

    def check_error(self, bad: ir.Value) -> None:
        with self.b.if_then(bad, likely=False):
            self.b.branch(self.error)

    def checked(self, obj: ir.Value) -> ir.Value:
        self.check_error(self.b.icmp_unsigned('==', obj, NULL))
        return obj

    def instance(self, obj: ir.Value, cls: type | tuple[type, ...]) -> ir.Value:
        result = self.call('PyObject_IsInstance', obj, self.ref(cls))
        self.check_error(self.b.icmp_signed('<', result, I32(0)))
        return self.b.icmp_signed('>', result, I32(0))

    def exact_types(self, obj: ir.Value, *classes: type) -> tuple[ir.Value, ...]:
        kind = self.checked(self.call('PyObject_Type', obj))
        matches = tuple(self.b.icmp_unsigned('==', kind, self.ref(cls)) for cls in classes)
        self.call('Py_DecRef', kind)
        return matches

    def pin(self, obj: ir.Value, *, owned: bool = False) -> None:
        # Borrowed field values must survive arbitrary iterator side effects.
        status = self.call('PyList_Append', self.get(OWNERS), obj)
        if owned:
            self.call('Py_DecRef', obj)
        self.check_error(self.b.icmp_signed('<', status, I32(0)))

    def input_mark(self) -> ir.Value:
        return self.call('PyList_Size', self.get(OWNERS))

    def restore_inputs(self, start: ir.Value) -> None:
        owners = self.get(OWNERS)
        end = self.call('PyList_Size', owners)
        with self.b.if_then(self.b.icmp_unsigned('<', start, end)):
            status = self.call('PyList_SetSlice', owners, start, end, NULL)
            self.check_error(self.b.icmp_signed('<', status, I32(0)))

    def get_input(self, site: int) -> ir.Value:
        return self.b.inttoptr(self.load(site, Attr.INPUT), PTR)

    def set_input(self, site: int, obj: ir.Value) -> None:
        self.store(site, self.b.ptrtoint(obj, I64), Attr.INPUT)

    def open_struct(self, root: StructNode, source: ir.Value) -> None:
        b = self.b
        self.set_input(-1, source)
        with self.b.if_else(self.instance(source, root)) as (record, mapping):
            with record:
                attrs = self.checked(self.call('PyObject_GenericGetDict', source, NULL))
                self.pin(attrs, owned=True)
                self.set_input(-1, attrs)
            with mapping:
                self.require(self.instance(source, dict))

        if root in self.compiler.factories:
            # Keep the memo alive across all retries inside this Struct.
            memo = self.checked(self.call('PyDict_New'))
            self.pin(memo, owned=True)
            self.store(-1, b.ptrtoint(memo, I64), Attr.FACTORIES)

    def field_input(self, site: Site) -> ir.Value:
        b = self.b
        missing = self.ref(MISSING)
        if site.name is None:
            return missing
        name = self.field_name(self.fn_root, site.index)
        obj = self.call('PyDict_GetItemWithError', self.get_input(-1), name)
        absent = b.icmp_unsigned('==', obj, NULL)
        with b.if_else(absent) as (empty, found):
            with empty:
                self.check_error(b.icmp_unsigned('!=', self.call('PyErr_Occurred'), NULL))
            with found:
                self.pin(obj)
        return b.select(absent, missing, obj)

    def bind_input(self, site: Site) -> None:
        if site.parent is None:
            supplied = self.field_input(site)
        else:
            supplied = self.get_input(site.parent)
            if site.role is Role.ITEM:
                i = self.load(site.parent, Attr.INDEX)
                supplied = self.checked(self.call('PyTuple_GetItem', supplied, i))
        self.set_input(site.id, self.input_value(site, supplied))

    def input_value(self, site: Site, supplied: ir.Value) -> ir.Value:
        if site.default_type is DefaultType.NONE:
            return supplied
        b = self.b
        absent = b.icmp_unsigned('==', supplied, self.ref(MISSING))
        key = ('default', self.compiler.layout.ids[self.fn_root], site.id)
        if site.default_type is DefaultType.VALUE:
            return b.select(absent, self.reference(key), supplied)

        before = b.block
        with b.if_then(absent):
            memo = b.inttoptr(self.load(-1, Attr.FACTORIES), PTR)
            slot = self.reference(('factory_key', site.id))
            cached = self.call('PyDict_GetItemWithError', memo, slot)
            found = b.block
            with b.if_then(b.icmp_unsigned('==', cached, NULL)):
                self.check_error(b.icmp_unsigned('!=', self.call('PyErr_Occurred'), NULL))
                obj = self.checked(self.call('PyObject_CallNoArgs', self.reference(key)))
                status = self.call('PyDict_SetItem', memo, slot, obj)
                self.call('Py_DecRef', obj)
                self.check_error(b.icmp_signed('<', status, I32(0)))
                created = b.block
            generated = b.phi(PTR)
            generated.add_incoming(cached, found)
            generated.add_incoming(obj, created)
            ready = b.block
        result = b.phi(PTR)
        result.add_incoming(supplied, before)
        result.add_incoming(generated, ready)
        return result

    def absent(self, obj: ir.Value) -> ir.Value:
        return self.b.or_(
            self.b.icmp_unsigned('==', obj, self.ref(MISSING)),
            self.b.icmp_unsigned('==', obj, self.ref(None)),
        )

    def sequence(self, source: ir.Value) -> ir.Value:
        """A built-in tuple is already stable. Other inputs share a snapshot across retries."""
        b = self.b
        self.compiler.uses_sequences = True
        is_tuple, is_list = self.exact_types(source, tuple, list)
        direct = b.block
        with b.if_then(b.not_(is_tuple)):
            snapshot = self.snapshot(source, is_list)
            loaded = b.block
        result = b.phi(PTR)
        result.add_incoming(source, direct)
        result.add_incoming(snapshot, loaded)
        return result

    def snapshot(self, source: ir.Value, is_list: ir.Value) -> ir.Value:
        b = self.b
        cache = self.get(SEQUENCES)
        key = self.checked(self.call('PyLong_FromVoidPtr', source))
        pair = self.call('PyDict_GetItemWithError', cache, key)
        with b.if_else(b.icmp_unsigned('==', pair, NULL)) as (first, retry):
            with first:
                self.pin(key, owned=True)
                self.check_error(b.icmp_unsigned('!=', self.call('PyErr_Occurred'), NULL))
                with b.if_then(b.not_(is_list)):
                    self.require(b.not_(self.instance(source, (Mapping, str))))
                    self.require(self.instance(source, Iterable))
                snapshot = self.checked(self.call('PySequence_Tuple', source))
                entry = self.call('PyTuple_Pack', I64(2), source, snapshot)
                self.call('Py_DecRef', snapshot)
                self.checked(entry)
                status = self.call('PyDict_SetItem', cache, key, entry)
                self.call('Py_DecRef', entry)
                self.check_error(b.icmp_signed('<', status, I32(0)))
                first_block = b.block
            with retry:
                self.call('Py_DecRef', key)
                saved = self.call('PyTuple_GetItem', pair, I64(1))
                retry_block = b.block
        result = b.phi(PTR)
        result.add_incoming(snapshot, first_block)
        result.add_incoming(saved, retry_block)
        return result

    def input_length(self, op: ExprOp, index: int) -> ir.Value:
        site = self.plan.sites[index]
        source = self.input_value(site, self.field_input(site))
        if op == ExprOp.INPUT_COUNT:
            return self.call('PyTuple_Size', self.sequence(source))
        self.require(self.instance(source, bytes))
        size = self.call('PyBytes_Size', source)
        self.check_error(self.b.icmp_signed('<', size, I64(0)))
        return size

    def prepare_items(self, site: int, low: ir.Value, high: ir.Value) -> ir.Value:
        items = self.sequence(self.get_input(site))
        length = self.call('PyTuple_Size', items)
        self.require(self.b.icmp_unsigned('>=', length, low))
        self.require(self.b.icmp_unsigned('<=', length, high))
        self.set_input(site, items)
        return length

    def expr(self, expr: int | Expr) -> ir.Value:
        if not isinstance(expr, Expr) or expr._op != ExprOp.INPUT_HINT:
            return super().expr(expr)
        b = self.b
        source = self.get_input(expr._args[0]._args[0])
        exact, = self.exact_types(source, int)
        before = b.block
        with b.if_then(exact):
            # Outside uint64 the original assignment always rejects the input.
            # A masked hint can only retain extra paths in that case.
            number = self.call('PyLong_AsUnsignedLongLongMask', source)
            converted = b.block
        result = b.phi(I64)
        result.add_incoming(I64(-1), before)
        result.add_incoming(number, converted)
        return result

    def ensure_span(self, pos: ir.Value, width: ir.Value, wire: Wire) -> ir.Value:
        """Grow the output before writing. Capacity survives a retry."""
        b = self.b
        end = b.add(pos, width)
        with b.if_then(b.icmp_unsigned('>=', end, I64(1 << 63)), likely=False):
            self.execution_error(OverflowError, 'expression exceeds the LLVM integer range')
        needed = b.lshr(b.add(end, I64(63)), I64(6))
        used = self.get(OUTPUT, USED)
        with b.if_then(b.icmp_unsigned('>', needed, used)):
            result = b.call(self.compiler.reserve, [self.ptr(OUTPUT), b.sub(needed, used)])
            self.check_error(b.icmp_signed('<', result, I64(0)))
            # Masked writes preserve adjacent bits. Initialize new words before
            # their first read. A bytes copy fully replaces all but its last word.
            words = self.get(OUTPUT, BUFFER)
            if wire.type in (WireType.INTEGER, WireType.BYTES):
                b.store(I64(0), b.gep(words, [b.sub(needed, I64(1))]))
            else:
                clear = self.compiler.module.declare_intrinsic('llvm.memset', [PTR, I64])
                dest = b.bitcast(b.gep(words, [used]), PTR)
                b.call(clear, [dest, I8(0), b.shl(b.sub(needed, used), I64(3)), I1(0)])
        return end

    def unsigned(self, source: ir.Value, width: int | None) -> ir.Value:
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
        if width is not None:
            self.require(b.icmp_unsigned('<', number, I64(1 << width)))
        return number

    def assigned(self, site: int, wire: Wire, expr: Expr) -> ir.Value:
        b = self.b
        # A bare absent result does not fit the destination. Arithmetic inside
        # the expression still demands numeric operands and raises on absence.
        number, present = self.operand(expr)
        self.require(present)
        self.require(b.icmp_unsigned('<', number, I64(1 << wire.bits)))
        source = self.get_input(site)
        with b.if_then(b.icmp_unsigned('!=', source, self.ref(MISSING))):
            supplied = self.unsigned(source, wire.bits)
            self.require(b.icmp_unsigned('==', supplied, number))
        return number

    def assign(self, op: SetOp) -> None:
        site, wire = op.site.id, op.wire
        assert wire is not None
        target, source = op.inputs
        if target._op == ExprOp.BUFFER:
            number = self.load(*source._args) if is_var(source, Attr.VALUE) else self.expr(source)
            self.store_buffer(op, number)
            return
        if source._op == ExprOp.ASSIGNED:
            number = self.assigned(site, wire, source._args[0])
        elif is_var(source, Attr.INPUT):
            number = self.unpack_input(source._args[0], wire)
        else:
            number = self.expr(source)
        self.store(site, number)

    def unpack_input(self, site: int, wire: Wire) -> ir.Value:
        b = self.b
        source = self.get_input(site)
        if wire.type is WireType.EMPTY:
            self.require(self.absent(source))
            return I64(0)
        if wire.type is WireType.BYTES:
            self.require(self.instance(source, bytes))
            size = self.call('PyBytes_Size', source)
            self.check_error(b.icmp_signed('<', size, I64(0)))
            return size
        if wire.type is WireType.INTEGER:
            return self.unsigned(source, wire.bits)
        missing = b.icmp_unsigned('==', source, self.ref(MISSING))
        return self.unsigned(b.select(missing, self.ref(0), source), None)

    def store_buffer(self, op: SetOp, number: ir.Value) -> None:
        b = self.b
        site, wire = op.site.id, op.wire
        assert wire is not None
        size = number if wire.type is WireType.BYTES else None
        start, end = self.span(op, op.inputs[0], size)
        if wire.type is WireType.BYTES:
            with b.if_then(self.truth(number)):
                buf = b.bitcast(self.get(OUTPUT, BUFFER), PTR)
                dest = b.gep(buf, [b.lshr(start, I64(3))])
                src = self.checked(self.call('PyBytes_AsString', self.get_input(site)))
                copy = self.compiler.module.declare_intrinsic('llvm.memcpy', [PTR, PTR, I64])
                b.call(copy, [dest, src, number, I1(0)])
            return
        if wire.type in (WireType.PADDING, WireType.ALIGN):
            width = b.sub(end, start)
            limit = b.shl(I64(1), b.and_(width, I64(63)))
            fits = b.icmp_unsigned('<', number, limit)
            self.require(b.or_(b.icmp_unsigned('>=', width, I64(64)), fits))
        data = b.bitcast(self.get(OUTPUT, BUFFER), PTR)
        transfer(b, data, start, end, wire, number)
