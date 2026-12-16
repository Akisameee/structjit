"""Native Struct input, counted repetition and bit writes for the shared search."""

from collections.abc import Iterable, Mapping

from ..expr import MISSING, Expr
from ..ir import DefaultType, Role, WireType
from .emitter import (
    BUFFER,
    CUR,
    FACTORIES,
    FRAME,
    HEADER,
    I1,
    I8,
    I32,
    I64,
    INPUT,
    NULL,
    OUTPUT,
    OWNERS,
    PTR,
    REFS,
    SEQUENCES,
    STACK,
    TAG,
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

        if root in self.compiler.factories:
            # Keep the memo alive across all retries inside this Struct.
            memo = self.checked(self.call('PyDict_New'))
            self.pin(memo, owned=True)
            self.write(self.base, FACTORIES, self.b.ptrtoint(memo, I64))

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
        if site.default_type is DefaultType.NONE:
            return supplied
        b = self.b
        absent = b.icmp_unsigned('==', supplied, self.ref(MISSING))
        key = ('default', self.compiler.layout.ids[self.fn_root], site.id)
        if site.default_type is DefaultType.VALUE:
            return b.select(absent, self.reference(key), supplied)

        before = b.block
        with b.if_then(absent):
            memo = b.inttoptr(self.read(self.base, FACTORIES), PTR)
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

    def input_length(self, op, index):
        site = self.plan.fields[index]
        source = self.input_value(site, self.field_input(site))
        if op == 'input_count':
            return self.call('PyTuple_Size', self.sequence(source))
        self.require(self.instance(source, bytes))
        size = self.call('PyBytes_Size', source)
        self.check_error(self.b.icmp_signed('<', size, I64(0)))
        return size

    def prepare_items(self, low, high):
        cell = self.get(CUR)
        items = self.sequence(self.get_input(cell))
        length = self.call('PyTuple_Size', items)
        self.require(self.b.icmp_unsigned('>=', length, low))
        self.require(self.b.icmp_unsigned('<=', length, high))
        self.set_input(cell, items)
        # A Repeat has no Choice tag. Memoize whether any element can run
        # Python during integer conversion, including on a later retry.
        self.write(cell, TAG, I64(0))
        return length

    def exact_int(self, obj):
        kind = self.checked(self.call('PyObject_Type', obj))
        exact = self.b.icmp_unsigned('==', kind, self.ref(int))
        self.call('Py_DecRef', kind)
        return exact

    def expr(self, expr, missing='error'):
        if not isinstance(expr, Expr) or expr._op != 'input_hint':
            return super().expr(expr, missing)
        b = self.b
        cell = self.read(self.base, HEADER + expr._args[0])
        source = self.get_input(cell)
        exact = self.exact_int(source)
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

    def context(self, name):
        if name != 'opaque_items':
            return super().context(name)
        b = self.b
        cell = self.get(CUR)
        with b.if_then(b.icmp_unsigned('==', self.read(cell, TAG), I64(0))):
            items = self.get_input(cell)
            count = self.call('PyTuple_Size', items)
            self.write(cell, TAG, I64(1))
            start = b.block
            loop, check, opaque, done = (
                self.block(label)
                for label in ('inspect', 'check_type', 'opaque', 'inspected')
            )
            b.branch(loop)
            b.position_at_end(loop)
            i = b.phi(I64)
            i.add_incoming(I64(0), start)
            b.cbranch(b.icmp_unsigned('<', i, count), check, done)
            b.position_at_end(check)
            item = self.checked(self.call('PyTuple_GetItem', items, i))
            exact = self.exact_int(item)
            i.add_incoming(b.add(i, I64(1)), b.block)
            b.cbranch(exact, loop, opaque)
            b.position_at_end(opaque)
            self.write(cell, TAG, I64(2))
            b.branch(done)
            b.position_at_end(done)
        opaque = b.icmp_unsigned('==', self.read(cell, TAG), I64(2))
        return b.zext(opaque, I64)

    def ensure_span(self, pos, width, wire):
        """Grow the output before writing. Capacity survives a retry."""
        b = self.b
        end = b.add(pos, width)
        with b.if_then(b.icmp_unsigned('>=', end, I64(1 << 63)), likely=False):
            b.ret(I32(-4))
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

    def write_bits(self, start, width, number):
        b = self.b
        data = b.bitcast(self.get(OUTPUT, BUFFER), PTR)
        end = b.add(start, width)
        before = b.block
        test, write, done = self.block('bits'), self.block('write'), self.block('written')
        b.branch(test)
        b.position_at_end(test)
        at = b.phi(I64)
        at.add_incoming(start, before)
        b.cbranch(b.icmp_unsigned('<', at, end), write, done)
        b.position_at_end(write)
        ptr = b.gep(data, [b.lshr(at, I64(3))])
        offset = b.and_(at, I64(7))
        shift = b.trunc(b.sub(I64(7), offset), I8)
        mask = b.shl(I8(1), shift)
        old = b.load(ptr)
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
        if width is not None:
            self.require(b.icmp_unsigned('<', number, I64(1 << width)))
        return number

    def assigned(self, cell, wire, expr):
        b = self.b
        number = self.expr(expr)
        self.require(b.icmp_unsigned('<', number, I64(1 << wire.bits)))
        source = self.get_input(cell)
        with b.if_then(b.icmp_unsigned('!=', source, self.ref(MISSING))):
            supplied = self.unsigned(source, wire.bits)
            self.require(b.icmp_unsigned('==', supplied, number))
        return number

    def assign(self, op):
        site, wire = op.site, op.wire
        target, source = op.inputs
        # The preceding SET usually produced this exact slot in the same block.
        if target._op == 'buffer' and self.last_value is not None and source is self.last_value[0]:
            _, cell, number = self.last_value
            self.last_value = None
            self.store_buffer(op, cell, number)
            return
        if site.role is Role.FIELD:
            cell = self.read(self.base, HEADER + site.index)
        else:
            cell = self.get(CUR)
        if target._op == 'buffer':
            number = self.read(cell, VALUE) if source._op == 'value' else self.expr(source)
            self.store_buffer(op, cell, number)
            return
        if source._op == 'assigned':
            number = self.assigned(cell, wire, source._args[0])
        elif source._op == 'input':
            number = self.unpack_input(cell, wire)
        else:
            number = self.expr(source)
        self.write(cell, VALUE, number)
        self.last_value = target, cell, number

    def unpack_input(self, cell, wire):
        b = self.b
        source = self.get_input(cell)
        if wire.type is WireType.EMPTY:
            self.require(self.absent(source))
            return I64(-1)
        if wire.type is WireType.BYTES:
            self.require(self.instance(source, bytes))
            size = self.call('PyBytes_Size', source)
            self.check_error(b.icmp_signed('<', size, I64(0)))
            return size
        if wire.type is WireType.INTEGER:
            return self.unsigned(source, wire.bits)
        missing = b.icmp_unsigned('==', source, self.ref(MISSING))
        return self.unsigned(b.select(missing, self.ref(0), source), None)

    def store_buffer(self, op, cell, number):
        b = self.b
        wire = op.wire
        size = number if wire.type is WireType.BYTES else None
        start, end = self.span(op, op.inputs[0], size)
        if wire.type is WireType.BYTES:
            with b.if_then(self.truth(number)):
                buf = b.bitcast(self.get(OUTPUT, BUFFER), PTR)
                dest = b.gep(buf, [b.lshr(start, I64(3))])
                src = self.checked(self.call('PyBytes_AsString', self.get_input(cell)))
                copy = self.compiler.module.declare_intrinsic('llvm.memcpy', [PTR, PTR, I64])
                b.call(copy, [dest, src, number, I1(0)])
            return
        width = b.sub(end, start)
        if wire.type in (WireType.PADDING, WireType.ALIGN):
            limit = b.shl(I64(1), b.and_(width, I64(63)))
            fits = b.icmp_unsigned('<', number, limit)
            self.require(b.or_(b.icmp_unsigned('>=', width, I64(64)), fits))
        self.write_bits(start, width, self.byte_order(wire, number))
