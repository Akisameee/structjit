"""Emit resumable search functions for Struct nodes."""

from llvmlite import ir

from ..expr import FIELD_REFS, Expr
from ..ir import OpType, ResultType, Role, WireType
from .emitter import (
    BITS,
    BUFFER,
    COUNT,
    CUR,
    DATA,
    END,
    FIRST_ITEM,
    FRAME,
    HEADER,
    HIGH,
    I1,
    I8,
    I32,
    I64,
    LOW,
    OUTPUT,
    PARENT,
    POS,
    PTR,
    STACK,
    START,
    TAG,
    TAPE,
    USED,
    VALUE,
    Emitter,
)


class ScanEmitter(Emitter):
    """One resumable native function per Struct. No Python calls on branch failure."""

    frame_size = FRAME

    def emit(self, root):
        b = self.b
        _, self.base, self.floor, resume = self.fn.args
        self.fn_root = root
        self.plan = plan = self.compiler.plans[root]
        self.fail = self.block('backtrack')
        self.error = self.block('error')
        self.targets = []
        self.child_floor = b.alloca(I64)
        b.store(I64(0), self.child_floor)
        start = self.block('start')
        b.cbranch(resume, self.fail, start)
        b.position_at_end(start)
        if plan.encoding:
            self.open_struct(root)
        blocks = [self.block(f'search_{i}') for i in range(len(plan.blocks))]
        b.branch(blocks[plan.entry])
        for block, target in zip(plan.blocks, blocks, strict=True):
            b.position_at_end(target)
            # SSA values are local to a block and cannot survive a search edge.
            self.pending_end = None
            self.last_value = None
            for op in block.ops:
                self.operation(op)
            if not b.block.is_terminated:
                self.edges(block.edges, blocks)

        b.position_at_end(self.fail)
        top = self.get(STACK, USED)
        with b.if_then(b.icmp_unsigned('==', top, self.floor)):
            b.ret(I32(0))
        frame = b.sub(top, I64(self.frame_size))
        b.store(frame, self.ptr(STACK, USED))
        self.set(POS, self.read(frame, 1, STACK))
        b.store(self.read(frame, 2, STACK), self.ptr(TAPE, USED))
        self.set(CUR, self.read(frame, 3, STACK))
        b.store(self.read(frame, 4, STACK), self.child_floor)
        if self.compiler.encoding:
            self.restore_inputs(frame)
        dispatch = b.switch(self.read(frame, 0, STACK), self.error)
        for i, target in enumerate(self.targets):
            dispatch.add_case(I64(i), target)
        b.position_at_end(self.error)
        b.ret(I32(-1))

    def require(self, condition):
        ok = self.block('ok')
        self.b.cbranch(condition, ok, self.fail)
        self.b.position_at_end(ok)

    def reserve(self, vector, count):
        index = self.b.call(self.compiler.reserve, [self.ptr(vector), I64(count)])
        with self.b.if_then(self.b.icmp_signed('<', index, I64(0)), likely=False):
            self.b.branch(self.error)
        return index

    def save(self, target):
        frame = self.reserve(STACK, self.frame_size)
        self.write(frame, 0, I64(len(self.targets)), STACK)
        self.write(frame, 1, self.get(POS), STACK)
        self.write(frame, 2, self.get(TAPE, USED), STACK)
        self.write(frame, 3, self.get(CUR), STACK)
        self.write(frame, 4, self.b.load(self.child_floor), STACK)
        if self.compiler.encoding:
            self.save_inputs(frame)
        self.targets.append(target)

    def edges(self, edges, blocks):
        b = self.b
        for i, edge in enumerate(edges):
            last = i + 1 == len(edges)
            following = self.fail if last else self.block('next_edge')
            if edge.guard is not None:
                take = self.block('take')
                condition = self.expr(edge.guard, missing='false')
                b.cbranch(self.truth(condition), take, following)
                b.position_at_end(take)
            if not edge.commit and not last:
                self.save(following)
            b.branch(blocks[edge.target])
            if not last:
                b.position_at_end(following)

    def operation(self, op):
        kind, site = op.type, op.site
        if op.wire is not None and op.wire.type is WireType.INTEGER:
            if op.wire.signed or not 1 <= op.wire.bits <= 63:
                raise NotImplementedError(f'unsupported LLVM format {op.wire!r}')
        if kind is not OpType.SET:
            self.last_value = None
        if kind is OpType.ENTER:
            self.enter(site)
        elif kind is OpType.LEAVE:
            self.leave(site)
        elif kind is OpType.ADVANCE:
            if self.pending_end is None:
                start = self.get(POS)
                width = self.width(op.wire, op.inputs)
                end = self.ensure_span(start, width, op.wire)
            else:
                previous, end = self.pending_end
                assert previous == site.id
                self.pending_end = None
            self.set(POS, end)
        elif kind is OpType.SET:
            self.assign(op)
        elif kind is OpType.INIT:
            low, high = op.inputs
            low = self.expr(low)
            high = I64(-1) if high is None else self.expr(high)
            self.require(self.b.icmp_unsigned('<=', low, high))
            if self.compiler.encoding:
                low = high = self.prepare_items(low, high)
            self.reserve(TAPE, FIRST_ITEM - HEADER)
            cell = self.get(CUR)
            self.write(cell, LOW, low)
            self.write(cell, HIGH, high)
            self.write(cell, COUNT, I64(0))
        elif kind is OpType.FINISH:
            self.write(self.get(CUR), VALUE, self.read(self.get(TAPE, USED), -1))
        elif kind in (OpType.CALL, OpType.RESUME):
            self.child(self.target(site), kind is OpType.RESUME)
        elif kind is OpType.RETURN:
            if self.fn_root is self.compiler.root:
                pos = self.get(POS)
                if self.compiler.encoding:
                    self.require(self.b.icmp_unsigned('==', self.b.and_(pos, I64(7)), I64(0)))
                else:
                    self.require(self.b.icmp_unsigned('==', pos, self.get(BITS)))
            self.b.ret(I32(1))
        else:
            raise NotImplementedError(kind)

    def target(self, site):
        return self.compiler.layout.child(self.fn_root, self.plan.results[site.id].target)

    def enter(self, site):
        parent = self.get(CUR)
        supplied = None
        if site.role is Role.FIELD:
            self.write(self.base, HEADER + site.index, self.get(TAPE, USED))
            if self.compiler.encoding:
                supplied = self.field_input(site)
        elif site.role is Role.ITEM and self.compiler.encoding:
            count = self.read(self.get(TAPE, USED), -1)
            supplied = self.checked(self.call('PyTuple_GetItem', self.get_input(parent), count))
        if self.compiler.encoding:
            supplied = self.input_value(site, supplied)
        size = HEADER
        if self.plan.results[site.id].type is ResultType.STRUCT:
            size += len(self.compiler.plans[self.target(site)].fields)
        cell = self.reserve(TAPE, size)
        self.write(cell, PARENT, parent)
        self.write(cell, START, self.get(POS))
        if site.role is not Role.FIELD and self.plan.results[site.id].type is ResultType.INTEGER:
            # Unchecked padding and deferred integers can leave without a transfer.
            self.write(cell, VALUE, I64(0))
        if self.compiler.encoding:
            self.set_input(cell, supplied)
        self.set(CUR, cell)

    def leave(self, site):
        # Recovery can jump directly into this block. Read the active path again.
        cell = self.get(CUR)
        parent = self.read(cell, PARENT)
        if not self.compiler.encoding:
            self.write(cell, END, self.get(TAPE, USED))
        if site.role is Role.BRANCH:
            self.write(parent, TAG, I64(site.index))
            self.write(parent, VALUE, self.read(cell, VALUE))
        elif site.role is Role.ITEM:
            count = self.b.add(self.read(cell, -1), I64(1))
            self.write(self.reserve(TAPE, 1), 0, count)
        self.set(CUR, parent)

    def child(self, target, resume):
        b = self.b
        if not resume:
            b.store(self.get(STACK, USED), self.child_floor)
        status = b.call(
            self.compiler.scans[target],
            [self.ctx, self.get(CUR), b.load(self.child_floor), I1(int(resume))],
        )
        with b.if_then(b.icmp_signed('<', status, I32(0)), likely=False):
            b.ret(status)
        self.require(b.icmp_signed('>', status, I32(0)))
        self.write(self.get(CUR), VALUE, I64(0))

    def truth(self, number):
        return self.b.icmp_unsigned('!=', number, I64(0))

    def scalar(self, number, missing):
        absent = self.b.icmp_signed('==', number, I64(-1))
        if missing == 'false':
            return self.b.select(absent, I64(0), number)
        if missing == 'error':
            with self.b.if_then(absent, likely=False):
                self.b.ret(I32(-2))
        return number

    def context(self, name):
        b = self.b
        if name == 'pending':
            pending = b.icmp_unsigned('>', self.get(STACK, USED), b.load(self.child_floor))
            return b.zext(pending, I64)
        if name == 'i':
            return self.read(self.get(TAPE, USED), -1)
        cell = self.get(CUR)
        if name == 'lo':
            return self.read(cell, LOW)
        if name == 'hi':
            return self.read(cell, HIGH)
        if name == 'size_bits':
            return b.sub(self.get(POS), self.read(cell, START))
        if name == 'absent':
            return b.zext(b.icmp_signed('==', self.read(cell, VALUE), I64(-1)), I64)
        if name == 'input_absent' and self.compiler.encoding:
            return b.zext(self.absent(self.get_input(cell)), I64)
        raise NotImplementedError(f'unknown context reference ctx.{name}')

    def bytes_equal(self, literal):
        """Compare just the candidate span, without boxing it or reading past it."""
        b = self.b
        cell = self.get(CUR)
        size = I64(len(literal))
        fits = b.icmp_unsigned('==', self.read(cell, VALUE), size)
        if not literal:
            return fits

        module = self.compiler.module
        array = ir.ArrayType(I8, len(literal))
        constant = ir.GlobalVariable(module, array, module.get_unique_name('literal'))
        constant.linkage = 'internal'
        constant.global_constant = True
        constant.initializer = ir.Constant(array, bytearray(literal))
        if self.compiler.encoding:
            data = b.bitcast(self.get(OUTPUT, BUFFER), PTR)
        else:
            data = self.get(DATA)
        start = b.lshr(self.read(cell, START), I64(3))
        before = b.block
        loop, more, done = self.block('compare'), self.block('next_byte'), self.block('compared')
        b.cbranch(fits, loop, done)
        b.position_at_end(loop)
        index = b.phi(I64)
        index.add_incoming(I64(0), before)
        actual = b.load(b.gep(data, [b.add(start, index)]))
        expected = b.load(b.gep(constant, [I64(0), index]))
        b.cbranch(b.icmp_unsigned('==', actual, expected), more, done)
        b.position_at_end(more)
        following = b.add(index, I64(1))
        index.add_incoming(following, more)
        b.cbranch(b.icmp_unsigned('<', following, size), loop, done)
        b.position_at_end(done)
        equal = b.phi(I1)
        equal.add_incoming(I1(0), before)
        equal.add_incoming(I1(0), loop)
        equal.add_incoming(I1(1), more)
        return equal

    def expr(self, expr, missing='error'):
        b = self.b
        if isinstance(expr, int) and 0 <= expr < 1 << 63:
            return I64(int(expr))
        if not isinstance(expr, Expr):
            raise NotImplementedError(f'unsupported LLVM expression: {expr!r}')
        op, args = expr._op, expr._args
        if op in FIELD_REFS:
            cell = self.read(self.base, HEADER + args[0]._args[0])
            if op == 'branchof':
                return self.read(cell, TAG)
            if op == 'countof':
                return self.read(cell, VALUE)
            if args[1] is None:
                end = self.get(POS)
            else:
                following = self.read(self.base, HEADER + args[1])
                end = self.read(following, START)
            bits = b.sub(end, self.read(cell, START))
            if op == 'bitsizeof':
                return bits
            self.require(b.icmp_unsigned('==', b.and_(bits, I64(7)), I64(0)))
            return b.lshr(bits, I64(3))
        if op in ('input_size', 'input_count') and self.compiler.encoding:
            return self.input_length(op, args[0])
        if op == 'literal':
            return self.expr(args[0], missing)
        if op == 'i':
            if not args:
                raise NotImplementedError('i is only available inside a Repeat item')
            item = self.get(CUR)
            for _ in range(args[0]):
                item = self.read(item, PARENT)
            # The prefix count immediately before this item survives every retry.
            return self.read(item, -1)
        if op == 'value':
            if not args or args[0] < 0 or not self.plan.results[args[0]].scalar:
                raise NotImplementedError('value requires a scalar candidate')
            return self.read(self.get(CUR), VALUE)
        if op == 'field':
            index, _ = args
            if not self.plan.results[self.plan.fields[index].id].scalar:
                raise NotImplementedError(f'noninteger reference {expr!r}')
            slot = self.read(self.base, HEADER + index)
            return self.scalar(self.read(slot, VALUE), missing)
        if op == 'pos':
            return b.sub(self.get(POS), self.read(self.base, START))
        if op == 'offset':
            cell = self.read(self.base, HEADER + args[0]._args[0])
            return b.sub(self.read(cell, START), self.read(self.base, START))
        if op == '.':
            root, name = args
            if root._op == 'ctx':
                return self.context(name)
            raise NotImplementedError(f'unknown or forward reference {expr!r}')
        if op in ('min_len', 'max_len'):
            # Bounds are byte counts. A wide product keeps partial bits and
            # prevents large yet valid bounds from wrapping at 64 bits.
            wide = ir.IntType(128)
            bits = b.zext(self.expr(args[0]), wide)
            limit = b.mul(b.zext(self.expr(args[1]), wide), wide(8))
            comparison = '>=' if op == 'min_len' else '<='
            return b.zext(b.icmp_unsigned(comparison, bits, limit), I64)
        if len(args) != 2:
            raise NotImplementedError(f'unsupported LLVM expression: {expr!r}')
        ref = args[0]
        candidate = None
        if isinstance(ref, Expr) and ref._op == 'value' and ref._args and ref._args[0] >= 0:
            candidate = self.plan.results[ref._args[0]]
        if (
            candidate is not None and candidate.type is ResultType.BYTES
            and op in ('==', '!=') and type(args[1]) is bytes
        ):
            equal = self.bytes_equal(args[1])
            return b.zext(equal if op == '==' else b.not_(equal), I64)
        if candidate is not None and candidate.type is ResultType.LIST:
            cell = self.get(CUR)
            count = self.read(cell, VALUE)
            if op in ('==', '!=') and isinstance(args[1], list) and not args[1]:
                return b.zext(b.icmp_unsigned(op, count, I64(0)), I64)
            if (
                op == '[]'
                and type(args[1]) is int
                and args[1] == 0
                and self.plan.results[candidate.parts[0]].scalar
            ):
                with b.if_then(b.icmp_unsigned('==', count, I64(0)), likely=False):
                    b.ret(I32(-3))
                return self.scalar(self.read(cell, FIRST_ITEM + VALUE), missing)
        if op in ('and', 'or'):
            left = self.expr(args[0], 'false')
            before = b.block
            rhs, join = self.block('rhs'), self.block(op + '_end')
            yes, no = (rhs, join) if op == 'and' else (join, rhs)
            b.cbranch(self.truth(left), yes, no)
            b.position_at_end(rhs)
            second = b.zext(self.truth(self.expr(args[1], 'false')), I64)
            after = b.block
            b.branch(join)
            b.position_at_end(join)
            result = b.phi(I64)
            result.add_incoming(I64(int(op == 'or')), before)
            result.add_incoming(second, after)
            return result
        mode = 'keep' if op in ('==', '!=') else 'error'
        left = self.expr(args[0], mode)
        right = self.expr(args[1], mode)
        if op in ('==', '!=', '<', '<=', '>', '>='):
            return b.zext(b.icmp_unsigned(op, left, right), I64)
        if op in ('&', '|', '^'):
            return {'&': b.and_, '|': b.or_, '^': b.xor}[op](left, right)
        if op in ('<<', '>>') and type(args[1]) is int and 0 <= args[1] < 63:
            if op == '>>':
                return b.lshr(left, right)
            limit = I64(1 << (63 - args[1]))
            with b.if_then(b.icmp_unsigned('>=', left, limit), likely=False):
                b.ret(I32(-4))
            return b.shl(left, right)
        if op in ('+', '*'):
            result = (b.sadd_with_overflow if op == '+' else b.smul_with_overflow)(left, right)
            with b.if_then(b.extract_value(result, 1), likely=False):
                b.ret(I32(-4))
            return b.extract_value(result, 0)
        if op in ('%', '//') and type(args[1]) is int and args[1] > 0:
            return (b.urem if op == '%' else b.udiv)(left, right)
        raise NotImplementedError(f'unsupported LLVM expression: {expr!r}')

    def width(self, wire, inputs):
        b = self.b
        if wire.type is WireType.ALIGN:
            if type(inputs[0]) is not int or inputs[0] > 1 << 56:
                raise NotImplementedError('LLVM Align requires a constant unit')
            unit = I64(inputs[0] * 8)
            relative = b.sub(self.get(POS), self.read(self.base, START))
            width = b.urem(b.sub(unit, b.urem(relative, unit)), unit)
            if wire.checked and inputs[0] > 8:
                raise NotImplementedError('LLVM alignment assertion exceeds 63 bits')
        elif wire.type is WireType.PADDING:
            width = self.expr(inputs[0])
            if wire.checked and (type(inputs[0]) is not int or inputs[0] > 63):
                raise NotImplementedError('LLVM padding assertion requires a constant width <= 63')
        elif wire.type is WireType.INTEGER:
            width = I64(wire.bits)
        else:
            raise NotImplementedError(f'unsupported LLVM format {wire!r}')
        return width

    def byte_order(self, wire, number):
        b = self.b
        if wire.type is WireType.INTEGER and wire.endian == 'little' and wire.bits > 8:
            if wire.bits % 8:
                raise NotImplementedError('LLVM little-endian width must use whole bytes')
            number = b.lshr(b.bswap(number), I64(64 - wire.bits))
        return number

    def bits(self, start, end):
        """Read only bits in [start, end). The caller checked the whole range."""
        b = self.b
        before = b.block
        test, step, done = self.block('bits'), self.block('shift'), self.block('read')
        b.branch(test)
        b.position_at_end(test)
        at, acc = b.phi(I64), b.phi(I64)
        at.add_incoming(start, before)
        acc.add_incoming(I64(0), before)
        b.cbranch(b.icmp_unsigned('<', at, end), step, done)
        b.position_at_end(step)
        byte = b.load(b.gep(self.get(DATA), [b.lshr(at, I64(3))]))
        shift = b.and_(b.not_(at), I64(7))
        bit = b.and_(b.lshr(b.zext(byte, I64), shift), I64(1))
        acc.add_incoming(b.or_(b.shl(acc, I64(1)), bit), step)
        at.add_incoming(b.add(at, I64(1)), step)
        b.branch(test)
        b.position_at_end(done)
        return acc

    def ensure_span(self, start, width, wire):
        remaining = self.b.sub(self.get(BITS), start)
        self.require(self.b.icmp_unsigned('<=', width, remaining))
        return self.b.add(start, width)

    def span(self, op, expr, size=None):
        """Check access before touching memory. Reuse the end for the next ADVANCE."""
        b = self.b
        offset, extent = expr._args
        wire = op.wire
        if offset._op == 'pos':
            start = self.get(POS)
        else:
            start = b.add(self.read(self.base, START), self.expr(offset))
        if wire.type is WireType.BYTES:
            length = self.expr(extent._args[0])
            if size is not None:
                self.require(b.icmp_unsigned('==', length, size))
            self.require(b.icmp_unsigned('<', length, I64(1 << 60)))
            width = b.shl(length, I64(3))
        else:
            inputs = extent._args if wire.type is WireType.ALIGN else (extent,)
            width = self.width(wire, inputs)
        if offset._op == 'pos':
            end = self.ensure_span(start, width, wire)
            self.pending_end = op.site.id, end
        else:
            # Backfills are restricted to previously reserved space.
            end = b.add(start, width)
            self.require(b.icmp_unsigned('<=', end, self.get(POS)))
        if wire.type is WireType.BYTES:
            with b.if_then(self.truth(b.and_(start, I64(7))), likely=False):
                b.ret(I32(-5))
        return start, end

    def assign(self, op):
        _, source = op.inputs
        if source._op == 'buffer':
            start, end = self.span(op, source)
            if op.wire.type is WireType.BYTES:
                number = self.b.lshr(self.b.sub(end, start), I64(3))
            else:
                number = self.byte_order(op.wire, self.bits(start, end))
        elif source._op == 'literal' and source._args[0] is None:
            number = I64(-1)
        else:
            number = self.expr(source)
        self.write(self.get(CUR), VALUE, number)
