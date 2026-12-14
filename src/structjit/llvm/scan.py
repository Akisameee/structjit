"""Emit resumable search functions for Struct nodes."""

from llvmlite import ir

from ..expr import Expr
from ..ir import OpType, ResultType, Role, WireType
from .emitter import (
    BITS,
    COUNT,
    CUR,
    DATA,
    END,
    FIRST_ITEM,
    FRAME,
    HEADER,
    HIGH,
    I1,
    I32,
    I64,
    LOW,
    PARENT,
    POS,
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
        if kind is OpType.ENTER:
            self.enter(site)
        elif kind is OpType.LEAVE:
            self.leave(site)
        elif kind in (OpType.READ, OpType.WRITE):
            self.primitive(op.wire, op.inputs)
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

    def expr(self, expr, missing='error'):
        b = self.b
        if isinstance(expr, int) and 0 <= expr < 1 << 63:
            return I64(int(expr))
        if not isinstance(expr, Expr):
            raise NotImplementedError(f'unsupported LLVM expression: {expr!r}')
        op, args = expr._op, expr._args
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
        if op == '.':
            root, name = args
            if root._op == 'ctx':
                return self.context(name)
            if root._op == 'pos' and name == 'bits':
                return b.sub(self.get(POS), self.read(self.base, START))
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
        elif wire.type is WireType.INTEGER and not wire.signed and 1 <= wire.bits <= 63:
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

    def primitive(self, wire, inputs):
        b = self.b
        cell = self.get(CUR)
        if wire.type is WireType.EMPTY:
            self.write(cell, VALUE, I64(-1))
            return
        pos = self.get(POS)
        remaining = b.sub(self.get(BITS), pos)
        if wire.type is WireType.BYTES:
            length = self.expr(inputs[0])
            self.require(b.icmp_unsigned('<=', length, b.lshr(remaining, I64(3))))
            with b.if_then(self.truth(b.and_(pos, I64(7))), likely=False):
                b.ret(I32(-5))
            self.write(cell, VALUE, length)
            self.set(POS, b.add(pos, b.shl(length, I64(3))))
            return
        width = self.width(wire, inputs)
        self.require(b.icmp_unsigned('<=', width, remaining))
        end = b.add(pos, width)
        number = I64(0)
        if wire.type is WireType.INTEGER or wire.checked:
            number = self.bits(pos, end)
        number = self.byte_order(wire, number)
        self.write(cell, VALUE, number)
        self.set(POS, end)
