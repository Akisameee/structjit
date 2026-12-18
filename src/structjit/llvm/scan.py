"""Emit resumable search functions for Struct nodes."""

from __future__ import annotations

from typing import TYPE_CHECKING, TypeGuard

from llvmlite import ir

from ..expr import COMPARISONS, FIELD_REFS, Expr, ExprOp
from ..ir import (
    AdvanceOp, InitOp, Op, OpType, ReturnOp, SetOp,
    Edge, ResultType, Role, Site, Wire, WireType,
)
from ..nodes import StructNode
from .bits import transfer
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

if TYPE_CHECKING:
    from .encode import EncodeEmitter


def is_encoder(emitter: ScanEmitter) -> TypeGuard[EncodeEmitter]:
    return emitter.compiler.encoding


class ScanEmitter(Emitter):
    """One resumable native function per Struct. No Python calls on branch failure."""

    frame_size = FRAME

    def emit(self, root: StructNode) -> None:
        b = self.b
        _, self.base, self.floor, resume, *self.arguments = self.fn.args
        self.fn_root = root
        self.plan = plan = self.compiler.plans[root]
        self.fail = self.block('backtrack')
        self.error = self.block('error')
        self.targets: list[ir.Block] = []
        self.child_floor = b.alloca(I64)
        b.store(I64(0), self.child_floor)
        start = self.block('start')
        b.cbranch(resume, self.fail, start)
        b.position_at_end(start)
        if is_encoder(self):
            self.open_struct(root)
        blocks = [self.block(f'search_{i}') for i in range(len(plan.blocks))]
        b.branch(blocks[plan.entry])
        for block, target in zip(plan.blocks, blocks, strict=True):
            b.position_at_end(target)
            # SSA values are local to a block and cannot survive a search edge.
            self.pending_end: tuple[int, ir.Value] | None = None
            self.last_value: tuple[Expr, ir.Value, ir.Value] | None = None
            for op in block.ops:
                self.origin = op.origin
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
        if is_encoder(self):
            self.restore_inputs(frame)
        dispatch = b.switch(self.read(frame, 0, STACK), self.error)
        for i, target in enumerate(self.targets):
            dispatch.add_case(I64(i), target)
        b.position_at_end(self.error)
        b.ret(I32(-1))

    def execution_error(self, exc: type[Exception], message: str) -> None:
        # The failure code crosses child calls unchanged. Only the entry point
        # constructs the Python exception, so successful searches pay no cost.
        if self.origin:
            message = f'{message} at {self.origin}'
        failures = self.compiler.failures
        code = failures.setdefault((exc, message), -2 - len(failures))
        self.b.ret(I32(code))

    def require(self, condition: ir.Value) -> None:
        ok = self.block('ok')
        self.b.cbranch(condition, ok, self.fail)
        self.b.position_at_end(ok)

    def reserve(self, vector: int, count: int) -> ir.Value:
        index = self.b.call(self.compiler.reserve, [self.ptr(vector), I64(count)])
        with self.b.if_then(self.b.icmp_signed('<', index, I64(0)), likely=False):
            self.b.branch(self.error)
        return index

    def save(self, target: ir.Block) -> None:
        frame = self.reserve(STACK, self.frame_size)
        self.write(frame, 0, I64(len(self.targets)), STACK)
        self.write(frame, 1, self.get(POS), STACK)
        self.write(frame, 2, self.get(TAPE, USED), STACK)
        self.write(frame, 3, self.get(CUR), STACK)
        self.write(frame, 4, self.b.load(self.child_floor), STACK)
        if is_encoder(self):
            self.save_inputs(frame)
        self.targets.append(target)

    def edges(self, edges: tuple[Edge, ...], blocks: list[ir.Block]) -> None:
        b = self.b
        for i, edge in enumerate(edges):
            last = i + 1 == len(edges)
            following = self.fail if last else self.block('next_edge')
            if edge.guard is not None:
                take = self.block('take')
                self.origin = edge.origin
                condition = self.expr(edge.guard, missing='false')
                b.cbranch(self.truth(condition), take, following)
                b.position_at_end(take)
            if not edge.commit and not last:
                self.save(following)
            b.branch(blocks[edge.target])
            if not last:
                b.position_at_end(following)

    def operation(self, op: Op) -> None:
        if isinstance(op, ReturnOp):
            if self.fn_root is self.compiler.root:
                pos = self.get(POS)
                if is_encoder(self):
                    self.require(self.b.icmp_unsigned('==', self.b.and_(pos, I64(7)), I64(0)))
                else:
                    self.require(self.b.icmp_unsigned('==', pos, self.get(BITS)))
            self.b.ret(I32(1))
            return
        site = op.site
        if isinstance(op, (SetOp, AdvanceOp)) and op.wire.type is WireType.INTEGER:
            if op.wire.signed or not 1 <= op.wire.bits <= 63:
                raise NotImplementedError(f'unsupported LLVM format {op.wire!r}')
        if not isinstance(op, SetOp):
            self.last_value = None
        if op.type is OpType.ENTER:
            self.enter(site)
        elif op.type is OpType.LEAVE:
            self.leave(site)
        elif isinstance(op, AdvanceOp):
            if self.pending_end is None:
                start = self.get(POS)
                width = self.width(op.wire, op.inputs)
                end = self.ensure_span(start, width, op.wire)
            else:
                previous, end = self.pending_end
                assert previous == site.id
                self.pending_end = None
            self.set(POS, end)
        elif isinstance(op, SetOp):
            self.assign(op)
        elif isinstance(op, InitOp):
            low, high = op.inputs
            low = self.expr(low)
            high = I64(-1) if high is None else self.expr(high)
            self.require(self.b.icmp_unsigned('<=', low, high))
            if is_encoder(self):
                low = high = self.prepare_items(low, high)
            self.reserve(TAPE, FIRST_ITEM - HEADER)
            cell = self.get(CUR)
            self.write(cell, LOW, low)
            self.write(cell, HIGH, high)
            self.write(cell, COUNT, I64(0))
        elif op.type is OpType.FINISH:
            self.write(self.get(CUR), VALUE, self.read(self.get(TAPE, USED), -1))
        elif op.type in (OpType.CALL, OpType.RESUME):
            self.child(site, op.type is OpType.RESUME)
        else:
            raise NotImplementedError(op.type)

    def target(self, site: Site) -> StructNode:
        return self.compiler.layout.child(self.fn_root, self.plan.child_index(site))

    def enter(self, site: Site) -> None:
        parent = self.get(CUR)
        supplied = None
        if site.role is Role.FIELD:
            self.write(self.base, HEADER + site.index, self.get(TAPE, USED))
            if is_encoder(self):
                supplied = self.field_input(site)
        elif site.role is Role.ITEM and is_encoder(self):
            count = self.read(self.get(TAPE, USED), -1)
            supplied = self.checked(self.call('PyTuple_GetItem', self.get_input(parent), count))
        if is_encoder(self):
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
        if is_encoder(self):
            self.set_input(cell, supplied)
        self.set(CUR, cell)

    def leave(self, site: Site) -> None:
        # Recovery can jump directly into this block. Read the active path again.
        cell = self.get(CUR)
        parent = self.read(cell, PARENT)
        if not is_encoder(self):
            self.write(cell, END, self.get(TAPE, USED))
        if site.role is Role.BRANCH:
            self.write(parent, TAG, I64(site.index))
            self.write(parent, VALUE, self.read(cell, VALUE))
        elif site.role is Role.ITEM:
            count = self.b.add(self.read(cell, -1), I64(1))
            self.write(self.reserve(TAPE, 1), 0, count)
        self.set(CUR, parent)

    def child(self, site: Site, resume: bool) -> None:
        b = self.b
        if not resume:
            b.store(self.get(STACK, USED), self.child_floor)
        arguments = [
            self.read(self.read(self.base, HEADER + index), VALUE)
            for index in self.plan.arguments[self.plan.child_index(site)]
        ]
        status = b.call(
            self.compiler.scans[self.target(site)],
            [self.ctx, self.get(CUR), b.load(self.child_floor), I1(int(resume)), *arguments],
        )
        with b.if_then(b.icmp_signed('<', status, I32(0)), likely=False):
            b.ret(status)
        self.require(b.icmp_signed('>', status, I32(0)))
        self.write(self.get(CUR), VALUE, I64(0))

    def truth(self, number: ir.Value) -> ir.Value:
        return self.b.icmp_unsigned('!=', number, I64(0))

    def scalar(self, number: ir.Value, missing: str) -> ir.Value:
        absent = self.b.icmp_signed('==', number, I64(-1))
        if missing == 'false':
            return self.b.select(absent, I64(0), number)
        if missing == 'error':
            with self.b.if_then(absent, likely=False):
                self.execution_error(TypeError, 'missing value in numeric expression')
        return number

    def context(self, name: str) -> ir.Value:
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
        if name == 'input_absent' and is_encoder(self):
            return b.zext(self.absent(self.get_input(cell)), I64)
        raise NotImplementedError(f'unknown context reference ctx.{name}')

    def bytes_equal(self, literal: bytes) -> ir.Value:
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
        if is_encoder(self):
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

    def expr(self, expr: int | Expr, missing: str = 'error') -> ir.Value:
        b = self.b
        if isinstance(expr, int) and 0 <= expr < 1 << 63:
            return I64(int(expr))
        if not isinstance(expr, Expr):
            raise NotImplementedError(f'unsupported LLVM expression: {expr!r}')
        op, args = expr._op, expr._args
        if op in FIELD_REFS:
            cell = self.read(self.base, HEADER + args[0]._args[0])
            if op == ExprOp.BRANCHOF:
                return self.read(cell, TAG)
            if op == ExprOp.COUNTOF:
                return self.read(cell, VALUE)
            if args[1] is None:
                end = self.get(POS)
            else:
                following = self.read(self.base, HEADER + args[1])
                end = self.read(following, START)
            bits = b.sub(end, self.read(cell, START))
            if op == ExprOp.BITSIZEOF:
                return bits
            self.require(b.icmp_unsigned('==', b.and_(bits, I64(7)), I64(0)))
            return b.lshr(bits, I64(3))
        if op in (ExprOp.INPUT_SIZE, ExprOp.INPUT_COUNT) and is_encoder(self):
            return self.input_length(op, args[0])
        if op == ExprOp.LITERAL:
            return self.expr(args[0], missing)
        if op == ExprOp.INDEX_VAR:
            if not args:
                raise NotImplementedError('i is only available inside a Repeat item')
            item = self.get(CUR)
            for _ in range(args[0]):
                item = self.read(item, PARENT)
            # The prefix count immediately before this item survives every retry.
            return self.read(item, -1)
        if op == ExprOp.VALUE:
            if not args or args[0] < 0 or not self.plan.shapes[args[0]].scalar:
                raise NotImplementedError('value requires a scalar candidate')
            return self.scalar(self.read(self.get(CUR), VALUE), missing)
        if op == ExprOp.ABSENT:
            if args[0]._op == ExprOp.VALUE:
                return self.context('absent')
            slot = self.read(self.base, HEADER + args[0]._args[0])
            absent = b.icmp_signed('==', self.read(slot, VALUE), I64(-1))
            return b.zext(absent, I64)
        if op == ExprOp.PARENT:
            return self.scalar(self.arguments[args[0]], missing)
        if op == ExprOp.FIELD:
            index, _ = args
            if not self.plan.shapes[self.plan.fields[index].id].scalar:
                raise NotImplementedError(f'noninteger reference {expr!r}')
            slot = self.read(self.base, HEADER + index)
            return self.scalar(self.read(slot, VALUE), missing)
        if op == ExprOp.POS:
            return b.sub(self.get(POS), self.read(self.base, START))
        if op == ExprOp.OFFSET:
            cell = self.read(self.base, HEADER + args[0]._args[0])
            return b.sub(self.read(cell, START), self.read(self.base, START))
        if op == ExprOp.MEMBER:
            root, name = args
            if root._op == ExprOp.CONTEXT:
                return self.context(name)
            raise NotImplementedError(f'unknown or forward reference {expr!r}')
        if op in (ExprOp.MIN_LEN, ExprOp.MAX_LEN):
            # Bounds are byte counts. A wide product keeps partial bits and
            # prevents large yet valid bounds from wrapping at 64 bits.
            wide = ir.IntType(128)
            bits = b.zext(self.expr(args[0]), wide)
            limit = b.mul(b.zext(self.expr(args[1]), wide), wide(8))
            comparison = '>=' if op == ExprOp.MIN_LEN else '<='
            return b.zext(b.icmp_unsigned(comparison, bits, limit), I64)
        if len(args) != 2:
            raise NotImplementedError(f'unsupported LLVM expression: {expr!r}')
        ref = args[0]
        candidate = None
        if isinstance(ref, Expr) and ref._op == ExprOp.VALUE and ref._args and ref._args[0] >= 0:
            candidate = self.plan.results[ref._args[0]]
        if (
            candidate is not None and candidate.type is ResultType.BYTES
            and op in (ExprOp.EQ, ExprOp.NE) and type(args[1]) is bytes
        ):
            equal = self.bytes_equal(args[1])
            return b.zext(equal if op == ExprOp.EQ else b.not_(equal), I64)
        if candidate is not None and candidate.type is ResultType.LIST:
            cell = self.get(CUR)
            count = self.read(cell, VALUE)
            if op in (ExprOp.EQ, ExprOp.NE) and isinstance(args[1], list) and not args[1]:
                return b.zext(b.icmp_unsigned(op, count, I64(0)), I64)
            if (
                op == ExprOp.INDEX
                and type(args[1]) is int
                and args[1] == 0
                and self.plan.shapes[candidate.parts[0]].scalar
            ):
                with b.if_then(b.icmp_unsigned('==', count, I64(0)), likely=False):
                    self.execution_error(IndexError, 'list index out of range')
                return self.scalar(self.read(cell, FIRST_ITEM + VALUE), missing)
        if op in (ExprOp.AND, ExprOp.OR):
            left = self.expr(args[0], 'false')
            before = b.block
            rhs, join = self.block('rhs'), self.block(op + '_end')
            yes, no = (rhs, join) if op == ExprOp.AND else (join, rhs)
            b.cbranch(self.truth(left), yes, no)
            b.position_at_end(rhs)
            second = b.zext(self.truth(self.expr(args[1], 'false')), I64)
            after = b.block
            b.branch(join)
            b.position_at_end(join)
            result = b.phi(I64)
            result.add_incoming(I64(int(op == ExprOp.OR)), before)
            result.add_incoming(second, after)
            return result
        mode = 'keep' if op in (ExprOp.EQ, ExprOp.NE) else 'error'
        left = self.expr(args[0], mode)
        right = self.expr(args[1], mode)
        if op in COMPARISONS:
            return b.zext(b.icmp_unsigned(op, left, right), I64)
        if op in (ExprOp.BIT_AND, ExprOp.BIT_OR, ExprOp.XOR):
            return {'&': b.and_, '|': b.or_, '^': b.xor}[op](left, right)
        if op in (ExprOp.LSHIFT, ExprOp.RSHIFT) and type(args[1]) is int and 0 <= args[1] < 63:
            if op == ExprOp.RSHIFT:
                return b.lshr(left, right)
            limit = I64(1 << (63 - args[1]))
            with b.if_then(b.icmp_unsigned('>=', left, limit), likely=False):
                self.execution_error(OverflowError, 'expression exceeds the LLVM integer range')
            return b.shl(left, right)
        if op in (ExprOp.ADD, ExprOp.SUB, ExprOp.MUL):
            # Operands and results are in [0, 2**63). Reject subtraction below zero.
            calculate = {
                ExprOp.ADD: b.sadd_with_overflow,
                ExprOp.SUB: b.usub_with_overflow,
                ExprOp.MUL: b.smul_with_overflow,
            }[op]
            result = calculate(left, right)
            with b.if_then(b.extract_value(result, 1), likely=False):
                self.execution_error(OverflowError, 'expression exceeds the LLVM integer range')
            return b.extract_value(result, 0)
        if op in (ExprOp.MOD, ExprOp.FLOOR_DIV) and type(args[1]) is int and args[1] > 0:
            return (b.urem if op == ExprOp.MOD else b.udiv)(left, right)
        raise NotImplementedError(f'unsupported LLVM expression: {expr!r}')

    def width(self, wire: Wire, inputs: tuple) -> ir.Value:
        b = self.b
        if wire.type is WireType.ALIGN:
            if type(inputs[0]) is not int or not 1 <= inputs[0] <= 1 << 56:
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

    def ensure_span(self, start: ir.Value, width: ir.Value, wire: Wire) -> ir.Value:
        remaining = self.b.sub(self.get(BITS), start)
        self.require(self.b.icmp_unsigned('<=', width, remaining))
        return self.b.add(start, width)

    def span(self, op: SetOp, expr: Expr, size: ir.Value | None = None) -> tuple[ir.Value, ir.Value]:
        """Check access before touching memory. Reuse the end for the next ADVANCE."""
        b = self.b
        offset, extent = expr._args
        wire = op.wire
        if offset._op == ExprOp.POS:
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
        if offset._op == ExprOp.POS:
            end = self.ensure_span(start, width, wire)
            self.pending_end = op.site.id, end
        else:
            # Backfills are restricted to previously reserved space.
            end = b.add(start, width)
            self.require(b.icmp_unsigned('<=', end, self.get(POS)))
        if wire.type is WireType.BYTES:
            with b.if_then(self.truth(b.and_(start, I64(7))), likely=False):
                self.execution_error(NotImplementedError, 'LLVM Bytes requires byte alignment')
        return start, end

    def assign(self, op: SetOp) -> None:
        _, source = op.inputs
        if source._op == ExprOp.BUFFER:
            start, end = self.span(op, source)
            if op.wire.type is WireType.BYTES:
                number = self.b.lshr(self.b.sub(end, start), I64(3))
            else:
                number = transfer(self.b, self.get(DATA), start, end, op.wire)
        elif source._op == ExprOp.LITERAL and source._args[0] is None:
            number = I64(-1)
        else:
            number = self.expr(source)
        self.write(self.get(CUR), VALUE, number)
