"""Emit resumable search functions with Struct-local variables."""

from __future__ import annotations

from collections import defaultdict, deque
from typing import TYPE_CHECKING, TypeGuard

from llvmlite import ir

from ..expr import COMPARISONS, Attr, Expr, ExprOp, Slot, is_var
from ..ir import (
    AdvanceOp, Edge, InitOp, Op, OpType, ResultType, ReturnOp, SetOp, Site,
    Wire, WireType,
)
from ..nodes import StructNode
from .bits import transfer
from .emitter import (
    BITS, BUFFER, DATA, I1, I8, I32, I64, NULL, OUTPUT, POS, PTR, RESULTS, STACK, USED, Emitter,
)

if TYPE_CHECKING:
    from .encode import EncodeEmitter


def is_encoder(emitter: ScanEmitter) -> TypeGuard[EncodeEmitter]:
    return emitter.compiler.encoding


class ScanEmitter(Emitter):
    """One independent function per Struct, sharing only the stack and streams."""

    def emit(self, root: StructNode) -> None:
        b = self.b
        _, self.base, self.floor, resume, *arguments = self.fn.args
        if is_encoder(self):
            source = arguments.pop(0)
        self.arguments = tuple(zip(arguments[::2], arguments[1::2], strict=True))
        self.fn_root = root
        self.plan = plan = self.compiler.plans[root]
        self.locals: dict[Slot, ir.Value] = {}
        self.reads: dict[ir.Block, set[Slot]] = defaultdict(set)
        self.writes: dict[ir.Block, set[Slot]] = defaultdict(set)
        self.checkpoints: dict[ir.Block, tuple[ir.Block, ir.Block]] = {}
        self.outputs: set[int] = set()
        if not is_encoder(self):
            for site in plan.sites:
                if site.name is not None or site.parent in self.outputs:
                    self.outputs.add(site.id)
        self.fail = self.block('backtrack')
        self.error = self.block('error')
        self.targets: list[tuple[ir.Block, tuple[Slot, ...]]] = []
        start = self.block('start')
        b.cbranch(resume, self.fail, start)
        b.position_at_end(start)
        if is_encoder(self):
            self.open_struct(root, source)
        blocks = [self.block(f'search_{i}') for i in range(len(plan.blocks))]
        b.branch(blocks[plan.entry])
        for block, target in zip(plan.blocks, blocks, strict=True):
            b.position_at_end(target)
            self.pending_end: tuple[int, ir.Value] | None = None
            for op in block.ops:
                self.origin = op.origin
                self.operation(op)
            if not b.block.is_terminated:
                self.edges(block.edges, blocks)

        self.emit_saves()
        self.emit_backtrack()
        b.position_at_end(self.error)
        b.ret(I32(-1))

    def emit_saves(self) -> None:
        """Fill the open checkpoint blocks once every possible retry is known."""
        if not self.checkpoints:
            return
        # A checkpoint can continue normally or resume at the next guard.
        # Other branches, including those inside an expression, already exist.
        predecessors: dict[ir.Block, list[ir.Block]] = defaultdict(list)
        for block in self.fn.blocks:
            if block in self.checkpoints:
                for target in self.checkpoints[block]:
                    predecessors[target].append(block)
            elif block.terminator is not None:
                for target in block.terminator.operands:
                    if isinstance(target, ir.Block):
                        predecessors[target].append(block)

        # Propagate reads backwards until the first write on each path.
        live = self.reads
        pending = deque(live)
        while pending:
            target = pending.popleft()
            for block in predecessors[target]:
                needed = live[target] - self.writes[block] - live[block]
                if needed:
                    live[block].update(needed)
                    pending.append(block)

        for block, (normal, retry) in self.checkpoints.items():
            self.b.position_at_end(block)
            self.save(retry, tuple(sorted(live[retry])))
            self.b.branch(normal)

    def emit_backtrack(self) -> None:
        # Frame = position, result/input mark, live variables, continuation id.
        # The final word gives us the exact layout before popping the frame.
        b = self.b
        b.position_at_end(self.fail)
        top = self.get(STACK, USED)
        with b.if_then(b.icmp_unsigned('==', top, self.floor)):
            b.ret(I32(0))
        dispatch = b.switch(self.read(top, -1, STACK), self.error)
        for label, (target, variables) in enumerate(self.targets):
            restore = self.block('restore')
            dispatch.add_case(I64(label), restore)
            b.position_at_end(restore)
            frame = b.sub(top, I64(3 + len(variables)))
            b.store(frame, self.ptr(STACK, USED))
            self.set(POS, self.read(frame, 0, STACK))
            mark = self.read(frame, 1, STACK)
            if is_encoder(self):
                self.restore_inputs(mark)
            else:
                b.store(mark, self.ptr(RESULTS, USED))
            for j, var in enumerate(variables, 2):
                b.store(self.read(frame, j, STACK), self.locals[var])
            b.branch(target)

    def slot(self, var: Slot) -> ir.Value:
        if var not in self.locals:
            with self.b.goto_entry_block():
                site, attr = var
                self.locals[var] = self.b.alloca(I64, name=f'{attr}_{site}')
        return self.locals[var]

    def load(self, site: int, attr: Attr = Attr.VALUE) -> ir.Value:
        var = site, attr
        if var not in self.writes[self.b.block]:
            self.reads[self.b.block].add(var)
        return self.b.load(self.slot(var))

    def store(self, site: int, value: ir.Value, attr: Attr = Attr.VALUE) -> None:
        var = site, attr
        self.writes[self.b.block].add(var)
        self.b.store(value, self.slot(var))

    def present(self, site: int) -> ir.Value:
        if self.plan.results[site].type is ResultType.NONE:
            return I1(0)
        if self.plan.shapes[site].nullable:
            return self.truth(self.load(site, Attr.PRESENT))
        return I1(1)

    def append_result(self, *words: ir.Value) -> ir.Value:
        first = self.reserve(RESULTS, len(words))
        for offset, word in enumerate(words):
            self.write(first, offset, word)
        return first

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

    def save(self, target: ir.Block, variables: tuple[Slot, ...]) -> None:
        frame = self.reserve(STACK, 3 + len(variables))
        self.write(frame, 0, self.get(POS), STACK)
        mark = self.input_mark() if is_encoder(self) else self.get(RESULTS, USED)
        self.write(frame, 1, mark, STACK)
        for j, var in enumerate(variables, 2):
            self.write(frame, j, self.b.load(self.locals[var]), STACK)
        self.write(frame, 2 + len(variables), I64(len(self.targets)), STACK)
        self.targets.append((target, variables))

    def edges(self, edges: tuple[Edge, ...], blocks: list[ir.Block]) -> None:
        b = self.b
        if not edges:
            b.branch(self.fail)
        for i, edge in enumerate(edges):
            last = i + 1 == len(edges)
            following = self.fail if last else self.block('next_edge')
            if edge.guard is not None:
                take = self.block('take')
                self.origin = edge.origin
                b.cbranch(self.condition(edge.guard), take, following)
                b.position_at_end(take)
            if not edge.commit and not last:
                self.checkpoints[b.block] = blocks[edge.target], following
            else:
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
        n = site.id
        if (
            isinstance(op, (SetOp, AdvanceOp))
            and op.wire is not None
            and op.wire.type is WireType.INTEGER
            and (op.wire.signed or not 1 <= op.wire.bits <= 63)
        ):
            raise NotImplementedError(f'unsupported LLVM format {op.wire!r}')
        if op.type is OpType.INPUT and is_encoder(self):
            self.bind_input(site)
        elif isinstance(op, AdvanceOp):
            if self.pending_end is None:
                width = self.width(op.wire, op.inputs)
                end = self.ensure_span(self.get(POS), width, op.wire)
            else:
                previous, end = self.pending_end
                assert previous == n
                self.pending_end = None
            self.set(POS, end)
        elif isinstance(op, SetOp):
            if op.wire is None:
                self.set_variable(op)
            else:
                self.assign(op)
        elif isinstance(op, InitOp):
            low, high = op.inputs
            low = self.expr(low)
            high = I64(-1) if high is None else self.expr(high)
            self.require(self.b.icmp_unsigned('<=', low, high))
            if is_encoder(self):
                low = high = self.prepare_items(n, low, high)
            elif n in self.outputs:
                self.store(n, self.append_result(I64(0)), Attr.RESULT)
            self.store(n, I64(0), Attr.INDEX)
            self.store(n, low, Attr.LOW)
            self.store(n, high, Attr.HIGH)
            self.store(n, I64(0), Attr.FIRST)
            self.store(n, I64(0), Attr.FIRST_PRESENT)
        elif op.type is OpType.APPEND:
            count = self.load(n, Attr.INDEX)
            item, = self.plan.results[n].parts
            with self.b.if_then(self.b.icmp_unsigned('==', count, I64(0))):
                self.store(n, self.load(item), Attr.FIRST)
                self.store(n, self.b.zext(self.present(item), I64), Attr.FIRST_PRESENT)
            self.store(n, self.b.add(count, I64(1)), Attr.INDEX)
        elif op.type is OpType.FINISH:
            count = self.load(n, Attr.INDEX)
            self.store(n, count)
            if n in self.outputs:
                self.write(self.load(n, Attr.RESULT), 0, count)
        elif op.type in (OpType.CALL, OpType.RESUME):
            self.child(site, op.type is OpType.RESUME)
        else:
            raise NotImplementedError(op.type)

    def set_variable(self, op: SetOp) -> None:
        target, source = op.inputs
        site, attr = target._args
        if attr is Attr.VALUE and is_var(source, Attr.VALUE):
            child = source._args[0]
            self.store(site, self.load(child))
            self.store(site, self.b.zext(self.present(child), I64), Attr.PRESENT)
            return
        number = self.expr(source)
        self.store(site, number, attr)
        if attr is Attr.BRANCH and site in self.outputs:
            self.append_result(number)

    def child(self, site: Site, resume: bool) -> None:
        b = self.b
        n = site.id
        if resume:
            floor = self.load(n, Attr.CHILD)
        else:
            floor = self.get(STACK, USED)
            self.store(n, floor, Attr.CHILD)
        start = b.add(self.base, self.load(n, Attr.START))
        arguments = [self.ctx, start, floor, I1(int(resume))]
        if is_encoder(self):
            arguments.append(NULL if resume else self.get_input(n))
        child = self.plan.child_index(site)
        for index in self.plan.arguments[child]:
            field = self.plan.fields[index].id
            arguments.extend((self.load(field), self.present(field)))
        target = self.compiler.layout.child(self.fn_root, child)
        status = b.call(self.compiler.scans[target], arguments)
        with b.if_then(b.icmp_signed('<', status, I32(0)), likely=False):
            b.ret(status)
        self.require(b.icmp_signed('>', status, I32(0)))
        self.store(n, I64(0))
        pending = b.icmp_unsigned('>', self.get(STACK, USED), floor)
        self.store(n, b.zext(pending, I64), Attr.PENDING)

    def truth(self, number: ir.Value) -> ir.Value:
        return self.b.icmp_unsigned('!=', number, I64(0))

    def condition(self, expr: int | Expr) -> ir.Value:
        number, present = self.operand(expr)
        return self.b.and_(present, self.truth(number))

    def operand(self, expr: int | Expr) -> tuple[ir.Value, ir.Value]:
        """A scalar plus its presence bit. Only a direct reference can be absent."""
        if not isinstance(expr, Expr):
            return self.expr(expr), I1(1)
        op, args = expr._op, expr._args
        if op == ExprOp.PARENT:
            return self.arguments[args[0]]
        if is_var(expr, Attr.VALUE):
            site = args[0]
            if not self.plan.shapes[site].scalar:
                raise NotImplementedError(f'noninteger reference {expr!r}')
            return self.load(site), self.present(site)
        if op == ExprOp.INDEX:
            ref, index = args
            if not is_var(ref, Attr.VALUE) or type(index) is not int or index != 0:
                raise NotImplementedError(f'unsupported LLVM expression: {expr!r}')
            owner = ref._args[0]
            result = self.plan.results[owner]
            if result.type is not ResultType.LIST or not self.plan.shapes[result.parts[0]].scalar:
                raise NotImplementedError(f'unsupported LLVM expression: {expr!r}')
            count = self.load(owner)
            with self.b.if_then(self.b.icmp_unsigned('==', count, I64(0)), likely=False):
                self.execution_error(IndexError, 'list index out of range')
            return self.load(owner, Attr.FIRST), self.truth(self.load(owner, Attr.FIRST_PRESENT))
        return self.expr(expr), I1(1)

    def bytes_equal(self, site: int, literal: bytes) -> ir.Value:
        """Compare just the candidate span, without boxing it or reading past it."""
        b = self.b
        size = I64(len(literal))
        fits = b.icmp_unsigned('==', self.load(site), size)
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
        start = b.lshr(b.add(self.base, self.load(site, Attr.START)), I64(3))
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

    def expr(self, expr: int | Expr) -> ir.Value:
        b = self.b
        if isinstance(expr, int) and 0 <= expr < 1 << 63:
            return I64(int(expr))
        if not isinstance(expr, Expr):
            raise NotImplementedError(f'unsupported LLVM expression: {expr!r}')
        op, args = expr._op, expr._args
        if op == ExprOp.COUNTOF:
            return self.load(args[0]._args[0])
        if op in (ExprOp.SIZEOF, ExprOp.BITSIZEOF):
            bits = b.sub(self.expr(args[1]), self.expr(args[0]))
            if op == ExprOp.BITSIZEOF:
                return bits
            self.require(b.icmp_unsigned('==', b.and_(bits, I64(7)), I64(0)))
            return b.lshr(bits, I64(3))
        if op in (ExprOp.INPUT_SIZE, ExprOp.INPUT_COUNT) and is_encoder(self):
            return self.input_length(op, args[0])
        if op == ExprOp.LITERAL:
            return self.expr(args[0])
        if op == ExprOp.INPUT_ABSENT and is_encoder(self):
            return b.zext(self.absent(self.get_input(args[0]._args[0])), I64)
        if op == ExprOp.ABSENT:
            return b.zext(b.not_(self.present(args[0]._args[0])), I64)
        if op == ExprOp.VAR and args[1] is not Attr.VALUE:
            return self.load(*args)
        if op in (ExprOp.VAR, ExprOp.PARENT, ExprOp.INDEX):
            number, present = self.operand(expr)
            with b.if_then(b.not_(present), likely=False):
                self.execution_error(TypeError, 'missing value in numeric expression')
            return number
        if op == ExprOp.POS:
            return b.sub(self.get(POS), self.base)
        if op == ExprOp.MEMBER:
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
        if is_var(ref, Attr.VALUE):
            candidate = self.plan.results[ref._args[0]]
        if (
            candidate is not None and candidate.type is ResultType.BYTES
            and op in (ExprOp.EQ, ExprOp.NE) and type(args[1]) is bytes
        ):
            equal = self.bytes_equal(ref._args[0], args[1])
            return b.zext(equal if op == ExprOp.EQ else b.not_(equal), I64)
        if (
            candidate is not None and candidate.type is ResultType.LIST
            and op in (ExprOp.EQ, ExprOp.NE)
            and isinstance(args[1], list) and not args[1]
        ):
            count = self.load(ref._args[0])
            return b.zext(b.icmp_unsigned(op, count, I64(0)), I64)
        if op in (ExprOp.AND, ExprOp.OR):
            left = self.condition(args[0])
            before = b.block
            rhs, join = self.block('rhs'), self.block(op + '_end')
            yes, no = (rhs, join) if op == ExprOp.AND else (join, rhs)
            b.cbranch(left, yes, no)
            b.position_at_end(rhs)
            second = b.zext(self.condition(args[1]), I64)
            after = b.block
            b.branch(join)
            b.position_at_end(join)
            result = b.phi(I64)
            result.add_incoming(I64(int(op == ExprOp.OR)), before)
            result.add_incoming(second, after)
            return result
        if op in (ExprOp.EQ, ExprOp.NE):
            left, left_present = self.operand(args[0])
            right, right_present = self.operand(args[1])
            same = b.icmp_unsigned('==', left_present, right_present)
            equal = b.and_(same, b.or_(b.not_(left_present), b.icmp_unsigned('==', left, right)))
            return b.zext(equal if op == ExprOp.EQ else b.not_(equal), I64)
        left = self.expr(args[0])
        right = self.expr(args[1])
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
            relative = b.sub(self.get(POS), self.base)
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
        assert wire is not None
        if offset._op == ExprOp.POS:
            start = self.get(POS)
        else:
            start = b.add(self.base, self.expr(offset))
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
        n = op.site.id
        _, source = op.inputs
        assert op.wire is not None
        if source._op == ExprOp.BUFFER:
            start, end = self.span(op, source)
            if op.wire.type is WireType.BYTES:
                number = self.b.lshr(self.b.sub(end, start), I64(3))
                if n in self.outputs:
                    self.append_result(self.b.lshr(start, I64(3)), number)
            else:
                number = transfer(self.b, self.get(DATA), start, end, op.wire)
                if n in self.outputs:
                    self.append_result(number)
        elif source._op == ExprOp.LITERAL and source._args[0] is None:
            number = I64(0)
        else:
            number = self.expr(source)
        self.store(n, number)
