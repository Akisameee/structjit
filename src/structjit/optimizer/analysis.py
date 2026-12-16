"""Facts about successful paths. Never treat a future check as an established fact."""

from dataclasses import dataclass
from math import inf

from ..dependencies import Attr, reference
from ..expr import Expr
from ..ir import Graph, OpType, ResultType, WireType
from .domain import Conflict, Interval, Solver, Variable, constant


@dataclass(frozen=True, slots=True)
class FieldFacts:
    value: Interval | None
    size: Interval
    start: Interval
    end: Interval
    count: Interval | None


@dataclass(frozen=True, slots=True)
class Facts:
    fields: tuple[FieldFacts, ...]
    size: Interval
    feasible: bool


class Index:
    """Recover active sites from the IR, including joins, calls and loop backedges."""

    def __init__(self, plan):
        self.plan = plan
        self.ops = {}
        parents = {}
        for parent, result in enumerate(plan.results):
            for child in result.parts:
                parents[child] = parent
        self.guards = []
        self.conditions = {}
        self.assignments = {}
        self.entries = {}
        self.leaves = {}
        self.inits = {}
        incoming = {plan.entry: None}
        pending = [plan.entry]
        while pending:
            number = pending.pop()
            block = plan.blocks[number]
            active = incoming[number]
            for offset, op in enumerate(block.ops):
                if op.type is OpType.ENTER:
                    active = op.site.id
                    self.entries[active] = op.site
                elif op.type is OpType.LEAVE:
                    self.leaves[active] = (number, offset)
                    active = parents.get(active)
                elif op.type in (OpType.ADVANCE, OpType.INIT):
                    self.ops[active] = op
                    if op.type is OpType.INIT:
                        self.inits[active] = (number, offset)
                elif op.type is OpType.SET and op.inputs[1]._op == 'assigned':
                    self.assignments.setdefault(active, []).append(op)
            for edge in block.edges:
                if edge.guard is not None:
                    self.conditions.setdefault(active, []).append(edge.guard)
                if len(block.edges) == 1 and edge.guard is not None:
                    self.guards.append((active, edge.guard))
                if edge.target not in incoming:
                    incoming[edge.target] = active
                    pending.append(edge.target)

    def widths(self, children):
        # One element can take a different branch on every iteration.
        widths = {}
        for i in reversed(range(len(self.plan.results))):
            result = self.plan.results[i]
            op = self.ops.get(i)
            size = Interval()
            if result.type is ResultType.CHOICE:
                parts = [widths[p] for p in result.parts]
                size = Interval(min(p.lo for p in parts), max(p.hi for p in parts))
            elif result.type is ResultType.STRUCT:
                size = children.get(result.target, Interval())
            elif result.type is ResultType.LIST:
                low, high = op.inputs
                count = Interval(low if type(low) is int else 0, high if type(high) is int else inf)
                size = widths[result.parts[0]] * count
            elif result.type is ResultType.NONE:
                size = constant(0)
            elif op.wire.type is WireType.INTEGER:
                size = constant(op.wire.bits)
            elif type(op.inputs[0]) is int:
                n = op.inputs[0]
                if op.wire.type is WireType.ALIGN:
                    size = Interval(0, 8 * n - 1)
                else:
                    size = constant(n * 8 if op.wire.type is WireType.BYTES else n)
            widths[i] = size
        return widths

    def byte_widths(self, widths):
        """A range with aligned endpoints can still contain partial bytes."""
        aligned = set()
        for i in reversed(range(len(self.plan.results))):
            result = self.plan.results[i]
            size = widths[i].exact
            if (
                (size is not None and size % 8 == 0)
                or result.type is ResultType.BYTES
                or (result.parts and all(part in aligned for part in result.parts))
            ):
                aligned.add(i)
        return aligned


def unsigned_range(op):
    if op is not None and op.wire and op.wire.type is WireType.INTEGER:
        if not op.wire.signed and op.wire.bits <= 63:
            return Interval(0, (1 << op.wire.bits) - 1)
    return None


class Relations:
    def __init__(self, index, widths):
        self.index = index
        self.widths = widths
        self.aligned = index.byte_widths(widths)
        self.solver = Solver()
        self.values = {}
        self.sizes = {}
        self.counts = {}
        self.positions = [Variable(constant(0))]
        for site in index.plan.fields:
            i = site.id
            size = Variable(widths[i])
            self.sizes[i] = size
            self.positions.append(self.solver.add(self.positions[-1], size))
            op = index.ops.get(i)
            domain = unsigned_range(op)
            if domain is not None:
                self.values[i] = Variable(domain)
            if op and op.type is OpType.INIT:
                self.repeat(i, op.inputs, size)
            elif op and op.inputs and op.wire.type in (WireType.BYTES, WireType.PADDING):
                operand = self.term(op.inputs[0])
                if operand is not None:
                    if op.wire.type is WireType.BYTES:
                        operand = self.solver.multiply(operand, Variable(constant(8)))
                    self.solver.equal(size, operand)
        self.sizes[None] = self.positions[-1]

    def repeat(self, i, bounds, size):
        solver = self.solver
        count = self.counts[i] = Variable(Interval())
        low, high = map(self.term, bounds)
        if low is not None:
            solver.le(low, count)
        if high is not None:
            solver.le(count, high)
        item = self.index.plan.results[i].parts[0]
        width = self.widths[item]
        if width.exact is not None:
            solver.equal(size, solver.multiply(count, Variable(width)))
        else:
            # Do not introduce a single integer "average item width".
            solver.le(solver.multiply(count, Variable(constant(width.lo))), size)
            if width.hi < inf:
                solver.le(size, solver.multiply(count, Variable(constant(width.hi))))

    def term(self, expr, current=None):
        if type(expr) is int and expr >= 0:
            return Variable(constant(expr))
        if not isinstance(expr, Expr):
            return None
        op, args = expr._op, expr._args
        ref = reference(expr)
        if ref is not None:
            i = self.index.plan.fields[ref.index].id
            if ref.attr is Attr.VALUE:
                return self.values.get(i)
            if ref.attr is Attr.COUNT:
                return self.counts.get(i)
            if ref.attr is Attr.SIZE and i in self.sizes:
                if op == 'bitsizeof':
                    return self.sizes[i]
                if i in self.aligned:
                    length = Variable(Interval())
                    bits = self.solver.multiply(length, Variable(constant(8)))
                    self.solver.equal(self.sizes[i], bits)
                    return length
            return None
        if op == 'value' and args and args[0] == current:
            return self.values.get(current)
        if op in ('+', '*'):
            a, b = (self.term(arg, current) for arg in args)
            if a is not None and b is not None:
                return self.solver.add(a, b) if op == '+' else self.solver.multiply(a, b)
        return None

    def check(self, site, guard):
        if site not in self.sizes:
            # Constraints on an alternative or an item do not necessarily run.
            return
        op, args = guard._op, guard._args
        if op in ('min_len', 'max_len'):
            limit = self.term(args[1], site)
            if limit is not None:
                bits = self.solver.multiply(limit, Variable(constant(8)))
                if op == 'min_len':
                    self.solver.le(bits, self.sizes[site])
                else:
                    self.solver.le(self.sizes[site], bits)
        elif op in ('<', '<=', '==', '>=', '>'):
            a, b = (self.term(arg, site) for arg in args)
            if a is None or b is None:
                return
            if op == '==':
                self.solver.equal(a, b)
            else:
                if op in ('>', '>='):
                    a, b = b, a
                self.solver.le(a, b, int(op in ('<', '>')))

    def solve(self):
        try:
            for site, guard in self.index.guards:
                self.check(site, guard)
            self.solver.solve()
        except Conflict:
            return Facts((), Interval(), False)
        fields = []
        for site in self.index.plan.fields:
            i = site.id
            fields.append(FieldFacts(
                self.values[i].bounds if i in self.values else None,
                self.sizes[i].bounds,
                self.positions[site.index].bounds,
                self.positions[site.index + 1].bounds,
                self.counts[i].bounds if i in self.counts else None,
            ))
        return Facts(tuple(fields), self.positions[-1].bounds, True)


def analyze(plan: Graph, *, children=None) -> Facts:
    index = Index(plan)
    return Relations(index, index.widths(children or {})).solve()
