"""Direction-independent constraints on successful candidates of a Struct."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType

from ..expr import COMPARISONS, Expr, ExprOp
from .domain import (
    LIMIT, Conflict, Interval, Measure, MeasureKey, Measurements, Result, ResultType, Shape,
    Solver, Variable, constant, number,
)
from .expressions import Attr, Ref, reference

type RepeatBounds = tuple[int | Expr, int | Expr | None]
type Extent = tuple[int | Expr] | RepeatBounds

_ORDERED = tuple(op for op in COMPARISONS if op != ExprOp.NE)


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
    widths: tuple[Interval, ...]
    # These bounds justify arithmetic safety before later checks have run.
    domains: Measurements
    constants: Measurements
    measured_by: Mapping[int, int]  # measured site -> earlier field index


@dataclass(frozen=True, slots=True, eq=False)
class Constraints:
    """No class, Node, default, or execution order is needed to solve this layout."""

    shapes: tuple[Shape, ...]
    results: tuple[Result, ...]
    field_sites: tuple[int, ...]
    children: tuple[Constraints, ...] = field(repr=False)
    extents: Mapping[int, Extent]  # bit width or (minimum count, maximum count)
    assignments: Mapping[int, int | Expr]
    checks: Mapping[int | None, tuple[tuple[str, Expr | int], ...]]
    _facts: Facts | None = field(default=None, init=False, repr=False)

    def solve(self, children: Mapping[int, Interval] | None = None) -> Facts:
        # Each child belongs to its own scope. Never substitute its expressions
        # into the caller. A caller-supplied summary is local to that query.
        if self._facts is None:
            stack = [self]
            while stack:
                current = stack[-1]
                pending = [child for child in current.children if child._facts is None]
                if pending:
                    stack.extend(pending)
                    continue
                stack.pop()
                if current._facts is None:
                    facts = _Relations(current).solve()
                    object.__setattr__(current, '_facts', facts)
        if children:
            return _Relations(self, children).solve()
        assert self._facts is not None
        return self._facts


class _Relations:
    """Build a transient solver from the bound rules shared by both directions."""

    def __init__(
        self,
        layout: Constraints,
        overrides: Mapping[int, Interval] | None = None,
    ) -> None:
        self.layout = layout
        self.solver = Solver()
        self.values: dict[int, Variable] = {}
        self.sizes: dict[int | None, Variable] = {}
        self.counts: dict[int, Variable] = {}
        self.positions = [Variable(constant(0))]
        self.domains: dict[MeasureKey, Measure] = {}
        self.constants: dict[MeasureKey, Measure] = {}
        self.measured_by: dict[int, int] = {}
        self.indices = {site: index for index, site in enumerate(layout.field_sites)}
        self.widths = [shape.width for shape in layout.shapes]
        self.lengths: dict[int, Variable] = {}
        self.summarize(overrides or {})

    def summarize(self, overrides: Mapping[int, Interval]) -> None:
        layout = self.layout
        for site in reversed(range(len(layout.results))):
            result = layout.results[site]
            shape = layout.shapes[site]
            width = shape.width
            domain = shape.unsigned
            if result.target is not None:
                child = layout.children[result.target].solve()
                if child.feasible:
                    width = overrides.get(result.target, child.size)
            elif result.parts:
                parts = result.parts
                if any(self.widths[p] != layout.shapes[p].width for p in parts):
                    if shape.count is not None:
                        width = self.widths[parts[0]] * shape.count
                    else:
                        width = Interval.union([self.widths[p] for p in parts])
                if domain is not None and any(
                    self.values[p].bounds != layout.shapes[p].unsigned
                    for p in parts
                ):
                    domain = Interval.union([self.values[p].bounds for p in parts])
            self.widths[site] = width
            self.sizes[site] = Variable(width)
            if domain is not None:
                self.values[site] = Variable(domain)
            if shape.unsigned is not None:
                self.domains['value', site] = Measure(shape.unsigned)
            if site in self.indices:
                index = self.indices[site]
                if domain is not None:
                    self.domains[Ref(index, Attr.VALUE)] = self.domains['value', site]
                self.domains[Ref(index, Attr.SIZE)] = Measure(
                    Interval(0, min(LIMIT - 1, shape.width.hi)), aligned=shape.aligned,
                )
                if shape.count is not None:
                    self.counts[site] = Variable(shape.count)
                    self.domains[Ref(index, Attr.COUNT)] = Measure(Interval(0, LIMIT - 1))
                elif result.type is ResultType.CHOICE:
                    self.domains[Ref(index, Attr.BRANCH)] = Measure(Interval(0, len(result.parts) - 1))
            elif not shape.nullable and (site in layout.checks or site in layout.assignments):
                # Solve an optional branch or item in isolation. No outer
                # variable is reachable and a conflict cannot reject its siblings.
                local = Solver()
                self.constrain(site, local)
                try:
                    local.solve()
                except Conflict:
                    if domain is not None:
                        self.values[site] = Variable(domain)
                else:
                    self.widths[site] = self.sizes[site].bounds

    def build(self) -> None:
        for site in self.layout.field_sites:
            self.positions.append(self.solver.add(self.positions[-1], self.sizes[site]))
        self.sizes[None] = self.positions[-1]
        for site in self.layout.field_sites:
            if site in self.layout.extents:
                extent = self.layout.extents[site]
                if len(extent) == 2:
                    self.repeat(site, extent)
                else:
                    operand = self.term(extent[0], site, self.solver)
                    if operand is not None:
                        self.solver.equal(self.sizes[site], operand)
            if not self.layout.shapes[site].nullable:
                self.constrain(site, self.solver)
        self.constrain(None, self.solver)

    def constrain(self, site: int | None, solver: Solver) -> None:
        value = self.values.get(site) if site is not None else None
        if site is not None and value is not None and site in self.layout.assignments:
            source = self.layout.assignments[site]
            term = self.term(source, site, solver)
            if term is not None:
                solver.equal(value, term)
                if solver is self.solver:
                    self.assignment(site, source)
        for kind, expr in self.layout.checks.get(site, ()):
            if kind != 'match':
                limit = self.term(expr, site, solver)
                if limit is not None:
                    bits = solver.multiply(limit, Variable(constant(8)))
                    size = self.sizes[site]
                    if kind == 'min_len':
                        solver.le(bits, size)
                    else:
                        solver.le(size, bits)
            elif isinstance(expr, Expr) and expr._op in _ORDERED:
                left, right = expr._args
                a, b = (self.term(arg, site, solver) for arg in (left, right))
                if a is not None and b is not None:
                    self.compare(solver, expr._op, a, b)
                    if (
                        site is not None
                        and solver is self.solver
                        and expr._op == ExprOp.EQ
                        and a is value
                    ):
                        self.record_constant(site, right)

    def record_constant(self, site: int, source: object) -> None:
        # Only a direct check on this field dominates subsequent layouts.
        if type(source) is int and 0 <= source < LIMIT:
            self.constants[Ref(self.indices[site], Attr.VALUE)] = number(source)

    def assignment(self, site: int, source: int | Expr) -> None:
        self.record_constant(site, source)
        if isinstance(source, Expr) and source._op == ExprOp.SIZEOF:
            ref = reference(source)
            assert ref is not None
            target = ref.index
            owner = self.indices[site]
            if owner < target:
                self.measured_by.setdefault(self.layout.field_sites[target], owner)

    def repeat(self, site: int, bounds: RepeatBounds) -> None:
        solver = self.solver
        count, size = self.counts[site], self.sizes[site]
        low, high = (self.term(arg, site, solver) for arg in bounds)
        if low is not None:
            solver.le(low, count)
        if high is not None:
            solver.le(count, high)
        width = self.widths[self.layout.results[site].parts[0]]
        if width.exact is not None:
            solver.equal(size, solver.multiply(count, Variable(width)))
        else:
            solver.le(solver.multiply(count, Variable(constant(width.lo))), size)
            if isinstance(width.hi, int):
                solver.le(size, solver.multiply(count, Variable(constant(width.hi))))

    def term(self, expr: object, current: int | None, solver: Solver) -> Variable | None:
        if type(expr) is int and expr >= 0:
            return Variable(constant(expr))
        if not isinstance(expr, Expr):
            return None
        op, args = expr._op, expr._args
        if op == ExprOp.LITERAL:
            return self.term(args[0], current, solver)
        ref = reference(expr)
        if ref is not None:
            if solver is not self.solver:
                return None
            site = self.layout.field_sites[ref.index]
            if ref.attr is Attr.VALUE:
                return self.values.get(site)
            if ref.attr is Attr.COUNT:
                return self.counts.get(site)
            if ref.attr is Attr.SIZE:
                if op == ExprOp.BITSIZEOF:
                    return self.sizes[site]
                # A mandatory sizeof can only succeed on a whole-byte span.
                # Keep this constraint out of the substitution formulas.
                if site not in self.lengths:
                    length = self.lengths[site] = Variable(Interval())
                    bits = solver.multiply(length, Variable(constant(8)))
                    solver.equal(self.sizes[site], bits)
                return self.lengths[site]
            return None
        if op == ExprOp.VALUE and current is not None:
            return self.values.get(current)
        if op in (ExprOp.ADD, ExprOp.MUL):
            a, b = (self.term(arg, current, solver) for arg in args)
            if a is not None and b is not None:
                return solver.add(a, b) if op == ExprOp.ADD else solver.multiply(a, b)
        return None

    @staticmethod
    def compare(solver: Solver, op: ExprOp, a: Variable, b: Variable) -> None:
        if op == ExprOp.EQ:
            solver.equal(a, b)
        else:
            if op in (ExprOp.GT, ExprOp.GE):
                a, b = b, a
            solver.le(a, b, int(op in (ExprOp.LT, ExprOp.GT)))

    def solve(self) -> Facts:
        fields = []
        total = Interval()
        try:
            self.build()
            self.solver.solve()
        except Conflict:
            feasible = False
        else:
            feasible = True
            total = self.positions[-1].bounds
            for index, site in enumerate(self.layout.field_sites):
                item = FieldFacts(
                    self.values[site].bounds if site in self.values else None,
                    self.sizes[site].bounds,
                    self.positions[index].bounds,
                    self.positions[index + 1].bounds,
                    self.counts[site].bounds if site in self.counts else None,
                )
                fields.append(item)
        return Facts(
            tuple(fields), total, feasible, tuple(self.widths),
            MappingProxyType(self.domains), MappingProxyType(self.constants),
            MappingProxyType(self.measured_by),
        )
