"""Structural facts for one Struct, before search instructions are scheduled.

A shape describes *successful* candidates. A known shape never removes a check
on the input. Only bounded, context-independent formulas can be evaluated early.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from types import MappingProxyType
from typing import cast

from ..expr import MISSING, Attr, Expr, ExprOp, structural_key
from ..nodes import (
    AlignNode,
    Assert,
    BytesNode,
    ChoiceNode,
    EmptyNode,
    IntegerNode,
    Node,
    PaddingNode,
    RepeatNode,
    StructNode,
    StructRefNode,
)
from .constraints import Constraints, Extent
from .domain import (
    LIMIT, UNKNOWN, Interval, Measure, MeasureKey, Result, ResultType, Shape, combine, constant,
    measure, number, unsigned,
)
from .expressions import ExprScope, Ref, references

_EMPTY = Result(ResultType.NONE)


@dataclass(frozen=True, slots=True)
class ExprInfo:
    expr: Expr
    refs: tuple[Ref, ...]
    context: frozenset[ExprOp]
    measure: Measure

    def simplified(self, owner: int) -> Expr:
        operand = self.measure.formula
        if operand is None or self.measure.bounds.hi >= LIMIT:
            return self.expr
        if isinstance(operand, int):
            return Expr(ExprOp.LITERAL, (operand,))
        if any(ref.index == owner for ref in references(operand)):
            return self.expr
        return operand


@dataclass(frozen=True, slots=True)
class StructAnalysis:
    names: tuple[str | None, ...]
    parent_fields: tuple[str, ...]
    children: tuple[StructNode, ...]
    arguments: tuple[tuple[int, ...], ...]
    expressions: MappingProxyType[int, ExprInfo]
    constraints: Constraints
    size: Measure

    @property
    def shapes(self) -> tuple[Shape, ...]:
        return self.constraints.shapes

    def info(self, expr: Expr) -> ExprInfo:
        # Declaration objects remain alive for the lifetime of the class.
        return self.expressions[id(expr)]

    def scalar(self, index: int) -> bool:
        return self.shapes[self.constraints.field_sites[index]].scalar

    def field(self, index: int) -> Expr:
        return Expr(ExprOp.FIELD, (index, self.names[index]))

    def result_type(self, index: int) -> ResultType:
        return self.constraints.results[self.constraints.field_sites[index]].type


def analyze_struct(root: StructNode) -> StructAnalysis:
    """Only direct child summaries survive. Deep chains need no Python recursion."""
    if root._analysis is not None:
        return root._analysis
    stack: list[tuple[StructNode, _Layout | None]] = [(root, None)]
    while stack:
        cls, scope = stack.pop()
        if cls._analysis is not None:
            continue
        if scope is None:
            scope = _Layout(cls)
            stack.append((cls, scope))
            stack.extend((child, None) for child in scope.child_ids if child._analysis is None)
        else:
            cls._analysis = scope.build()
    assert root._analysis is not None
    return root._analysis


class _Layout:
    def __init__(self, root: StructNode) -> None:
        self.scope = ExprScope(root)
        self.facts: dict[MeasureKey, Measure] = {}
        self.results: list[Result] = []
        self.extents: dict[int, Extent] = {}
        self.assignments: dict[int, int | Expr] = {}
        self.checks: dict[int | None, list[tuple[str, int | Expr]]] = {}
        self.child_ids: dict[StructNode, int] = {}
        self.field_sites: list[int] = []
        for field in root.fields:
            index = len(self.field_sites)
            if isinstance(field, Assert):
                self.check(field, index, None)
            else:
                self.field_sites.append(self.visit(field.node, index))
        for bound in root._bounds:
            self.check(bound, len(self.scope.fields), None, candidate=root)

    def check(
        self,
        check: Assert,
        index: int,
        site: int | None,
        depth: int = 0,
        candidate: Node | None = None,
    ) -> None:
        use = 'match' if check.kind == 'match' else 'bound'
        expr = self.scope.register(check.expr, index, use, depth, candidate)
        self.checks.setdefault(site, []).append((check.kind, expr))

    def visit(self, node: Node, index: int, depth: int = 0) -> int:
        site = len(self.results)
        self.results.append(_EMPTY)
        if isinstance(node, IntegerNode) and node.assign is not MISSING:
            self.assignments[site] = self.scope.register(node.assign, index, 'assign', depth)
        for check in node.assertions:
            self.check(check, index, site, depth, node)

        def dimension(expr: int | Expr | None):
            return self.scope.register(expr, index, 'layout', depth)

        if isinstance(node, ChoiceNode):
            parts = []
            for guard, child in node.branches:
                self.scope.register(guard, index, 'guard', depth)
                parts.append(self.visit(child, index, depth))
            result = Result(ResultType.CHOICE, tuple(parts))
        elif isinstance(node, RepeatNode):
            low = dimension(node.minimum)
            high = low if node.minimum is node.maximum else dimension(node.maximum)
            self.extents[site] = (low, high)
            item = self.visit(node.node, index, depth + 1)
            result = Result(ResultType.LIST, (item,))
        elif isinstance(node, (StructNode, StructRefNode)):
            child = node.target if isinstance(node, StructRefNode) else node
            target = self.child_ids.setdefault(child, len(self.child_ids))
            result = Result(ResultType.STRUCT, target=target)
        elif isinstance(node, BytesNode):
            self.extents[site] = (dimension(node.length) * 8,)
            result = Result(ResultType.BYTES)
        elif isinstance(node, EmptyNode):
            result = _EMPTY
        else:
            if isinstance(node, PaddingNode):
                self.extents[site] = (dimension(node.bits),)
            elif isinstance(node, AlignNode):
                dimension(node.unit)
            result = Result(ResultType.INTEGER)
        self.results[site] = result
        return site

    def child_arguments(self, child: StructAnalysis) -> tuple[int, ...]:
        indices = []
        for name in child.parent_fields:
            index = self.scope.indices.get(name)
            if index is None:
                raise NameError(f'{self.scope.root.__name__}: unknown field parent.{name}')
            if not self.shapes[self.field_sites[index]].scalar:
                raise TypeError(f'{self.scope.root.__name__}: parent.{name} must be an integer field')
            indices.append(index)
        return tuple(indices)

    def build(self) -> StructAnalysis:
        self.summaries = tuple(analyze_struct(child) for child in self.child_ids)
        self._propagate_formulas()
        expressions = {
            key: ExprInfo(expr, refs, context, measure(expr, self.facts))
            for key, (expr, refs, context, _) in self.scope.bound.items()
        }
        sizes = tuple(self.facts[Ref(i, Attr.SIZE)] for i in range(len(self.scope.fields)))
        total = sum((size.bounds for size in sizes), constant(0))
        fixed = total.exact if all(size.literal is not None for size in sizes) else None
        constraints = Constraints(
            tuple(self.shapes), tuple(self.results), tuple(self.field_sites),
            tuple(child.constraints for child in self.summaries),
            MappingProxyType(self.extents), MappingProxyType(self.assignments),
            MappingProxyType({site: tuple(checks) for site, checks in self.checks.items()}),
        )
        return StructAnalysis(
            tuple(field.name for field in self.scope.fields), tuple(self.scope.parent_fields),
            tuple(self.child_ids), tuple(self.child_arguments(child) for child in self.summaries),
            MappingProxyType(expressions), constraints, Measure(total, fixed),
        )

    def count(self, site: int) -> Measure:
        bounds = self.extents[site]
        assert len(bounds) == 2
        minimum, maximum = bounds
        low = measure(minimum, self.facts)
        if minimum is maximum or structural_key(minimum) == structural_key(maximum):
            return low
        high = measure(maximum, self.facts)
        return Measure(Interval(low.bounds.lo, high.bounds.hi))

    def width(
        self,
        node: Node,
        site: int,
        start: int | None = None,
        count: Measure | None = None,
    ) -> Measure:
        result = self.results[site]
        domain = None
        aligned = False
        scalar = result.type in (ResultType.INTEGER, ResultType.NONE)
        nullable = result.type is ResultType.NONE
        if isinstance(node, IntegerNode):
            width = number(node.bits)
            domain = unsigned(node.bits, node.signed)
        elif result.type is ResultType.NONE:
            width = number(0)
        elif isinstance(node, (PaddingNode, BytesNode)):
            width = measure(self.extents[site][0], self.facts)
            aligned = result.type is ResultType.BYTES
        elif isinstance(node, AlignNode):
            unit = measure(self.scope.resolve(node.unit), self.facts).literal
            width = UNKNOWN
            if unit:
                bits = unit * 8
                width = number(-start % bits) if start is not None else Measure(Interval(0, bits - 1))
        elif isinstance(node, RepeatNode):
            count = count if count is not None else self.count(site)
            item, = result.parts
            width = combine(ExprOp.MUL, self.width(node.node, item), count)
            aligned = self.shapes[item].aligned
        elif isinstance(node, ChoiceNode):
            parts = [
                self.width(branch, child, start)
                for (_, branch), child in zip(node.branches, result.parts, strict=True)
            ]
            shapes = [self.shapes[child] for child in result.parts]
            aligned = all(shape.aligned for shape in shapes)
            scalar = all(shape.scalar for shape in shapes)
            nullable = any(shape.nullable for shape in shapes)
            ranges = [shape.unsigned for shape in shapes if shape.unsigned is not None]
            if len(ranges) == len(shapes):
                domain = Interval.union(ranges)
            width = Measure.union(parts)
        elif result.target is not None:
            width = self.summaries[result.target].size
        else:
            raise NotImplementedError(f'cannot lower {type(node).__name__}')
        self.shapes[site] = Shape(
            width.bounds, aligned or (width.exact is not None and width.exact % 8 == 0),
            scalar, nullable, domain, count.bounds if count is not None else None,
        )
        return width

    def _propagate_formulas(self) -> None:
        fields = self.scope.fields
        users = self.scope.users
        # Each visit fills its reserved site after visiting all children.
        self.shapes = cast(list[Shape], [None] * len(self.results))
        for index, field in enumerate(fields):
            node = field.node
            if isinstance(node, IntegerNode) and not node.signed:
                ref = Ref(index, Attr.VALUE)
                if type(node.assign) is int and 0 <= node.assign < 1 << min(node.bits, 63):
                    self.facts[ref] = number(node.assign)
                elif node.assign is MISSING and (domain := unsigned(node.bits, node.signed)):
                    operand = Expr(ExprOp.FIELD, (index, field.name))
                    self.facts[ref] = Measure(domain, operand)

        # Only constant values flow through assignments. Symbolic field reads
        # remain leaves, so repeated x + x does not expand a chain exponentially.
        work = deque(range(len(fields)))
        pending = set(work)
        # Only the prefix with safe constant widths has known start positions.
        starts = [0]

        def schedule(index: int) -> None:
            if index not in pending:
                work.append(index)
                pending.add(index)

        def publish(ref: Ref, fact: Measure) -> None:
            old = self.facts.get(ref)
            if old is not None and (old.literal is not None or fact.literal is None):
                return
            self.facts[ref] = fact
            if fact.literal is not None:
                for index in users.get(ref, ()):
                    schedule(index)

        while work:
            index = work.popleft()
            pending.remove(index)
            site = self.field_sites[index]
            node = fields[index].node
            source = self.assignments.get(site)
            if isinstance(node, IntegerNode) and not node.signed and isinstance(source, Expr):
                value = measure(source, self.facts)
                if value.literal is not None and value.literal < 1 << min(node.bits, 63):
                    publish(Ref(index, Attr.VALUE), value)
            count = self.count(site) if isinstance(node, RepeatNode) else None
            if count is not None:
                publish(Ref(index, Attr.COUNT), count)
            start = starts[index] if index < len(starts) else None
            width = self.width(node, site, start, count)
            publish(Ref(index, Attr.SIZE), width)
            if index == len(starts) - 1 and width.literal is not None:
                starts.append(starts[-1] + width.literal)
                if index + 1 < len(fields):
                    schedule(index + 1)
