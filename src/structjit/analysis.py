"""Structural facts for one Struct, before search instructions are scheduled.

A shape describes *successful* candidates. A known shape never removes a check
on the input. Only bounded, context-independent formulas can be evaluated early.
"""

from collections import defaultdict, deque
from dataclasses import dataclass, replace
from types import MappingProxyType

from .constraints import Constraints
from .dependencies import Attr, Ref, references
from .domain import (
    LIMIT, UNKNOWN, Interval, Measure, Shape, combine, constant, measure, number, unsigned,
)
from .expr import FIELD_REFS, MISSING, Expr, ExprOp, rewrite, structural_key, walk
from .inference import ExprType, ExprTypes, candidate_type
from .ir import Result, ResultType
from .nodes import (
    AlignNode,
    Assert,
    BytesNode,
    ChoiceNode,
    EmptyNode,
    IntegerNode,
    PaddingNode,
    RepeatNode,
    StructNode,
    StructRefNode,
)


def _union(parts):
    bounds = Interval.union([part.bounds for part in parts])
    first = parts[0].formula
    if first is not None:
        key = structural_key(first)
        if all(structural_key(p.formula) == key for p in parts[1:]):
            return Measure(bounds, first, parts[0].operands)
    return Measure(bounds)


def _child(node):
    return node.target if isinstance(node, StructRefNode) else node


_SCALAR_TYPES = (ExprType.INT, ExprType.NONE, ExprType.INT | ExprType.NONE)
_INTEGER_TYPES = ExprType.INT | ExprType.UNKNOWN


@dataclass(frozen=True, slots=True)
class ExprInfo:
    expr: Expr
    type: ExprType
    refs: tuple[Ref, ...]
    context: frozenset[ExprOp]
    measure: Measure = UNKNOWN

    def simplified(self, owner):
        operand = self.measure.formula
        if operand is None or self.measure.bounds.hi >= LIMIT:
            return self.expr
        if type(operand) is int:
            return Expr(ExprOp.LITERAL, (operand,))
        if any(ref.index == owner for ref in references(operand)):
            return self.expr
        return operand


@dataclass(frozen=True, slots=True)
class StructAnalysis:
    fields: tuple
    children: tuple[type, ...]
    indices: MappingProxyType
    expressions: MappingProxyType
    constraints: Constraints
    sizes: tuple[Measure, ...]
    size: Interval
    fixed_bits: int | None

    @property
    def shapes(self):
        return self.constraints.shapes

    def info(self, expr, site=-1):
        # Declaration objects remain alive for the lifetime of the class.
        return self.expressions[site, id(expr)]

    def scalar(self, index):
        return self.shapes[self.constraints.field_sites[index]].scalar

    def field(self, name):
        return Expr(ExprOp.FIELD, (self.indices[name], name))


def analyze_struct(root):
    """Only direct child summaries survive. Deep chains need no Python recursion."""
    stack = [(root, None)]
    while stack:
        cls, scope = stack.pop()
        if cls._analysis is not None:
            continue
        if scope is None:
            scope = _Scope(cls)
            stack.append((cls, scope))
            stack.extend((child, None) for child in scope.children if child._analysis is None)
        else:
            cls._analysis = scope.build()
    return root._analysis


class _Scope:
    def __init__(self, root):
        self.root = root
        self.types = ExprTypes(root)
        self.fields = tuple(f for f in root.fields if not isinstance(f, Assert))
        self.indices = {
            f.name: i
            for i, f in enumerate(self.fields)
            if f.name is not None
        }
        self.facts = {}
        self.expressions = {}
        self.bound = {}
        self.users = defaultdict(set)
        self.results = []
        self.extents = {}
        self.assignments = {}
        self.checks = []
        self.children = {}
        self.field_sites = []
        for field in root.fields:
            index = len(self.field_sites)
            if isinstance(field, Assert):
                self.check(field, index, None)
            else:
                self.field_sites.append(self.visit(field.node, index))
        for bound in root._bounds:
            self.check(bound, len(self.fields), None, candidate=root)

    def bind(self, term):
        op, args = term._op, term._args
        if op in FIELD_REFS or (op == ExprOp.MEMBER and args[0]._op == ExprOp.THIS):
            name = args[0]._args[1] if op in FIELD_REFS else args[1]
            if name not in self.indices:
                raise NameError(f'{self.root.__name__}: unknown field this.{name}')
            index = self.indices[name]
            node = self.fields[index].node
            if op == ExprOp.COUNTOF and not isinstance(node, RepeatNode):
                raise TypeError(f'countof requires a repeated field, got this.{name}')
            if op == ExprOp.BRANCHOF and not isinstance(node, ChoiceNode):
                raise TypeError(f'branchof requires a choice field, got this.{name}')
            field = Expr(ExprOp.FIELD, (index, name))
            return field if op == ExprOp.MEMBER else Expr(op, (field,))
        if op == ExprOp.THIS:
            raise NameError('this requires a field name')

    def register(self, expr, index, site, use, depth=0, candidate=None):
        if not isinstance(expr, Expr):
            return expr
        if id(expr) not in self.bound:
            self.bound[id(expr)] = rewrite(expr, self.bind)
        bound = self.bound[id(expr)]
        refs = references(bound)
        context = set()
        for term in walk(bound):
            if term._op == ExprOp.MEMBER:
                self.types.validate_member(term, candidate)
            elif term._op in (ExprOp.INDEX_VAR, ExprOp.VALUE, ExprOp.POS):
                context.add(term._op)
        if use == 'assign' and context.intersection((ExprOp.VALUE, ExprOp.POS)):
            raise ValueError('assignment cannot depend on value or pos')
        if ExprOp.VALUE in context and candidate is None:
            raise NameError('value is only available with a current candidate')
        if ExprOp.INDEX_VAR in context and not depth:
            raise NameError('i is only available inside a Repeat item')
        for ref in refs:
            if use not in ('assign', 'match') and ref.index >= index:
                name = self.fields[ref.index].name
                raise NameError(f'{self.root.__name__}: this.{name} is not available here')
            if use in ('assign', 'layout'):
                self.users[ref].add(index)
        kind = self.types.infer(bound, candidate)
        if use in ('layout', 'assign', 'bound') and not kind & _INTEGER_TYPES:
            raise TypeError(
                f'{self.root.__name__}: {expr!r} must yield an integer, got {kind.name.lower()}'
            )
        self.expressions[site, id(expr)] = ExprInfo(bound, kind, refs, frozenset(context))
        return bound

    def check(self, check, index, site, depth=0, candidate=None):
        use = 'match' if check.kind == 'match' else 'bound'
        expr = self.register(check.expr, index, -1 if site is None else site, use, depth, candidate)
        self.checks.append((site, check.kind, expr))

    def visit(self, node, index, depth=0):
        site = len(self.results)
        self.results.append(None)
        if isinstance(node, IntegerNode) and node.assign is not MISSING:
            self.assignments[site] = self.register(node.assign, index, site, 'assign', depth)
        for check in node.assertions:
            self.check(check, index, site, depth, node)

        def dimension(expr):
            return self.register(expr, index, site, 'layout', depth)

        if isinstance(node, ChoiceNode):
            parts = []
            for guard, child in node.branches:
                self.register(guard, index, site, 'guard', depth)
                parts.append(self.visit(child, index, depth))
            result = Result(ResultType.CHOICE, tuple(parts))
        elif isinstance(node, RepeatNode):
            low = dimension(node.minimum)
            high = low if node.minimum is node.maximum else dimension(node.maximum)
            self.extents[site] = (low, high)
            item = self.visit(node.node, index, depth + 1)
            result = Result(ResultType.LIST, (item,))
        elif isinstance(node, (StructNode, StructRefNode)):
            target = self.children.setdefault(_child(node), len(self.children))
            result = Result(ResultType.STRUCT, target=target)
        elif isinstance(node, BytesNode):
            self.extents[site] = (dimension(node.length) * 8,)
            result = Result(ResultType.BYTES)
        elif isinstance(node, EmptyNode):
            result = Result(ResultType.NONE)
        else:
            if isinstance(node, PaddingNode):
                self.extents[site] = (dimension(node.bits),)
            elif isinstance(node, AlignNode):
                dimension(node.unit)
            result = Result(ResultType.INTEGER)
        self.results[site] = result
        return site

    def build(self):
        self._propagate_formulas()
        expressions = {
            key: replace(info, measure=self.term(info.expr))
            for key, info in self.expressions.items()
        }
        sizes = tuple(self.facts[Ref(i, Attr.SIZE)] for i in range(len(self.fields)))
        total = sum((size.bounds for size in sizes), constant(0))
        fixed = total.exact if all(size.literal is not None for size in sizes) else None
        constraints = Constraints(
            tuple(self.shapes), tuple(self.results), tuple(self.field_sites),
            tuple(child._analysis.constraints for child in self.children),
            MappingProxyType(self.extents), MappingProxyType(self.assignments), tuple(self.checks),
        )
        return StructAnalysis(
            self.fields, tuple(self.children),
            MappingProxyType(self.indices), MappingProxyType(expressions),
            constraints, sizes, total, fixed,
        )

    def term(self, expr):
        return measure(expr, self.facts)

    def count(self, site):
        minimum, maximum = self.extents[site]
        low = self.term(minimum)
        if minimum is maximum or structural_key(minimum) == structural_key(maximum):
            return low
        high = self.term(maximum)
        return Measure(Interval(low.bounds.lo, high.bounds.hi))

    def width(self, node, site, start=None):
        result = self.results[site]
        domain = count = None
        aligned = False
        if isinstance(node, IntegerNode):
            width = number(node.bits)
            domain = unsigned(node.bits, node.signed)
        elif isinstance(node, EmptyNode):
            width = number(0)
        elif isinstance(node, PaddingNode):
            width = self.term(self.extents[site][0])
        elif isinstance(node, AlignNode):
            unit = self.term(self.bound.get(id(node.unit), node.unit)).literal
            width = UNKNOWN
            if unit:
                bits = unit * 8
                width = number(-start % bits) if start is not None else Measure(Interval(0, bits - 1))
        elif isinstance(node, BytesNode):
            width = self.term(self.extents[site][0])
            aligned = True
        elif isinstance(node, RepeatNode):
            count = self.count(site)
            item, = result.parts
            width = combine(ExprOp.MUL, self.width(node.node, item), count)
            aligned = self.shapes[item].aligned
        elif isinstance(node, ChoiceNode):
            parts = [
                self.width(branch, child, start)
                for (_, branch), child in zip(node.branches, result.parts, strict=True)
            ]
            aligned = all(self.shapes[child].aligned for child in result.parts)
            ranges = [self.shapes[child].unsigned for child in result.parts]
            if all(ranges):
                domain = Interval.union(ranges)
            width = _union(parts)
        elif isinstance(node, (StructNode, StructRefNode)):
            summary = _child(node)._analysis
            width = Measure(summary.size, summary.fixed_bits)
        else:
            raise NotImplementedError(f'cannot lower {type(node).__name__}')
        kind = candidate_type(node)
        self.shapes[site] = Shape(
            width.bounds, aligned or (width.exact is not None and width.exact % 8 == 0),
            kind in _SCALAR_TYPES, ExprType.NONE in kind,
            domain, count.bounds if count is not None else None,
        )
        return width

    def _propagate_formulas(self):
        fields = self.fields
        users = self.users
        self.shapes = [None] * len(self.results)
        for index, field in enumerate(fields):
            node = field.node
            if isinstance(node, IntegerNode) and not node.signed:
                ref = Ref(index, Attr.VALUE)
                if type(node.assign) is int and 0 <= node.assign < 1 << min(node.bits, 63):
                    self.facts[ref] = number(node.assign)
                elif node.assign is MISSING and node.bits <= 63:
                    operand = Expr(ExprOp.FIELD, (index, field.name))
                    self.facts[ref] = Measure(unsigned(node.bits, False), operand)

        # Only constant values flow through assignments. Symbolic field reads
        # remain leaves, so repeated x + x does not expand a chain exponentially.
        work = deque(range(len(fields)))
        pending = set(work)
        starts = []
        start = 0

        def publish(ref, fact):
            old = self.facts.get(ref)
            if old is not None and (old.literal is not None or fact.literal is None):
                return
            self.facts[ref] = fact
            if fact.literal is not None:
                for index in users.get(ref, ()):
                    if index not in pending:
                        work.append(index)
                        pending.add(index)

        while work:
            index = work.popleft()
            pending.remove(index)
            site = self.field_sites[index]
            node = fields[index].node
            source = self.assignments.get(site)
            if isinstance(source, Expr) and not node.signed:
                value = self.term(source)
                if value.literal is not None and value.literal < 1 << min(node.bits, 63):
                    publish(Ref(index, Attr.VALUE), value)
            if isinstance(node, RepeatNode):
                publish(Ref(index, Attr.COUNT), self.count(site))
            first = index == len(starts)
            if first:
                starts.append(start)
            width = self.width(node, site, starts[index])
            publish(Ref(index, Attr.SIZE), width)
            if first:
                start = None if start is None or width.literal is None else start + width.literal
