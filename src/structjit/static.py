"""Structural facts for one Struct, before search instructions are scheduled.

A shape describes *successful* candidates. A known shape never removes a check
on the input. Only bounded, context-independent formulas can be evaluated early.
"""

from collections import defaultdict, deque
from dataclasses import dataclass

from .dependencies import Attr, Ref, reads, reference
from .expr import MISSING, Expr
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
    _key,
)
from .optimizer.domain import Interval, constant

_LIMIT = 1 << 63
_MAX_OPERANDS = 32


@dataclass(frozen=True, slots=True)
class Measure:
    bounds: Interval = Interval()
    formula: Expr | None = None
    operands: int = 1

    @property
    def exact(self):
        return self.bounds.exact

    def operand(self):
        return self.exact if self.exact is not None else self.formula


_UNKNOWN = Measure()


def _number(n):
    return Measure(constant(n))


def _combine(op, a, b):
    # Evaluating 0 * unknown still requires the unknown operand. Its input
    # snapshot may be what breaks a layout dependency.
    if op == '*' and (a.operand() is None or b.operand() is None) and (
        a.exact == 0 or b.exact == 0
    ):
        return _UNKNOWN
    bounds = a.bounds + b.bounds if op == '+' else a.bounds * b.bounds
    left, right = a.operand(), b.operand()
    if bounds.exact is not None or bounds.hi >= _LIMIT or left is None or right is None:
        return Measure(bounds)
    identity = 0 if op == '+' else 1
    if a.exact == identity:
        return b
    if b.exact == identity:
        return a
    # A DAG of size references can double in size at every substitution.
    # Keep the range, but use the runtime measurement for a large formula.
    operands = a.operands + b.operands
    if operands > _MAX_OPERANDS:
        return Measure(bounds)
    if op == '*' and type(left) is int:
        left, right = right, left
    return Measure(bounds, Expr(op, (left, right)), operands)


def _bytes(bits):
    if bits.exact is not None:
        n, tail = divmod(bits.exact, 8)
        return _UNKNOWN if tail else _number(n)
    # Divisible endpoints alone cannot establish whole-byte alignment.
    expr = bits.formula
    if expr is not None and expr._op == '*':
        term, factor = expr._args
        if type(factor) is int and factor % 8 == 0:
            width = Interval(bits.bounds.lo // 8, bits.bounds.hi // 8)
            if factor == 8:
                return Measure(width, term, bits.operands - 1)
            return Measure(width, term * (factor // 8), bits.operands)
    return _UNKNOWN


def _union(parts):
    lo = min(part.bounds.lo for part in parts)
    hi = max(part.bounds.hi for part in parts)
    first = parts[0].formula
    if first is not None and all(_key(p.formula) == _key(first) for p in parts[1:]):
        return Measure(Interval(lo, hi), first, parts[0].operands)
    return Measure(Interval(lo, hi))


def _child(node):
    return node.target if isinstance(node, StructRefNode) else node


def _children(fields):
    stack = [field.node for field in fields if not isinstance(field, Assert)]
    while stack:
        node = stack.pop()
        if isinstance(node, RepeatNode):
            stack.append(node.node)
        elif isinstance(node, ChoiceNode):
            stack.extend(part for _, part in node.branches)
        elif isinstance(node, (StructNode, StructRefNode)):
            yield _child(node)


class StaticLayout:
    """Summarize child widths bottom up and propagate constants via field refs."""

    def __init__(self, fields, indices, sources, *, children=None):
        self.indices = indices
        self.facts = {}
        self.dependencies = {}
        self.children = {} if children is None else children
        if children is None:
            self._summarize_children(fields)
        self._solve(fields, sources)

    def _summarize_children(self, fields):
        # Local names, indices and alignment origins never escape a child.
        stack = [(child, False) for child in _children(fields)]
        while stack:
            child, exiting = stack.pop()
            if exiting:
                members = tuple(f for f in child.fields if not isinstance(f, Assert))
                indices = {
                    f.name: i
                    for i, f in enumerate(members)
                    if f.name is not None
                }
                sources = {
                    i: f.node.assign
                    for i, f in enumerate(members)
                    if isinstance(f.node.assign, Expr)
                }
                scope = StaticLayout(members, indices, sources, children=self.children)
                total = constant(0)
                for index in range(len(members)):
                    total += scope.facts[Ref(index, Attr.SIZE)].bounds
                self.children[child] = Measure(total)
            elif child not in self.children:
                self.dependencies[child] = (child.fields, child._bounds)
                self.children[child] = _UNKNOWN
                stack.append((child, True))
                stack.extend((c, False) for c in _children(child.fields))

    def term(self, expr):
        if type(expr) is int and 0 <= expr < _LIMIT:
            return _number(expr)
        if not isinstance(expr, Expr):
            return _UNKNOWN
        op, args = expr._op, expr._args
        ref = reference(expr, self.indices)
        if ref is not None:
            fact = self.facts.get(ref, _UNKNOWN)
            return _bytes(fact) if op == 'sizeof' else fact
        if op in ('+', '*'):
            return _combine(op, self.term(args[0]), self.term(args[1]))
        return _UNKNOWN

    def count(self, node):
        low = self.term(node.minimum)
        if node.minimum is node.maximum or _key(node.minimum) == _key(node.maximum):
            return low
        high = self.term(node.maximum)
        return Measure(Interval(low.bounds.lo, high.bounds.hi))

    def width(self, node, start=None):
        if isinstance(node, IntegerNode):
            return _number(node.bits)
        if isinstance(node, EmptyNode):
            return _number(0)
        if isinstance(node, PaddingNode):
            return self.term(node.bits)
        if isinstance(node, AlignNode) and type(node.unit) is int:
            unit = node.unit * 8
            if start is not None:
                return _number(-start % unit)
            return Measure(Interval(0, unit - 1))
        if isinstance(node, BytesNode):
            return _combine('*', self.term(node.length), _number(8))
        if isinstance(node, RepeatNode):
            return _combine('*', self.width(node.node), self.count(node))
        if isinstance(node, ChoiceNode):
            return _union([
                self.width(branch, start)
                for _, branch in node.branches
            ])
        return self.children.get(_child(node), _UNKNOWN)

    def _dimensions(self, node):
        """Names used by layout only, excluding child Struct scopes and checks."""
        if isinstance(node, RepeatNode):
            yield node.minimum
            yield node.maximum
            yield from self._dimensions(node.node)
        elif isinstance(node, ChoiceNode):
            for _, branch in node.branches:
                yield from self._dimensions(branch)
        elif isinstance(node, PaddingNode):
            yield node.bits
        elif isinstance(node, BytesNode):
            yield node.length

    def _solve(self, fields, sources):
        users = defaultdict(set)
        for index, source in sources.items():
            for ref in reads(source, self.indices):
                users[ref].add(index)
        for index, field in enumerate(fields):
            node = field.node
            for expr in self._dimensions(node):
                for ref in reads(expr, self.indices):
                    if ref.index < index:
                        users[ref].add(index)
            if isinstance(node, IntegerNode) and not node.signed:
                ref = Ref(index, Attr.VALUE)
                if type(node.assign) is int and 0 <= node.assign < 1 << min(node.bits, 63):
                    self.facts[ref] = _number(node.assign)
                elif node.assign is MISSING and node.bits <= 63:
                    operand = Expr('field', (index, field.name))
                    self.facts[ref] = Measure(Interval(0, (1 << node.bits) - 1), operand)

        # Only constant values flow through assignments. Symbolic field reads
        # remain leaves, so repeated x + x does not expand a chain exponentially.
        work = deque(range(len(fields)))
        pending = set(work)
        starts = {}
        start = 0

        def publish(ref, fact):
            old = self.facts.get(ref)
            if old is not None and (old.exact is not None or fact.exact is None):
                return
            self.facts[ref] = fact
            if fact.exact is not None:
                for index in users.get(ref, ()):
                    if index not in pending:
                        work.append(index)
                        pending.add(index)

        while work:
            index = work.popleft()
            pending.remove(index)
            node = fields[index].node
            if index in sources and not node.signed:
                value = self.term(sources[index])
                if value.exact is not None and value.exact < 1 << min(node.bits, 63):
                    publish(Ref(index, Attr.VALUE), value)
            if isinstance(node, RepeatNode):
                publish(Ref(index, Attr.COUNT), self.count(node))
            first = index not in starts
            if first:
                starts[index] = start
            width = self.width(node, starts[index])
            publish(Ref(index, Attr.SIZE), width)
            if first:
                start = None if start is None or width.exact is None else start + width.exact

    def simplify(self, expr, owner):
        """Use proven layout facts. The target SET still checks its wire range."""
        result = self.term(expr)
        operand = result.operand()
        if operand is None or result.bounds.hi >= _LIMIT:
            return expr
        if type(operand) is int:
            return Expr('literal', (operand,))
        if any(ref.index == owner for ref in reads(operand)):
            return expr
        return operand
