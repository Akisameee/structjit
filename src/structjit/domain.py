"""Nonnegative integer intervals and monotone, bidirectional propagation."""

from collections import deque
from dataclasses import dataclass
from math import inf

from .dependencies import reference
from .expr import BOOLEAN_OPS, Expr, ExprOp


@dataclass(frozen=True, slots=True)
class Interval:
    lo: int = 0
    hi: int | float = inf

    @property
    def exact(self):
        return self.lo if self.lo == self.hi else None

    def __add__(self, other):
        return Interval(self.lo + other.lo, self.hi + other.hi)

    def __mul__(self, other):
        upper = self.hi * other.hi if self.hi and other.hi else 0
        return Interval(self.lo * other.lo, upper)

    @classmethod
    def union(cls, parts):
        return cls(min(p.lo for p in parts), max(p.hi for p in parts))


@dataclass(frozen=True, slots=True)
class Shape:
    """Declaration-free facts, in the same preorder as Graph.results."""

    width: Interval
    aligned: bool
    scalar: bool
    nullable: bool
    unsigned: Interval | None = None
    count: Interval | None = None


def unsigned(bits, signed):
    if not signed and bits <= 63:
        return Interval(0, (1 << bits) - 1)
    return None


def constant(n):
    return Interval(n, n)


LIMIT = 1 << 63
_MAX_OPERANDS = 32


@dataclass(frozen=True, slots=True)
class Measure:
    """A range can constrain success without supplying a usable expression."""

    bounds: Interval = Interval()
    formula: Expr | int | None = None
    operands: int = 1
    aligned: bool = False

    @property
    def exact(self):
        return self.bounds.exact

    @property
    def literal(self):
        return self.formula if type(self.formula) is int else None


UNKNOWN = Measure()


def number(n):
    return Measure(constant(n), n)


def combine(op, a, b):
    # Evaluating 0 * unknown still requires the unknown operand. Its input
    # snapshot may be what breaks a layout dependency.
    left, right = a.formula, b.formula
    if (
        op == ExprOp.MUL
        and (left is None or right is None)
        and (a.exact == 0 or b.exact == 0)
    ):
        return UNKNOWN
    bounds = a.bounds + b.bounds if op == ExprOp.ADD else a.bounds * b.bounds
    if bounds.hi >= LIMIT or left is None or right is None:
        return Measure(bounds)
    if type(left) is int and type(right) is int:
        return number(left + right if op == ExprOp.ADD else left * right)
    identity = 0 if op == ExprOp.ADD else 1
    if a.literal == identity:
        return b
    if b.literal == identity:
        return a
    # A DAG of size references can double in size at every substitution.
    # Keep the range, but use the runtime measurement for a large formula.
    operands = a.operands + b.operands
    if operands > _MAX_OPERANDS:
        return Measure(bounds)
    if op == ExprOp.MUL and type(left) is int:
        left, right = right, left
    return Measure(bounds, Expr(op, (left, right)), operands)


def _bytes(bits):
    if bits.literal is not None:
        n, tail = divmod(bits.literal, 8)
        return UNKNOWN if tail else number(n)
    # Divisible endpoints alone cannot establish whole-byte alignment.
    expr = bits.formula
    if expr is not None and expr._op == ExprOp.MUL:
        term, factor = expr._args
        if type(factor) is int and factor % 8 == 0:
            width = Interval(bits.bounds.lo // 8, bits.bounds.hi // 8)
            if factor == 8:
                return Measure(width, term, bits.operands - 1)
            return Measure(width, term * (factor // 8), bits.operands)
    if bits.aligned or (bits.exact is not None and bits.exact % 8 == 0):
        return Measure(Interval(bits.bounds.lo // 8, bits.bounds.hi // 8))
    return UNKNOWN


def measure(expr, facts):
    """Evaluate the bounded unsigned subset using only caller-provided facts."""
    if type(expr) is int and 0 <= expr < LIMIT:
        return number(expr)
    if not isinstance(expr, Expr):
        return UNKNOWN
    op, args = expr._op, expr._args
    ref = reference(expr)
    if ref is not None:
        fact = facts.get(ref, UNKNOWN)
        return _bytes(fact) if op == ExprOp.SIZEOF else fact
    if op == ExprOp.LITERAL:
        return measure(args[0], facts)
    if op == ExprOp.VALUE and args:
        return facts.get(('value', args[0]), UNKNOWN)
    if op == ExprOp.MEMBER and args[0]._op == ExprOp.CONTEXT:
        return Measure(Interval(0, LIMIT - 1))
    if len(args) != 2:
        return UNKNOWN
    left, right = (measure(arg, facts) for arg in args)
    if op in (ExprOp.ADD, ExprOp.MUL):
        return combine(op, left, right)
    a, b = left.bounds.hi, right.bounds.hi
    if a >= LIMIT or b >= LIMIT:
        return UNKNOWN
    if op in (ExprOp.FLOOR_DIV, ExprOp.MOD) and right.exact:
        if left.literal is not None and right.literal is not None:
            return number(a // b if op == ExprOp.FLOOR_DIV else a % b)
        if op == ExprOp.FLOOR_DIV:
            return Measure(Interval(left.bounds.lo // b, a // b))
        if left.exact is not None:
            return Measure(constant(a % b))
        return Measure(Interval(0, b - 1))
    if op in BOOLEAN_OPS:
        return Measure(Interval(0, 1))
    if left.literal is not None and right.literal is not None:
        if op == ExprOp.BIT_AND:
            return number(a & b)
        if op == ExprOp.BIT_OR:
            return number(a | b)
        if op == ExprOp.XOR:
            return number(a ^ b)
    if op == ExprOp.BIT_AND:
        return Measure(Interval(0, min(a, b)))
    if op in (ExprOp.BIT_OR, ExprOp.XOR):
        return Measure(Interval(0, (1 << max(a, b).bit_length()) - 1))
    return UNKNOWN


class Conflict(Exception):
    """No assignment satisfies the mandatory constraints."""


class Variable:
    __slots__ = ('bounds', 'users')

    def __init__(self, bounds):
        self.bounds = bounds
        self.users = []


class Solver:
    def __init__(self):
        self.queue = deque()
        self.pending = set()

    def watch(self, function, *variables):
        for var in variables:
            var.users.append(function)
        self.queue.append(function)
        self.pending.add(function)

    def narrow(self, var, lo=0, hi=inf):
        old = var.bounds
        new = Interval(max(old.lo, lo), min(old.hi, hi))
        if new.lo > new.hi:
            raise Conflict
        if new != old:
            var.bounds = new
            for user in var.users:
                if user not in self.pending:
                    self.pending.add(user)
                    self.queue.append(user)

    def solve(self):
        # Even a relation like x + 1 <= x must terminate quickly. A partial
        # fixed point is still an overapproximation, never evidence of failure.
        budget = 32 * len(self.queue)
        while self.queue and budget:
            function = self.queue.popleft()
            self.pending.remove(function)
            function()
            budget -= 1

    def le(self, a, b, gap=0):
        def update():
            self.narrow(a, hi=b.bounds.hi - gap)
            self.narrow(b, lo=a.bounds.lo + gap)

        self.watch(update, a, b)

    def equal(self, a, b):
        self.le(a, b)
        self.le(b, a)

    def add(self, a, b):
        result = Variable(a.bounds + b.bounds)

        def update():
            total = a.bounds + b.bounds
            self.narrow(result, total.lo, total.hi)
            for x, y in ((a, b), (b, a)):
                self.narrow(x, result.bounds.lo - y.bounds.hi, result.bounds.hi - y.bounds.lo)

        self.watch(update, a, b, result)
        return result

    def multiply(self, a, b):
        result = Variable(a.bounds * b.bounds)

        def update():
            total = a.bounds * b.bounds
            self.narrow(result, total.lo, total.hi)
            for x, y in ((a, b), (b, a)):
                if 0 < y.bounds.hi < inf:
                    self.narrow(x, lo=-(-result.bounds.lo // y.bounds.hi))
                if y.bounds.lo and result.bounds.hi < inf:
                    self.narrow(x, hi=result.bounds.hi // y.bounds.lo)

        self.watch(update, a, b, result)
        return result
