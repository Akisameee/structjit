"""Nonnegative integer intervals and monotone, bidirectional propagation."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from enum import Enum, auto
from math import inf

from ..expr import BOOLEAN_OPS, Attr, Expr, ExprOp, Slot, structural_key
from .expressions import Ref, reference


@dataclass(frozen=True, slots=True)
class Interval:
    lo: int = 0
    hi: int | float = inf

    @property
    def exact(self) -> int | None:
        return self.lo if self.lo == self.hi else None

    def __add__(self, other: Interval) -> Interval:
        return Interval(self.lo + other.lo, self.hi + other.hi)

    def __mul__(self, other: Interval) -> Interval:
        upper = self.hi * other.hi if self.hi and other.hi else 0
        return Interval(self.lo * other.lo, upper)

    @classmethod
    def union(cls, parts: Sequence[Interval]) -> Interval:
        return cls(min(p.lo for p in parts), max(p.hi for p in parts))


class ResultType(Enum):
    INTEGER = auto()
    BYTES = auto()
    NONE = auto()
    STRUCT = auto()
    CHOICE = auto()
    LIST = auto()


@dataclass(frozen=True, slots=True)
class Result:
    """Indexed by site id. Parts are branch or list item ids, target is a child graph."""

    type: ResultType
    parts: tuple[int, ...] = ()
    target: int | None = None


@dataclass(frozen=True, slots=True)
class Shape:
    """Declaration-free facts, in the same preorder as Graph.results."""

    width: Interval
    aligned: bool
    scalar: bool
    nullable: bool
    unsigned: Interval | None = None
    count: Interval | None = None


def unsigned(bits: int, signed: bool) -> Interval | None:
    if not signed and bits <= 63:
        return Interval(0, (1 << bits) - 1)
    return None


def constant(n: int) -> Interval:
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
    def exact(self) -> int | None:
        return self.bounds.exact

    @property
    def literal(self) -> int | None:
        return self.formula if type(self.formula) is int else None

    @classmethod
    def union(cls, parts: Sequence[Measure]) -> Measure:
        bounds = Interval.union([part.bounds for part in parts])
        first = parts[0]
        if first.formula is not None:
            key = structural_key(first.formula)
            if all(structural_key(p.formula) == key for p in parts[1:]):
                return cls(bounds, first.formula, first.operands)
        return cls(bounds)


type MeasureKey = Ref | Slot
type Measurements = Mapping[MeasureKey, Measure]

UNKNOWN = Measure()


def number(n: int) -> Measure:
    return Measure(constant(n), n)


def combine(op: ExprOp, a: Measure, b: Measure) -> Measure:
    left, right = a.formula, b.formula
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


def _bytes(bits: Measure) -> Measure:
    if bits.literal is not None:
        n, tail = divmod(bits.literal, 8)
        return UNKNOWN if tail else number(n)
    # Floor division of infinity produces NaN, which cannot bound an interval.
    hi = bits.bounds.hi
    upper = hi // 8 if isinstance(hi, int) else inf
    # Divisible endpoints alone cannot establish whole-byte alignment.
    expr = bits.formula
    if isinstance(expr, Expr) and expr._op == ExprOp.MUL:
        term, factor = expr._args
        if type(factor) is int and factor % 8 == 0:
            width = Interval(bits.bounds.lo // 8, upper)
            if factor == 8:
                return Measure(width, term, bits.operands - 1)
            return Measure(width, term * (factor // 8), bits.operands)
    if bits.aligned or (bits.exact is not None and bits.exact % 8 == 0):
        return Measure(Interval(bits.bounds.lo // 8, upper))
    return UNKNOWN


def measure(expr: object, facts: Measurements) -> Measure:
    """Evaluate the bounded unsigned subset using only caller-provided facts."""
    if type(expr) is int and 0 <= expr < LIMIT:
        return number(expr)
    if not isinstance(expr, Expr):
        return UNKNOWN
    op, args = expr._op, expr._args
    if op == ExprOp.VAR:
        return facts.get(args, UNKNOWN)
    if op in (ExprOp.SIZEOF, ExprOp.BITSIZEOF, ExprOp.COUNTOF) and args[0]._op == ExprOp.VAR:
        attr = Attr.COUNT if op == ExprOp.COUNTOF else Attr.SIZE
        key: MeasureKey | None = args[0]._args[0], attr
    else:
        key = reference(expr)
    if key is not None:
        fact = facts.get(key, UNKNOWN)
        return _bytes(fact) if op == ExprOp.SIZEOF else fact
    if op == ExprOp.LITERAL:
        return measure(args[0], facts)
    if len(args) != 2:
        return UNKNOWN
    left, right = (measure(arg, facts) for arg in args)
    # A zero-length layout can be known without a formula. Moving an
    # expression like (n << 62) * 0 would also move a possible exception.
    if (
        op == ExprOp.MUL
        and (left.formula is None or right.formula is None)
        and (left.exact == 0 or right.exact == 0)
    ):
        return UNKNOWN
    if op in (ExprOp.ADD, ExprOp.MUL):
        return combine(op, left, right)
    a, b = left.bounds.hi, right.bounds.hi
    if not isinstance(a, int) or not isinstance(b, int) or a >= LIMIT or b >= LIMIT:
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

    def __init__(self, bounds: Interval) -> None:
        self.bounds = bounds
        self.users: list[Callable[[], None]] = []


class Solver:
    def __init__(self) -> None:
        self.queue: deque[Callable[[], None]] = deque()
        self.pending: set[Callable[[], None]] = set()

    def watch(self, function: Callable[[], None], *variables: Variable) -> None:
        for var in variables:
            var.users.append(function)
        self.queue.append(function)
        self.pending.add(function)

    def narrow(self, var: Variable, lo: int = 0, hi: int | float = inf) -> None:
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

    def le(self, a: Variable, b: Variable, gap: int = 0) -> None:
        def update():
            self.narrow(a, hi=b.bounds.hi - gap)
            self.narrow(b, lo=a.bounds.lo + gap)

        self.watch(update, a, b)

    def equal(self, a: Variable, b: Variable) -> None:
        self.le(a, b)
        self.le(b, a)

    def add(self, a: Variable, b: Variable) -> Variable:
        result = Variable(a.bounds + b.bounds)

        def update():
            total = a.bounds + b.bounds
            self.narrow(result, total.lo, total.hi)
            for x, y in ((a, b), (b, a)):
                upper = y.bounds.hi
                low = result.bounds.lo - upper if isinstance(upper, int) else 0
                self.narrow(x, low, result.bounds.hi - y.bounds.lo)

        self.watch(update, a, b, result)
        return result

    def multiply(self, a: Variable, b: Variable) -> Variable:
        result = Variable(a.bounds * b.bounds)

        def update():
            total = a.bounds * b.bounds
            self.narrow(result, total.lo, total.hi)
            for x, y in ((a, b), (b, a)):
                if isinstance(y.bounds.hi, int) and y.bounds.hi > 0:
                    self.narrow(x, lo=-(-result.bounds.lo // y.bounds.hi))
                if y.bounds.lo and result.bounds.hi < inf:
                    self.narrow(x, hi=result.bounds.hi // y.bounds.lo)

        self.watch(update, a, b, result)
        return result
