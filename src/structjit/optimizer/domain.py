"""Nonnegative integer intervals and monotone, bidirectional propagation."""

from collections import deque
from dataclasses import dataclass
from math import inf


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


def constant(n):
    return Interval(n, n)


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
