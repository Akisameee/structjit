"""Symbolic expressions. Only a field's own assertion sees its candidate."""

from __future__ import annotations

import operator
from collections.abc import Callable, Iterator
from dataclasses import dataclass, fields, is_dataclass
from enum import StrEnum
from typing import TYPE_CHECKING, Any, overload

if TYPE_CHECKING:
    from .nodes import BytesNode, IntegerNode, PaddingNode
    from .python.search import _Context


class Attr(StrEnum):
    INPUT = 'input'
    VALUE = 'value'
    START = 'start'
    SIZE = 'size'
    COUNT = 'count'
    BRANCH = 'branch'
    INDEX = 'i'
    LOW = 'lo'
    HIGH = 'hi'
    PRESENT = 'present'
    CHILD = 'child'
    PENDING = 'pending'
    FACTORIES = 'factories'
    RESULT = 'result'
    FIRST = 'first'
    FIRST_PRESENT = 'first_present'


type Slot = tuple[int, Attr]


class ExprOp(StrEnum):
    THIS = 'this'
    PARENT = 'parent'
    MEMBER = '.'
    INDEX = '[]'
    FIELD = 'field'
    VALUE = 'value'
    POS = 'pos'
    INDEX_VAR = 'i'
    LITERAL = 'literal'
    VAR = 'var'
    INPUT_ABSENT = 'input_absent'
    INPUT_COUNT = 'input_count'
    INPUT_SIZE = 'input_size'
    INPUT_HINT = 'input_hint'
    ASSIGNED = 'assigned'
    ABSENT = 'absent'
    BUFFER = 'buffer'
    BYTE_BITS = 'byte_bits'
    ALIGN_BITS = 'align_bits'
    MIN_LEN = 'min_len'
    MAX_LEN = 'max_len'
    SIZEOF = 'sizeof'
    BITSIZEOF = 'bitsizeof'
    COUNTOF = 'countof'
    BRANCHOF = 'branchof'
    ADD = '+'
    SUB = '-'
    MUL = '*'
    DIV = '/'
    FLOOR_DIV = '//'
    MOD = '%'
    LSHIFT = '<<'
    RSHIFT = '>>'
    BIT_AND = '&'
    BIT_OR = '|'
    XOR = '^'
    INVERT = '~'
    NEG = 'neg'
    AND = 'and'
    OR = 'or'
    EQ = '=='
    NE = '!='
    LT = '<'
    LE = '<='
    GT = '>'
    GE = '>='


MISSING: Any = object()
FIELD_REFS = (ExprOp.BRANCHOF, ExprOp.COUNTOF, ExprOp.SIZEOF, ExprOp.BITSIZEOF)
COMPARISONS = (ExprOp.EQ, ExprOp.NE, ExprOp.LT, ExprOp.LE, ExprOp.GT, ExprOp.GE)
BOOLEAN_OPS = (*COMPARISONS, ExprOp.AND, ExprOp.OR, ExprOp.MIN_LEN, ExprOp.MAX_LEN, ExprOp.ABSENT)
_BINARY = {
    ExprOp.ADD: operator.add, ExprOp.SUB: operator.sub, ExprOp.MUL: operator.mul,
    ExprOp.DIV: operator.truediv, ExprOp.FLOOR_DIV: operator.floordiv, ExprOp.MOD: operator.mod,
    ExprOp.LSHIFT: operator.lshift, ExprOp.RSHIFT: operator.rshift,
    ExprOp.BIT_AND: operator.and_, ExprOp.BIT_OR: operator.or_, ExprOp.XOR: operator.xor,
    ExprOp.EQ: operator.eq, ExprOp.NE: operator.ne, ExprOp.LT: operator.lt,
    ExprOp.LE: operator.le, ExprOp.GT: operator.gt, ExprOp.GE: operator.ge,
}


def _binary(symbol: ExprOp, reverse: bool = False) -> Callable[[Expr, object], Expr]:
    def combine(left: Expr, right: object) -> Expr:
        return Expr(symbol, (right, left) if reverse else (left, right))
    return combine


@dataclass(frozen=True, slots=True, eq=False)
class Expr:
    _op: ExprOp
    _args: tuple = ()

    def __post_init__(self):
        if type(self._op) is not ExprOp:
            object.__setattr__(self, '_op', ExprOp(self._op))

    def __getattr__(self, name: str) -> Expr:
        if self._op == ExprOp.POS and name == 'bits':
            return self
        if name.startswith('__'):
            raise AttributeError(name)
        return Expr(ExprOp.MEMBER, (self, name))

    def __getitem__(self, index: int | Expr) -> Expr:
        if self._op in (ExprOp.THIS, ExprOp.PARENT):
            raise TypeError(f'use {self._op}.name for direct field references')
        return Expr(ExprOp.INDEX, (self, index))

    def __bool__(self):
        raise TypeError('symbolic expressions have no Python truth value, use & or |')

    def __invert__(self):
        return Expr(ExprOp.INVERT, (self,))

    def __neg__(self):
        return Expr(ExprOp.NEG, (self,))

    __add__, __radd__ = _binary(ExprOp.ADD), _binary(ExprOp.ADD, True)
    __sub__, __rsub__ = _binary(ExprOp.SUB), _binary(ExprOp.SUB, True)
    __mul__, __rmul__ = _binary(ExprOp.MUL), _binary(ExprOp.MUL, True)
    __truediv__, __rtruediv__ = _binary(ExprOp.DIV), _binary(ExprOp.DIV, True)
    __floordiv__, __rfloordiv__ = _binary(ExprOp.FLOOR_DIV), _binary(ExprOp.FLOOR_DIV, True)
    __mod__, __rmod__ = _binary(ExprOp.MOD), _binary(ExprOp.MOD, True)
    __lshift__, __rlshift__ = _binary(ExprOp.LSHIFT), _binary(ExprOp.LSHIFT, True)
    __rshift__, __rrshift__ = _binary(ExprOp.RSHIFT), _binary(ExprOp.RSHIFT, True)
    __and__, __rand__ = _binary(ExprOp.BIT_AND), _binary(ExprOp.BIT_AND, True)
    __or__, __ror__ = _binary(ExprOp.BIT_OR), _binary(ExprOp.BIT_OR, True)
    __xor__, __rxor__ = _binary(ExprOp.XOR), _binary(ExprOp.XOR, True)
    # Symbolic equality builds an Expr, unlike object.__eq__'s bool.
    __eq__, __ne__ = _binary(ExprOp.EQ), _binary(ExprOp.NE)  # type: ignore[assignment]
    __lt__, __le__ = _binary(ExprOp.LT), _binary(ExprOp.LE)
    __gt__, __ge__ = _binary(ExprOp.GT), _binary(ExprOp.GE)

    def __repr__(self):
        if not self._args:
            return self._op
        a = self._args[0]
        if self._op == ExprOp.VAR:
            return f'@{a}.{self._args[1]}'
        if self._op == ExprOp.LITERAL:
            return repr(a)
        if self._op in (
            *FIELD_REFS, ExprOp.INPUT_ABSENT, ExprOp.INPUT_HINT, ExprOp.ASSIGNED,
            ExprOp.ALIGN_BITS, ExprOp.BYTE_BITS, ExprOp.ABSENT,
            ExprOp.MIN_LEN, ExprOp.MAX_LEN, ExprOp.BUFFER,
        ):
            return f"{self._op}({', '.join(map(repr, self._args))})"
        if self._op in (ExprOp.INPUT_SIZE, ExprOp.INPUT_COUNT):
            return f'{self._op}(@{a})'
        if self._op == ExprOp.FIELD:
            return f'this.{self._args[1]}'
        if self._op == ExprOp.PARENT:
            return f'parent.{self._args[1]}'
        if self._op == ExprOp.MEMBER:
            return f'{a!r}.{self._args[1]}'
        if self._op == ExprOp.INDEX:
            return f'{a!r}[{self._args[1]!r}]'
        if len(self._args) == 1:
            return ('-' if self._op == ExprOp.NEG else '~') + repr(a)
        return f'({a!r} {self._op} {self._args[1]!r})'


def is_var(expr: object, attr: Attr) -> bool:
    return isinstance(expr, Expr) and expr._op == ExprOp.VAR and expr._args[1] is attr


def walk(expr: object, *, stop: Callable[[Expr], bool] | None = None) -> Iterator[Expr]:
    if isinstance(expr, Expr):
        yield expr
        if stop is None or not stop(expr):
            for arg in expr._args:
                yield from walk(arg, stop=stop)


def rewrite(expr: object, transform: Callable[[Expr], object | None]):
    """Preorder substitution. A replacement owns its subtree."""
    if not isinstance(expr, Expr):
        return expr
    replacement = transform(expr)
    if replacement is not None:
        return replacement
    args = tuple(rewrite(arg, transform) for arg in expr._args)
    if all(a is b for a, b in zip(args, expr._args)):
        return expr
    return Expr(expr._op, args)


def structural_key(obj: object, literal: Callable[[object], object] | None = None):
    """Share symbolic identity, letting the disk cache encode portable leaves."""
    if isinstance(obj, Expr):
        return 'expr', obj._op.value, tuple(structural_key(arg, literal) for arg in obj._args)
    if type(obj) is tuple or type(obj) is list:
        return type(obj).__name__, tuple(structural_key(arg, literal) for arg in obj)
    if literal is not None:
        return literal(obj)
    if not isinstance(obj, type) and is_dataclass(obj):
        return type(obj), tuple(structural_key(getattr(obj, f.name)) for f in fields(obj))
    return type(obj), obj


this = Expr(ExprOp.THIS)
parent = Expr(ExprOp.PARENT)
value = Expr(ExprOp.VALUE)
pos = Expr(ExprOp.POS)
i = Expr(ExprOp.INDEX_VAR)


def _field_ref(kind: ExprOp, field: Expr) -> Expr:
    if (
        not isinstance(field, Expr)
        or field._op != ExprOp.MEMBER
        or field._args[0]._op != ExprOp.THIS
    ):
        raise TypeError(f'{kind} expects this.field')
    return Expr(kind, (field,))


def branchof(field: Expr) -> Expr:
    """Zero-based index of the selected direct choice branch, including Empty."""
    return _field_ref(ExprOp.BRANCHOF, field)


def _fixed_bits(field: object) -> int:
    from .nodes import BytesNode, IntegerNode, PaddingNode

    if isinstance(field, IntegerNode | PaddingNode) and type(field.bits) is int:
        return field.bits
    if isinstance(field, BytesNode) and type(field.length) is int:
        return 8 * field.length
    raise TypeError('expected a fixed integer, Bytes, Padding or this.field')


@overload
def bitsizeof(field: Expr) -> Expr: ...


@overload
def bitsizeof(field: IntegerNode | BytesNode | PaddingNode) -> int: ...


def bitsizeof(field: object) -> int | Expr:
    """Bit width of a fixed declaration or the selected field on this path."""
    if isinstance(field, Expr):
        return _field_ref(ExprOp.BITSIZEOF, field)
    return _fixed_bits(field)


@overload
def sizeof(field: Expr) -> Expr: ...


@overload
def sizeof(field: IntegerNode | BytesNode | PaddingNode) -> int: ...


def sizeof(field: object) -> int | Expr:
    """Whole bytes occupied by a fixed declaration or a field on the selected path."""
    if isinstance(field, Expr):
        return _field_ref(ExprOp.SIZEOF, field)
    length, tail = divmod(_fixed_bits(field), 8)
    if tail:
        raise ValueError('sizeof requires whole bytes, use bitsizeof for bit fields')
    return length


def countof(field: Expr) -> Expr:
    """Number of elements of a repeated field."""
    return _field_ref(ExprOp.COUNTOF, field)


@overload
def conjunction(old: Expr | bool | None, new: Expr) -> Expr: ...


@overload
def conjunction(old: Expr | bool | None, new: bool) -> Expr | bool: ...


def conjunction(old: Expr | bool | None, new: Expr | bool) -> Expr | bool:
    if old is None:
        return new
    return Expr(ExprOp.AND, (old, new))


def evaluate(expr: object, context: _Context):
    """Read only the references reached on this path, including short-circuit guards."""
    if not isinstance(expr, Expr):
        return expr
    op, args = expr._op, expr._args
    if op == ExprOp.LITERAL:
        return args[0]
    if op == ExprOp.VAR:
        return context.values[args]
    if op == ExprOp.VALUE:
        return context.result_object()
    if op in (ExprOp.SIZEOF, ExprOp.BITSIZEOF):
        width = evaluate(args[1], context) - evaluate(args[0], context)
        return width if op == ExprOp.BITSIZEOF else context.whole_bytes(width)
    if op == ExprOp.COUNTOF:
        return len(evaluate(args[0], context))
    if op == ExprOp.PARENT:
        return context.arguments[args[0]]
    if op == ExprOp.ABSENT:
        return evaluate(args[0], context) is None
    if op == ExprOp.POS:
        return context.bits
    if op == ExprOp.INPUT_ABSENT:
        source = evaluate(args[0], context)
        return source is MISSING or source is None

    left = evaluate(args[0], context)
    if op == ExprOp.MEMBER:
        name = args[1]
        if isinstance(left, dict):
            if name not in left:
                raise NameError(f'{expr!r} is undefined here')
            return left[name]
        return getattr(left, name)
    if op == ExprOp.INVERT:
        return not left if isinstance(left, bool) else ~left
    if op == ExprOp.NEG:
        return -left
    if op == ExprOp.AND and not left:
        return False
    if op == ExprOp.OR and left:
        return True
    right = evaluate(args[1], context)
    if op in (ExprOp.AND, ExprOp.OR):
        return bool(right)
    if op in (ExprOp.MIN_LEN, ExprOp.MAX_LEN):
        if type(right) is not int:
            raise TypeError(f'{args[1]!r} must yield an integer')
        if right < 0:
            return False
        return left >= right * 8 if op == ExprOp.MIN_LEN else left <= right * 8
    if op == ExprOp.INDEX:
        return left[right]
    return _BINARY[op](left, right)
