"""Field properties local to one Struct. No runtime state lives on a Ref."""

from dataclasses import dataclass
from enum import Enum

from .expr import Expr


class Attr(Enum):
    INPUT = 'input'
    VALUE = 'value'
    START = 'start'
    SIZE = 'size'
    COUNT = 'count'
    BRANCH = 'branch'


@dataclass(frozen=True, slots=True)
class Ref:
    # The ordinal in Graph.fields, never a branch/item site id.
    index: int
    attr: Attr


_PROPERTIES = {
    'offset': Attr.START,
    'sizeof': Attr.SIZE,
    'bitsizeof': Attr.SIZE,
    'countof': Attr.COUNT,
    'branchof': Attr.BRANCH,
}


def reference(expr, indices=None):
    """Resolve field properties before or after binding the local names."""
    if not isinstance(expr, Expr):
        return None
    op, args = expr._op, expr._args
    if op == 'field':
        return Ref(args[0], Attr.VALUE)
    if indices is not None and op == '.' and args[0]._op == 'this':
        return Ref(indices[args[1]], Attr.VALUE) if args[1] in indices else None
    if op in _PROPERTIES:
        field = args[0]
        if field._op == 'field':
            return Ref(field._args[0], _PROPERTIES[op])
        if indices is not None and field._args[1] in indices:
            return Ref(indices[field._args[1]], _PROPERTIES[op])
    if op in ('input_size', 'input_count', 'input_hint'):
        return Ref(args[0], Attr.INPUT)
    return None


def reads(expr, indices=None):
    """Yield direct properties, leaving dynamic context local to the operation."""
    if not isinstance(expr, Expr):
        return
    ref = reference(expr, indices)
    if ref is not None:
        yield ref
    else:
        for arg in expr._args:
            yield from reads(arg, indices)
