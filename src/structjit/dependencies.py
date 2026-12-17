"""Field properties local to one Struct. No runtime state lives on a Ref."""

from dataclasses import dataclass
from enum import Enum

from .expr import Expr, ExprOp, walk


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
    ExprOp.OFFSET: Attr.START,
    ExprOp.SIZEOF: Attr.SIZE,
    ExprOp.BITSIZEOF: Attr.SIZE,
    ExprOp.COUNTOF: Attr.COUNT,
    ExprOp.BRANCHOF: Attr.BRANCH,
}


def reference(expr):
    """Bound field properties are leaves, including measurements."""
    if not isinstance(expr, Expr):
        return None
    op, args = expr._op, expr._args
    if op == ExprOp.FIELD:
        return Ref(args[0], Attr.VALUE)
    if op in _PROPERTIES:
        return Ref(args[0]._args[0], _PROPERTIES[op])
    if op in (ExprOp.INPUT_SIZE, ExprOp.INPUT_COUNT, ExprOp.INPUT_HINT):
        return Ref(args[0], Attr.INPUT)
    return None


def references(expr):
    """Deduplicate dependencies in expression order for stable error paths."""
    refs = {}
    for term in walk(expr, stop=lambda item: item._op in _PROPERTIES):
        ref = reference(term)
        if ref is not None:
            refs[ref] = None
    return tuple(refs)
