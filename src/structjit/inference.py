"""Infer expression types in the declaring Struct and current candidate scope."""

from enum import Flag, auto

from .expr import FIELD_REFS, MISSING, Expr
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
    UInt8,
)


class ExprType(Flag):
    UNKNOWN = auto()
    NONE = auto()
    BOOL = auto()
    INT = auto()
    FLOAT = auto()
    BYTES = auto()
    LIST = auto()
    STRUCT = auto()


T = ExprType
_LITERALS = {
    type(None): T.NONE, bool: T.BOOL, int: T.INT, float: T.FLOAT, bytes: T.BYTES, list: T.LIST,
}
_INTEGER_OPS = (
    *FIELD_REFS, 'pos', 'i', 'offset', 'input_size', 'input_count', 'byte_bits', 'align_bits',
)
_BOOLEAN_OPS = ('==', '!=', '<', '<=', '>', '>=', 'and', 'or', 'min_len', 'max_len')


def _alternatives(node):
    if isinstance(node, ChoiceNode):
        for _, child in node.branches:
            yield from _alternatives(child)
    elif isinstance(node, StructRefNode):
        yield node.target
    else:
        yield node


def _type(node):
    if isinstance(node, (IntegerNode, PaddingNode, AlignNode)):
        return T.INT
    if isinstance(node, EmptyNode):
        return T.NONE
    if isinstance(node, BytesNode):
        return T.BYTES
    if isinstance(node, RepeatNode):
        return T.LIST
    if isinstance(node, StructNode):
        return T.STRUCT
    return T.UNKNOWN


class ExprTypes:
    """Keep contextual types off the shared Expr objects."""

    def __init__(self, root):
        self.root = root
        self.members = {}

    def _member(self, struct, name):
        if struct not in self.members:
            self.members[struct] = {
                field.name: field.node
                for field in struct.fields
                if not isinstance(field, Assert)
            }
        return self.members[struct].get(name)

    def _references(self, expr, candidate):
        if not isinstance(expr, Expr):
            return
        op, args = expr._op, expr._args
        if op == 'this':
            yield self.root
        elif op == 'value':
            yield from _alternatives(candidate)
        elif op == 'field':
            yield from _alternatives(self._member(self.root, args[1]))
        elif op in ('.', '[]'):
            for parent in self._references(args[0], candidate):
                if op == '.' and isinstance(parent, StructNode):
                    yield from _alternatives(self._member(parent, args[1]))
                elif op == '[]' and isinstance(parent, RepeatNode):
                    yield from _alternatives(parent.node)
                elif op == '[]' and isinstance(parent, BytesNode):
                    yield UInt8

    def infer(self, expr, candidate=None):
        if not isinstance(expr, Expr):
            return _LITERALS.get(type(expr), T.UNKNOWN)
        op, args = expr._op, expr._args
        if op in _INTEGER_OPS:
            return T.INT
        if op in _BOOLEAN_OPS:
            return T.BOOL
        if op in ('literal', 'assigned'):
            return self.infer(args[0], candidate)
        if op in ('this', 'value', 'field', '.', '[]'):
            if op == '.' and isinstance(args[0], Expr) and args[0]._op == 'ctx':
                return T.BOOL if args[1] in ('pending', 'input_absent', 'absent') else T.INT
            types = T(0)
            for node in self._references(expr, candidate):
                types |= _type(node)
            return types or T.UNKNOWN
        if op == '/':
            return T.FLOAT
        if op in ('~', 'neg'):
            operand = self.infer(args[0], candidate)
            if operand == T.BOOL:
                return T.BOOL if op == '~' else T.INT
            return operand
        if op not in ('+', '-', '*', '//', '%', '&', '|', '^', '<<', '>>'):
            return T.UNKNOWN
        left, right = (self.infer(arg, candidate) & ~T.NONE for arg in args)
        if op in ('&', '|', '^') and left == right == T.BOOL:
            return T.BOOL
        if op == '+' and left == right and left in (T.BYTES, T.LIST):
            return left
        if op == '*':
            for sequence, count in ((left, right), (right, left)):
                if sequence in (T.BYTES, T.LIST) and count in (T.INT, T.BOOL):
                    return sequence
        if (left | right) & ~(T.INT | T.BOOL | T.FLOAT):
            return T.UNKNOWN
        return T.FLOAT if T.FLOAT in (left, right) else T.INT

    def require_integer(self, expr, candidate=None):
        result = self.infer(expr, candidate)
        # A guard can narrow a union. Unknown references retain their normal errors.
        if result & (T.INT | T.UNKNOWN):
            return
        raise TypeError(
            f'{self.root.__name__}: {expr!r} must yield an integer, got {result.name.lower()}'
        )

    def check(self, node):
        if isinstance(node, BytesNode):
            self.require_integer(node.length)
        elif isinstance(node, PaddingNode):
            self.require_integer(node.bits)
        elif isinstance(node, AlignNode):
            self.require_integer(node.unit)
        elif isinstance(node, RepeatNode):
            self.require_integer(node.minimum)
            if node.maximum is not None:
                self.require_integer(node.maximum)
        if isinstance(node, IntegerNode) and node.assign is not MISSING:
            self.require_integer(node.assign)
        for assertion in node.assertions:
            if assertion.kind in ('min_len', 'max_len'):
                self.require_integer(assertion.expr, node)
