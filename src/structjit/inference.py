"""Infer expression types in the declaring Struct and current candidate scope."""

from enum import Flag, auto

from .expr import BOOLEAN_OPS, FIELD_REFS, Expr, ExprOp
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
    *FIELD_REFS, ExprOp.POS, ExprOp.INDEX_VAR, ExprOp.OFFSET,
    ExprOp.INPUT_SIZE, ExprOp.INPUT_COUNT, ExprOp.BYTE_BITS, ExprOp.ALIGN_BITS,
)
_ARITHMETIC = (
    ExprOp.ADD, ExprOp.SUB, ExprOp.MUL, ExprOp.FLOOR_DIV, ExprOp.MOD,
    ExprOp.BIT_AND, ExprOp.BIT_OR, ExprOp.XOR, ExprOp.LSHIFT, ExprOp.RSHIFT,
)


def _alternatives(node):
    if isinstance(node, ChoiceNode):
        for _, child in node.branches:
            yield from _alternatives(child)
    elif isinstance(node, StructRefNode):
        yield node.target
    else:
        yield node


def candidate_type(node):
    if isinstance(node, ChoiceNode):
        result = T(0)
        for _, child in node.branches:
            result |= candidate_type(child)
        return result
    if isinstance(node, (IntegerNode, PaddingNode, AlignNode)):
        return T.INT
    if isinstance(node, EmptyNode):
        return T.NONE
    if isinstance(node, BytesNode):
        return T.BYTES
    if isinstance(node, RepeatNode):
        return T.LIST
    if isinstance(node, (StructNode, StructRefNode)):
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
        if op == ExprOp.THIS:
            yield self.root
        elif op == ExprOp.VALUE:
            yield from _alternatives(candidate)
        elif op == ExprOp.FIELD:
            yield from _alternatives(self._member(self.root, args[1]))
        elif op in (ExprOp.MEMBER, ExprOp.INDEX):
            for parent in self._references(args[0], candidate):
                if op == ExprOp.MEMBER and isinstance(parent, StructNode):
                    yield from _alternatives(self._member(parent, args[1]))
                elif op == ExprOp.INDEX and isinstance(parent, RepeatNode):
                    yield from _alternatives(parent.node)
                elif op == ExprOp.INDEX and isinstance(parent, BytesNode):
                    yield UInt8

    def validate_member(self, expr, candidate):
        parent, name = expr._args
        structs = [
            node
            for node in self._references(parent, candidate)
            if isinstance(node, StructNode)
        ]
        if structs and all(self._member(cls, name) is None for cls in structs):
            raise NameError(f'{self.root.__name__}: unknown field {expr!r}')

    def infer(self, expr, candidate=None):
        if not isinstance(expr, Expr):
            return _LITERALS.get(type(expr), T.UNKNOWN)
        op, args = expr._op, expr._args
        if op in _INTEGER_OPS:
            return T.INT
        if op in BOOLEAN_OPS:
            return T.BOOL
        if op in (ExprOp.LITERAL, ExprOp.ASSIGNED):
            return self.infer(args[0], candidate)
        if op == ExprOp.VALUE:
            return candidate_type(candidate)
        if op in (ExprOp.THIS, ExprOp.FIELD, ExprOp.MEMBER, ExprOp.INDEX):
            if op == ExprOp.MEMBER and isinstance(args[0], Expr) and args[0]._op == ExprOp.CONTEXT:
                return T.BOOL if args[1] in ('pending', 'input_absent', 'absent') else T.INT
            types = T(0)
            for node in self._references(expr, candidate):
                types |= candidate_type(node)
            return types or T.UNKNOWN
        if op == ExprOp.DIV:
            return T.FLOAT
        if op in (ExprOp.INVERT, ExprOp.NEG):
            operand = self.infer(args[0], candidate)
            if operand == T.BOOL:
                return T.BOOL if op == ExprOp.INVERT else T.INT
            return operand
        if op not in _ARITHMETIC:
            return T.UNKNOWN
        left, right = (self.infer(arg, candidate) & ~T.NONE for arg in args)
        if op in (ExprOp.BIT_AND, ExprOp.BIT_OR, ExprOp.XOR) and left == right == T.BOOL:
            return T.BOOL
        if op == ExprOp.ADD and left == right and left in (T.BYTES, T.LIST):
            return left
        if op == ExprOp.MUL:
            for sequence, count in ((left, right), (right, left)):
                if sequence in (T.BYTES, T.LIST) and count in (T.INT, T.BOOL):
                    return sequence
        if (left | right) & ~(T.INT | T.BOOL | T.FLOAT):
            return T.UNKNOWN
        return T.FLOAT if T.FLOAT in (left, right) else T.INT
