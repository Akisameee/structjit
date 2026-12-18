"""Resolve expression dependencies and types in one Struct scope."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass
from enum import Enum, Flag, auto

from ..expr import BOOLEAN_OPS, FIELD_REFS, Expr, ExprOp, rewrite, walk
from ..nodes import (
    AlignNode,
    Assert,
    BytesNode,
    ChoiceNode,
    EmptyNode,
    IntegerNode,
    Node,
    PaddingNode,
    RepeatNode,
    StructNode,
    StructRefNode,
    UInt8,
)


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


def reference(expr: object) -> Ref | None:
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


def _dependencies(expr: Expr):
    # A measurement reads a property, not the value of its field operand.
    refs: dict[Ref, None] = {}
    context = set()
    members = []
    for term in walk(expr, stop=lambda item: item._op in _PROPERTIES):
        if term._op == ExprOp.MEMBER:
            members.append(term)
        elif term._op in (ExprOp.INDEX_VAR, ExprOp.VALUE, ExprOp.POS):
            context.add(term._op)
        elif (ref := reference(term)) is not None:
            refs[ref] = None
    return tuple(refs), frozenset(context), members


def references(expr: Expr) -> tuple[Ref, ...]:
    """Recompute dependencies of a rewritten expression in first-use order."""
    return _dependencies(expr)[0]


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
    *FIELD_REFS, ExprOp.POS, ExprOp.INDEX_VAR, ExprOp.OFFSET, ExprOp.PARENT,
    ExprOp.INPUT_SIZE, ExprOp.INPUT_COUNT, ExprOp.BYTE_BITS, ExprOp.ALIGN_BITS,
)
_ARITHMETIC = (
    ExprOp.ADD, ExprOp.SUB, ExprOp.MUL, ExprOp.FLOOR_DIV, ExprOp.MOD,
    ExprOp.BIT_AND, ExprOp.BIT_OR, ExprOp.XOR, ExprOp.LSHIFT, ExprOp.RSHIFT,
)


def _alternatives(node: Node | None) -> Iterator[Node | None]:
    if isinstance(node, ChoiceNode):
        for _, child in node.branches:
            yield from _alternatives(child)
    elif isinstance(node, StructRefNode):
        yield node.target
    else:
        yield node


def candidate_type(node: Node | None) -> ExprType:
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


class ExprScope:
    """Bind once per Struct, validate the candidate and position at each use."""

    def __init__(self, root: StructNode) -> None:
        self.root = root
        self.fields = tuple(f for f in root.fields if not isinstance(f, Assert))
        self.indices = {
            f.name: i
            for i, f in enumerate(self.fields)
            if f.name is not None
        }
        self.members: dict[StructNode, dict[str, Node]] = {}
        self.parent_fields: dict[str, int] = {}
        self.bound: dict[int, tuple[Expr, tuple[Ref, ...], frozenset[ExprOp], list[Expr]]] = {}
        self.users: defaultdict[Ref, set[int]] = defaultdict(set)

    def _bind(self, term: Expr) -> Expr | None:
        op, args = term._op, term._args
        if op == ExprOp.MEMBER and args[0]._op == ExprOp.PARENT:
            name = args[1]
            slot = self.parent_fields.setdefault(name, len(self.parent_fields))
            return Expr(ExprOp.PARENT, (slot, name))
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
        if op in (ExprOp.THIS, ExprOp.PARENT):
            raise NameError(f'{op} requires a field name')
        return None

    def resolve(self, expr: int | Expr):
        return self.bound[id(expr)][0] if isinstance(expr, Expr) else expr

    def register(
        self,
        expr: object,
        index: int,
        use: str,
        depth: int,
        candidate: Node | None = None,
    ):
        if not isinstance(expr, Expr):
            return expr
        key = id(expr)
        if key not in self.bound:
            bound = rewrite(expr, self._bind)
            self.bound[key] = (bound, *_dependencies(bound))
        bound, refs, context, members = self.bound[key]
        for member in members:
            self.validate_member(member, candidate)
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
        if use in ('layout', 'assign', 'bound'):
            kind = self.infer(bound, candidate)
            if not kind & (T.INT | T.UNKNOWN):
                actual = (kind.name or 'unknown').lower()
                raise TypeError(f'{self.root.__name__}: {expr!r} must yield an integer, got {actual}')
        return bound

    def _member(self, struct: StructNode, name: str) -> Node | None:
        if struct is self.root:
            index = self.indices.get(name)
            return self.fields[index].node if index is not None else None
        if struct not in self.members:
            self.members[struct] = {
                field.name: field.node
                for field in struct.fields
                if not isinstance(field, Assert) and field.name is not None
            }
        return self.members[struct].get(name)

    def _references(self, expr: object, candidate: Node | None) -> Iterator[Node | None]:
        if not isinstance(expr, Expr):
            return
        op, args = expr._op, expr._args
        if op == ExprOp.THIS:
            yield self.root
        elif op == ExprOp.VALUE:
            yield from _alternatives(candidate)
        elif op == ExprOp.FIELD:
            yield from _alternatives(self.fields[args[0]].node)
        elif op in (ExprOp.MEMBER, ExprOp.INDEX):
            for parent in self._references(args[0], candidate):
                if op == ExprOp.MEMBER and isinstance(parent, StructNode):
                    yield from _alternatives(self._member(parent, args[1]))
                elif op == ExprOp.INDEX and isinstance(parent, RepeatNode):
                    yield from _alternatives(parent.node)
                elif op == ExprOp.INDEX and isinstance(parent, BytesNode):
                    yield UInt8

    def validate_member(self, expr: Expr, candidate: Node | None) -> None:
        parent, name = expr._args
        structs = [
            node
            for node in self._references(parent, candidate)
            if isinstance(node, StructNode)
        ]
        if structs and all(self._member(cls, name) is None for cls in structs):
            raise NameError(f'{self.root.__name__}: unknown field {expr!r}')

    def infer(self, expr: object, candidate: Node | None = None) -> ExprType:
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
