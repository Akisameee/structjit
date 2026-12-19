"""Bind names to nodes and assemble fields into Struct declarations."""

from __future__ import annotations

import operator
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from functools import partial
from os import PathLike
from typing import TYPE_CHECKING, Self, overload

from .expr import MISSING, Expr, ExprOp, rewrite, this
from .nodes import (
    AlignNode,
    Assert,
    ChoiceNode,
    ComparisonMixin,
    EmptyNode,
    InlineNode,
    Node,
    PaddingNode,
    Repetition,
    RepeatNode,
    StructNode,
    StructRefNode,
    bounds,
)
from .python import decode as decode_struct, encode as encode_struct
from .tree import tree as render_tree

if TYPE_CHECKING:
    from .llvm.compiler import CompiledDecoder, CompiledEncoder


@dataclass(frozen=True, slots=True, eq=False)
class Field(ComparisonMixin):
    name: str | None
    node: Node

    def _compare(self, key: str, other: object) -> Field:
        # Keep normal class identity comparisons on the struct type itself.
        if isinstance(self.node, StructNode):
            return self(**{key: other})
        return Field(self.name, getattr(operator, key)(self.node, other))

    def __call__(self, **options: object) -> Field:
        return Field(self.name, self.node.constrain(**options))

    def __rtruediv__(self, name: str) -> Field:
        return name / self.node

    def __or__(self, other: Field | Node) -> Field:
        other = as_field(other)
        if self.name is not None and other.name is not None and self.name != other.name:
            raise ValueError(f'incompatible choice names {self.name!r} and {other.name!r}')
        name = self.name if self.name is not None else other.name
        return Field(name, self.node | other.node)

    def __ror__(self, other: Node) -> Field:
        if not isinstance(other, Node):
            return NotImplemented
        return Field(self.name, other | self.node)

    def __mul__(self, count: Repetition) -> Field:
        return Field(self.name, self.node * count)

    def __lshift__(self, expression: int | bytes | Expr) -> Field:
        return Field(self.name, self.node << expression)

    def __matmul__(self, condition: Expr | bool) -> Field:
        return Field(self.name, self.node @ condition)

    def __and__(self, condition: Expr | bool) -> Field:
        return Field(self.name, self.node & condition)

    def __getitem__(self, limit: int | Expr | slice) -> Field:
        return Field(self.name, self.node[limit])

    def _members(self):
        return (self,) if self.name is not None else self.node._members()

    def __add__(self, other: Field | Node | Assert) -> InlineNode:
        if isinstance(other, Assert):
            return InlineNode(self._members() + (other,))
        return InlineNode(self._members() + as_field(other)._members())

    def __radd__(self, other: Node) -> InlineNode:
        if not isinstance(other, Node):
            return NotImplemented
        return InlineNode(other._members() + self._members())


def as_field(item: Field | Node) -> Field:
    if isinstance(item, Field):
        return item
    if isinstance(item, Node):
        return Field(None, item)
    raise TypeError(f'expected a Node, Field or Struct, got {item!r}')


def _bind(node: Node, named: bool) -> Node:
    """Give each complete anonymous + layout one result type."""
    if named and isinstance(node, (PaddingNode, AlignNode)):
        raise ValueError('cursor operations cannot produce field or item values')
    if isinstance(node, InlineNode):
        cls = StructNode('Inline', (Struct,), {'fields': node.fields})
        if node.assertions or node.has_default:
            return StructRefNode(
                cls, assertions=node.assertions,
                default=node.default, default_factory=node.default_factory,
            )
        return cls
    if isinstance(node, ChoiceNode):
        branches = tuple(
            (guard, _bind(child, named))
            for guard, child in node.branches
        )
        return replace(node, branches=branches)
    if isinstance(node, RepeatNode):
        return replace(node, node=_bind(node.node, True))
    return node


def _anonymous(node: Node) -> bool:
    if isinstance(node, ChoiceNode):
        return all(_anonymous(child) for _, child in node.branches)
    return isinstance(node, (EmptyNode, PaddingNode, AlignNode))


def _struct_member(term: Expr) -> Expr | None:
    """In a Struct's own bounds, value.x and this.x refer to the same field."""
    if term._op == ExprOp.MEMBER and term._args[0]._op == ExprOp.VALUE:
        return Expr(ExprOp.MEMBER, (this, term._args[1]))
    return None


class Struct(metaclass=StructNode):
    fields: Sequence[Field | Assert | Node] = ()
    min_len: int | Expr | None = None
    max_len: int | Expr | None = None
    _bounds = ()
    _reserved_names: frozenset[str] = frozenset()
    if TYPE_CHECKING:
        _encoder: CompiledEncoder | None
        _decoder: CompiledDecoder | None
    _encoder = _decoder = None
    _encode_graph = _decode_graph = _analysis = None

    def __init_subclass__(cls) -> None:
        super().__init_subclass__()
        if 'layers' in vars(cls):
            raise TypeError(f'{cls.__name__}: declare fields instead of layers')
        fields: list[Field | Assert] = []
        names = set()
        cls._reserved_names = frozenset(
            name
            for base in cls.__mro__
            for name in vars(base)
        )
        reserved = cls._reserved_names.union(vars(Expr))
        for item in cls.fields:
            if isinstance(item, Assert):
                fields.append(item)
                continue
            field = as_field(item)
            name = field.name
            if _anonymous(field.node):
                if name is not None:
                    raise ValueError('cursor operations cannot have names')
            elif not isinstance(name, str) or not name.isidentifier() or name in names:
                raise ValueError(f'{cls.__name__}: invalid or duplicate name {name!r}')
            elif name in reserved:
                raise ValueError(f'{cls.__name__}: field {name!r} conflicts with a class attribute')
            else:
                names.add(name)
            fields.append(Field(name, _bind(field.node, name is not None)))
        cls.fields = tuple(fields)
        cls._bounds = bounds(
            rewrite(cls.min_len, _struct_member),
            rewrite(cls.max_len, _struct_member),
        )
        # Never inherit a parent's compiled layout, even if it is decorated later.
        cls._encoder = cls._decoder = None
        cls._encode_graph = cls._decode_graph = cls._analysis = None

    def __init__(self, /, **kwargs: object) -> None:
        cls = type(self)
        if not cls._reserved_names.isdisjoint(kwargs):
            name = next(key for key in kwargs if key in cls._reserved_names)
            raise TypeError(f'{cls.__name__}: argument {name!r} conflicts with a class attribute')
        for field in cls.fields:
            if not isinstance(field, Field):
                continue
            if field.name is None or field.name in kwargs:
                continue
            if field.node.default_factory is not MISSING:
                setattr(self, field.name, field.node.default_factory())
            elif field.node.default is not MISSING:
                setattr(self, field.name, field.node.default)
        vars(self).update(kwargs)

    def __repr__(self):
        attrs = ', '.join(f'{k}={v!r}' for k, v in vars(self).items())
        return f'{type(self).__name__}({attrs})'

    @classmethod
    def tree(cls) -> str:
        return render_tree(cls)

    @classmethod
    def decode(cls, data: bytes | bytearray | memoryview) -> Self:
        return decode_struct(cls, data)

    def decode_into(self, data: bytes | bytearray | memoryview) -> None:
        vars(self).update(vars(type(self).decode(data)))

    def encode(self) -> bytes:
        return encode_struct(self)

    def __bytes__(self) -> bytes:
        return type(self).encode(self)


@overload
def complie_struct[S: Struct](
    cls: type[S],
    *,
    directory: str | PathLike[str] | None = None,
) -> type[S]: ...


@overload
def complie_struct[S: Struct](
    *,
    directory: str | PathLike[str] | None = None,
) -> Callable[[type[S]], type[S]]: ...


def complie_struct(
    cls: type[Struct] | None = None,
    *,
    directory: str | PathLike[str] | None = None,
) -> type[Struct] | Callable[[type[Struct]], type[Struct]]:
    """Compile both directions at decoration time, only for this Struct class."""
    if cls is None:
        return partial(complie_struct, directory=directory)

    from .llvm import compile_decoder, compile_encoder

    # Publish the methods only after both directions have compiled successfully.
    encoder = compile_encoder(cls, directory=directory)
    decoder = compile_decoder(cls, directory=directory)

    def encode(self: Struct) -> bytes:
        codec = type(self)._encoder
        return encode_struct(self) if codec is None else codec.encode(self)

    def decode(owner: type[Struct], data: bytes | bytearray | memoryview) -> Struct:
        if owner._decoder is None:
            return decode_struct(owner, data)
        if isinstance(data, (bytearray, memoryview)):
            data = bytes(data)
        return owner._decoder.decode(data)

    cls._encoder = encoder
    cls._decoder = decoder
    setattr(cls, 'encode', encode)
    setattr(cls, 'decode', classmethod(decode))
    return cls
