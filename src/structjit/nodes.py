"""Immutable operations. Only a Field binds a node to a name."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import InitVar, dataclass, field, replace
from typing import TYPE_CHECKING, Any, Literal

from .expr import MISSING, Expr, ExprOp, conjunction, structural_key, value

if TYPE_CHECKING:
    from .analysis.binding import StructAnalysis
    from .fields import Field


type Endian = Literal['big', 'little']
type Repetition = int | Expr | Repeat | _Optional


def size(n: int | Expr, minimum: int = 0) -> int | Expr:
    if isinstance(n, Expr):
        return n
    if type(n) is not int:
        raise TypeError(f'expected integer or expression, got {n!r}')
    if n < minimum:
        raise ValueError(f'expected integer >= {minimum}, got {n!r}')
    return n


@dataclass(frozen=True, slots=True, eq=False)
class Repeat:
    minimum: int | Expr
    maximum: int | Expr | None = None

    def __post_init__(self):
        size(self.minimum)
        if self.maximum is not None:
            size(self.maximum)
            if (
                isinstance(self.minimum, int)
                and isinstance(self.maximum, int)
                and self.minimum > self.maximum
            ):
                raise ValueError('inverted repetition bounds')


MANY = Repeat(0)
SOME = Repeat(1)


class _Optional:
    __slots__ = ()


OPTIONAL = _Optional()


@dataclass(frozen=True, slots=True, eq=False)
class Assert:
    expr: Expr | bool | int
    kind: str = 'match'

    def __eq__(self, other: object):
        return isinstance(other, Assert) and structural_key(self) == structural_key(other)

    def __hash__(self):
        return hash(structural_key(self))


def bounds(min_len: int | Expr | None, max_len: int | Expr | None) -> tuple[Assert, ...]:
    return tuple(
        Assert(size(limit), kind)
        for kind, limit in (('min_len', min_len), ('max_len', max_len))
        if limit is not None
    )


_COMPARISONS = {
    'eq': ExprOp.EQ, 'ne': ExprOp.NE, 'lt': ExprOp.LT,
    'le': ExprOp.LE, 'gt': ExprOp.GT, 'ge': ExprOp.GE,
}


class ComparisonMixin:
    __slots__ = ()

    if TYPE_CHECKING:
        def __call__(self, **options: Any) -> object: ...

    def _compare(self, key: str, other: object):
        return self(**{key: other})

    def __bool__(self):
        raise TypeError('use separate field constraints instead of chained comparisons')

    def __hash__(self):
        return hash(structural_key(self))

    def __eq__(self, other: object):
        if isinstance(other, (ComparisonMixin, Node)):
            return structural_key(self) == structural_key(other)
        return self._compare('eq', other)

    def __ne__(self, other: object):
        if isinstance(other, (ComparisonMixin, Node)):
            return structural_key(self) != structural_key(other)
        return self._compare('ne', other)

    def __lt__(self, other: object):
        return self._compare('lt', other)

    def __le__(self, other: object):
        return self._compare('le', other)

    def __gt__(self, other: object):
        return self._compare('gt', other)

    def __ge__(self, other: object):
        return self._compare('ge', other)


class _NodeMeta(type):
    """Apply declaration constraints after construction, just like node(match=...)."""

    def __call__(cls, /, *args: object, **kwargs: object):
        constraints = {
            key: kwargs.pop(key)
            for key in tuple(kwargs)
            if key in _COMPARISONS or key in ('when', 'match', 'min_len', 'max_len')
        }
        node = super().__call__(*args, **kwargs)
        if node.default_factory is not MISSING:
            if not callable(node.default_factory):
                raise TypeError('default_factory must be callable')
            if node.default is not MISSING:
                raise ValueError('default and default_factory are mutually exclusive')
        if node.assign is not MISSING:
            if node.has_default:
                raise ValueError('default, default_factory and assign are mutually exclusive')
            if isinstance(node, IntegerNode):
                if not isinstance(node.assign, (int, Expr)):
                    raise TypeError('integer assignment requires an integer or Expr')
            elif not (isinstance(node, BytesNode) and isinstance(node.assign, bytes)):
                raise TypeError('assignment requires an integer field or a bytes constant')
        return node(**constraints) if constraints else node


class Node:
    """An operation shared by immutable node instances and Struct classes."""

    __slots__ = ()
    assertions: tuple[Assert, ...] = ()
    default = MISSING
    default_factory: Callable[[], object] = MISSING
    assign = MISSING

    @property
    def has_default(self):
        return self.default is not MISSING or self.default_factory is not MISSING

    def __lshift__(self, expression: int | bytes | Expr):
        return self.constrain(assign=expression)

    if TYPE_CHECKING:
        def __call__(self, **options: Any) -> object: ...

    def constrain(self, **options: Any):
        return self(**options)

    def __rtruediv__(self, name: str) -> Field:
        if not isinstance(name, str):
            return NotImplemented
        # Field imports node types to bind Struct declarations.
        from .fields import Field

        return Field(name, self)

    def __or__(self, other: Node):
        if not isinstance(other, Node):
            return NotImplemented
        return ChoiceNode.make(self._branches() + other._branches())

    def _branches(self):
        return ((None, self),)

    def __matmul__(self, condition: Expr | bool):
        return ChoiceNode.make(((condition, self),))

    def __and__(self, condition: Expr | bool):
        return self.constrain(match=condition)

    def __mul__(self, count: Repetition):
        if isinstance(count, _Optional):
            return ChoiceNode(((None, self), (None, EmptyNode())), optional=True)
        if not isinstance(count, Repeat):
            count = Repeat(count, count)
        return RepeatNode(self, count.minimum, count.maximum)

    def __getitem__(self, limit: int | Expr | slice):
        if not isinstance(limit, slice):
            limit = slice(limit, limit)
        if limit.step is not None:
            raise ValueError('byte bounds do not support a step')
        return self.constrain(min_len=limit.start, max_len=limit.stop)

    def __add__(self, other: Node | Assert):
        if isinstance(other, Assert):
            return InlineNode(self._members() + (other,))
        if not isinstance(other, Node):
            return NotImplemented
        return InlineNode(self._members() + other._members())

    def _members(self):
        return (self,)


@dataclass(frozen=True, slots=True, eq=False, kw_only=True)
class _ValueNode(Node, ComparisonMixin, metaclass=_NodeMeta):
    if TYPE_CHECKING:
        # _NodeMeta consumes these constructor arguments before the dataclass initializer.
        when: InitVar[Expr | bool | None] = None
        match: InitVar[Expr | bool | None] = None
        min_len: InitVar[int | Expr | None] = None
        max_len: InitVar[int | Expr | None] = None
        eq: InitVar[object] = MISSING
        ne: InitVar[object] = MISSING
        lt: InitVar[object] = MISSING
        le: InitVar[object] = MISSING
        gt: InitVar[object] = MISSING
        ge: InitVar[object] = MISSING

    assertions: tuple[Assert, ...] = ()
    default: object = MISSING
    default_factory: Callable[[], object] = MISSING
    assign: object = MISSING

    def __call__(
        self,
        *,
        when: Expr | bool | None = None,
        match: Expr | bool | None = None,
        min_len: int | Expr | None = None,
        max_len: int | Expr | None = None,
        default: object = MISSING,
        default_factory: Callable[[], object] = MISSING,
        assign: int | bytes | Expr = MISSING,
        **options: Any,
    ):
        changes: dict[str, Any] = {}
        checks = list(self.assertions)
        if match is not None:
            checks.append(Assert(match))
        for key, operand in options.items():
            if key not in _COMPARISONS:
                raise TypeError(f'unknown field option {key!r}')
            checks.append(Assert(Expr(_COMPARISONS[key], (value, operand))))
        if assign is not MISSING:
            if self.assign is not MISSING:
                raise ValueError('duplicate assignment')
            changes['assign'] = assign
        if default is not MISSING:
            changes['default'] = default
        if default_factory is not MISSING:
            changes['default_factory'] = default_factory
        checks.extend(bounds(min_len, max_len))
        node = replace(self, assertions=tuple(checks), **changes)
        return node if when is None else node @ when


@dataclass(frozen=True, slots=True, eq=False)
class IntegerNode(_ValueNode):
    bits: int
    endian: Endian = field(default='big', kw_only=True)
    signed = False

    def __post_init__(self):
        if type(self.bits) is not int:
            raise TypeError('integer width must be a fixed number of bits')
        size(self.bits, 1)
        if self.endian not in ('little', 'big'):
            raise ValueError('endian must be big or little')

    def __call__(self, *, endian: Endian = MISSING, **options: Any):
        node = self if endian is MISSING else replace(self, endian=endian)
        return _ValueNode.__call__(node, **options) if options else node


class UIntNode(IntegerNode):
    __slots__ = ()
    signed = False


class IntNode(IntegerNode):
    __slots__ = ()
    signed = True


UInt8, UInt16, UInt32, UInt64 = UIntNode(8), UIntNode(16), UIntNode(32), UIntNode(64)
Int8, Int16, Int32, Int64 = IntNode(8), IntNode(16), IntNode(32), IntNode(64)


@dataclass(frozen=True, slots=True, eq=False)
class BytesNode(_ValueNode):
    length: int | Expr

    def __post_init__(self):
        size(self.length)


@dataclass(frozen=True, slots=True, eq=False)
class PaddingNode(_ValueNode):
    bits: int | Expr

    def __post_init__(self):
        size(self.bits)


@dataclass(frozen=True, slots=True, eq=False)
class AlignNode(_ValueNode):
    unit: int | Expr

    def __post_init__(self):
        size(self.unit, 1)


@dataclass(frozen=True, slots=True, eq=False)
class EmptyNode(_ValueNode):
    pass


@dataclass(frozen=True, slots=True, eq=False)
class ChoiceNode(_ValueNode):
    branches: tuple[tuple[Expr | bool | None, Node], ...]
    optional: bool = False

    @classmethod
    def make(cls, branches: tuple[tuple[Expr | bool | None, Node], ...]) -> ChoiceNode:
        if branches[-1][0] is not None:
            branches += ((None, EmptyNode()),)
        return cls(branches)

    def _branches(self):
        if self.optional or self.assertions or self.has_default:
            return super(ChoiceNode, self)._branches()
        # Adding another alternative replaces the implicit else.
        if isinstance(self.branches[-1][1], EmptyNode):
            return self.branches[:-1]
        return self.branches

    def __matmul__(self, condition: Expr | bool):
        branches = self._branches()
        if len(branches) == 1 and branches[0][0] is not None:
            guard, child = branches[0]
            return child @ conjunction(guard, condition)
        return super(ChoiceNode, self).__matmul__(condition)

    def __call__(self, **options: Any):
        # A guarded field keeps its guard even when further constrained.
        branches = self._branches()
        if len(branches) == 1 and branches[0][0] is not None:
            guard, child = branches[0]
            when = options.pop('when', None)
            if when is not None:
                guard = conjunction(guard, when)
            return child.constrain(**options) @ guard
        return super(ChoiceNode, self).__call__(**options)


@dataclass(frozen=True, slots=True, eq=False)
class RepeatNode(_ValueNode):
    node: Node
    minimum: int | Expr
    maximum: int | Expr | None


class StructNode(Node, type):
    """The structure class itself participates in node expressions."""

    if TYPE_CHECKING:
        fields: tuple[Field | Assert, ...]
        _bounds: tuple[Assert, ...]
        _analysis: StructAnalysis | None

    def __setattr__(cls, name: str, value: object) -> None:
        if name in ('fields', 'min_len', 'max_len') and '_bounds' in vars(cls):
            raise AttributeError(f'{cls.__name__}.{name} is frozen, declare a subclass')
        super().__setattr__(name, value)

    def __delattr__(cls, name: str) -> None:
        if name in ('fields', 'min_len', 'max_len'):
            raise AttributeError(f'{cls.__name__}.{name} is frozen, declare a subclass')
        super().__delattr__(name)

    def constrain(cls, **options: Any):
        when = options.pop('when', None)
        node = StructRefNode(cls)(**options) if options else cls
        return node if when is None else node @ when


@dataclass(frozen=True, slots=True, eq=False)
class StructRefNode(_ValueNode):
    """A constraint local to one reference, evaluated in its parent's scope."""

    target: StructNode


@dataclass(frozen=True, slots=True, eq=False)
class InlineNode(_ValueNode):
    """Unbound + expression. Struct binds the completed group to one class."""

    fields: tuple[Node | Field | Assert, ...]

    def _members(self):
        if not self.assertions and not self.has_default:
            return self.fields
        return super(InlineNode, self)._members()
