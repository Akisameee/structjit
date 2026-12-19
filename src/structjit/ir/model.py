"""Declaration-free search instructions, control flow and result layout."""

from dataclasses import dataclass
from enum import Enum, auto
from typing import ClassVar, Literal, get_args

from ..analysis.constraints import Constraints, RepeatBounds
from ..analysis.domain import Result, Shape
from ..expr import Attr, Expr, ExprOp, pos
from ..nodes import Endian


class OpType(Enum):
    INPUT = auto()
    APPEND = auto()
    ADVANCE = auto()
    SET = auto()
    INIT = auto()
    FINISH = auto()
    CALL = auto()
    RESUME = auto()
    RETURN = auto()


class Role(Enum):
    FIELD = auto()
    BRANCH = auto()
    ITEM = auto()


class DefaultType(Enum):
    NONE = auto()
    VALUE = auto()
    FACTORY = auto()


class WireType(Enum):
    INTEGER = auto()
    BYTES = auto()
    EMPTY = auto()
    ALIGN = auto()
    PADDING = auto()


@dataclass(frozen=True, slots=True)
class Wire:
    """Static format of a primitive. Dynamic operands are evaluated at the op."""

    type: WireType
    bits: int = 0
    signed: bool = False
    endian: Endian = 'big'
    checked: bool = False

    def width(self, inputs: tuple) -> int | Expr:
        if self.type is WireType.INTEGER:
            return self.bits
        if self.type is WireType.BYTES:
            return Expr(ExprOp.BYTE_BITS, inputs)
        if self.type is WireType.ALIGN:
            return Expr(ExprOp.ALIGN_BITS, inputs)
        return inputs[0]

    def describe(self, inputs: tuple) -> str:
        if self.type is WireType.INTEGER:
            label = 'Int' if self.signed else 'UInt'
            return f'{label}{self.bits}' + (' little' if self.endian == 'little' else '')
        if self.type is WireType.EMPTY:
            return 'Empty'
        label = self.type.name.title()
        return f'{label}({inputs[0]!r})' if inputs else label


@dataclass(frozen=True, slots=True)
class Site:
    id: int
    role: Role
    index: int
    name: str | None = None
    default_type: DefaultType = DefaultType.NONE
    parent: int | None = None

    def var(self, attr: Attr) -> Expr:
        """Each use of a declaration has its own namespace within the Struct."""
        return Expr(ExprOp.VAR, (self.id, attr))

    @property
    def value(self) -> Expr:
        return self.var(Attr.VALUE)

    @property
    def input(self) -> Expr:
        return self.var(Attr.INPUT)

    @property
    def start(self) -> Expr:
        return self.var(Attr.START)

    @property
    def bits(self) -> Expr:
        return Expr(ExprOp.BITSIZEOF, (self.start, pos))

    @property
    def i(self) -> Expr:
        return self.var(Attr.INDEX)

    @property
    def branch(self) -> Expr:
        return self.var(Attr.BRANCH)


SiteOpType = Literal[OpType.INPUT, OpType.APPEND, OpType.FINISH, OpType.CALL, OpType.RESUME]
_SITE_TYPES = get_args(SiteOpType)


@dataclass(frozen=True, slots=True)
class SiteOp:
    type: SiteOpType
    site: Site
    inputs: ClassVar[tuple[()]] = ()
    origin: ClassVar[None] = None

    def __post_init__(self) -> None:
        if self.type not in _SITE_TYPES:
            raise TypeError(f'invalid SiteOp type: {self.type!r}')


@dataclass(frozen=True, slots=True)
class SetOp:
    type: ClassVar[Literal[OpType.SET]] = OpType.SET
    site: Site
    wire: Wire | None
    inputs: tuple[Expr, Expr]
    origin: str | None = None

    def __post_init__(self) -> None:
        target, source = self.inputs
        if not isinstance(target, Expr) or target._op not in (ExprOp.VAR, ExprOp.BUFFER):
            raise TypeError('SET requires a writable variable or buffer')
        if target._op == ExprOp.VAR:
            site, attr = target._args
            if site != self.site.id or attr is Attr.INPUT:
                raise TypeError('SET requires a writable variable of its site')
        if not isinstance(source, Expr):
            raise TypeError('SET source must be an expression')


@dataclass(frozen=True, slots=True)
class AdvanceOp:
    type: ClassVar[Literal[OpType.ADVANCE]] = OpType.ADVANCE
    site: Site
    wire: Wire
    inputs: tuple[()] | tuple[int | Expr] = ()
    origin: str | None = None


@dataclass(frozen=True, slots=True)
class InitOp:
    type: ClassVar[Literal[OpType.INIT]] = OpType.INIT
    site: Site
    inputs: RepeatBounds
    origin: str | None = None


@dataclass(frozen=True, slots=True)
class ReturnOp:
    type: ClassVar[Literal[OpType.RETURN]] = OpType.RETURN
    inputs: ClassVar[tuple[()]] = ()
    origin: ClassVar[None] = None


type Op = SiteOp | SetOp | AdvanceOp | InitOp | ReturnOp


@dataclass(frozen=True, slots=True)
class Edge:
    target: int
    guard: Expr | None = None
    commit: bool = False
    origin: str | None = None


@dataclass(frozen=True, slots=True)
class Block:
    ops: tuple[Op, ...]
    edges: tuple[Edge, ...]


@dataclass(frozen=True, slots=True)
class Graph:
    name: str
    encoding: bool
    blocks: tuple[Block, ...]
    fields: tuple[Site, ...]
    sites: tuple[Site, ...]
    # Boundaries in the original graph for placing guards after a field or item.
    ends: tuple[tuple[int, int], ...]
    children: tuple[str, ...]
    parent_fields: tuple[str, ...]
    # For each child, the local field indices to pass in its parent_fields order.
    arguments: tuple[tuple[int, ...], ...]
    constraints: Constraints
    loop_limits: tuple[tuple[int, str, Expr | int], ...]
    entry: int = 0

    @property
    def results(self) -> tuple[Result, ...]:
        return self.constraints.results

    @property
    def shapes(self) -> tuple[Shape, ...]:
        return self.constraints.shapes

    def child_index(self, site: Site) -> int:
        target = self.results[site.id].target
        assert target is not None
        return target

    def __str__(self) -> str:
        direction = 'encode' if self.encoding else 'decode'
        lines = [f'{direction} {self.name}']
        for i, block in enumerate(self.blocks):
            lines.append(f'B{i}')
            for op in block.ops:
                label = op.type.name
                if isinstance(op, ReturnOp):
                    lines.append('    ' + label)
                    continue
                site = op.site
                if op.type in (OpType.CALL, OpType.RESUME):
                    child = self.child_index(site)
                    label += ' ' + self.children[child]
                    if args := self.arguments[child]:
                        label += '(' + ', '.join(f'this.{self.fields[j].name}' for j in args) + ')'
                elif isinstance(op, SetOp):
                    target, source = op.inputs
                    label += f' {target!r} ← {source!r}'
                    if op.wire and (op.wire.signed or op.wire.endian != 'big'):
                        label += f' [{op.wire.describe(())}]'
                elif isinstance(op, AdvanceOp):
                    if op.wire.type is WireType.INTEGER:
                        label += f' {op.wire.bits}'
                    else:
                        label += ' ' + op.wire.describe(op.inputs)
                elif isinstance(op, InitOp):
                    label += f' Repeat{op.inputs!r}'
                elif op.type is OpType.INPUT:
                    if site.role is Role.FIELD:
                        label += ' ' + (site.name or '_')
                    elif site.role is Role.BRANCH:
                        label += f' branch {site.index}'
                    else:
                        label += ' item'
                lines.append(f'    {label} @{site.id}')
            for edge in block.edges:
                guard = edge.guard
                label = f'    -> B{edge.target}'
                if guard is not None:
                    label += f' if {guard!r}'
                lines.append(label + (' commit' if edge.commit else ''))
        return '\n'.join(lines)
