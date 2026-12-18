"""Declaration-free search instructions, control flow and result layout."""

from dataclasses import dataclass
from enum import Enum, auto
from typing import ClassVar, Literal, get_args

from ..analysis.constraints import Constraints, RepeatBounds
from ..analysis.domain import Result, Shape
from ..expr import Expr, ExprOp
from ..nodes import Endian


class OpType(Enum):
    ENTER = auto()
    LEAVE = auto()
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


SiteOpType = Literal[OpType.ENTER, OpType.LEAVE, OpType.FINISH, OpType.CALL, OpType.RESUME]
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
    wire: Wire
    inputs: tuple[Expr, Expr]
    origin: str | None = None

    def __post_init__(self) -> None:
        target, source = self.inputs
        if not isinstance(target, Expr) or target._op not in (ExprOp.VALUE, ExprOp.BUFFER):
            raise TypeError('SET requires a writable value or buffer')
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
                    target = self.child_index(site)
                    label += ' ' + self.children[target]
                    if args := self.arguments[target]:
                        label += '(' + ', '.join(f'this.{self.fields[j].name}' for j in args) + ')'
                elif isinstance(op, SetOp):
                    target, source = op.inputs
                    label += f' {target!r} ← {source!r}'
                    if op.wire.signed or op.wire.endian != 'big':
                        label += f' [{op.wire.describe(())}]'
                elif isinstance(op, AdvanceOp):
                    if op.wire.type is WireType.INTEGER:
                        label += f' {op.wire.bits}'
                    else:
                        label += ' ' + op.wire.describe(op.inputs)
                elif isinstance(op, InitOp):
                    label += f' Repeat{op.inputs!r}'
                elif op.type is OpType.ENTER:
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
