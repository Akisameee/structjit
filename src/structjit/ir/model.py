"""Declaration-free search instructions, control flow and result layout."""

from dataclasses import dataclass
from enum import Enum, auto

from ..analysis.constraints import Constraints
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


@dataclass(frozen=True, slots=True)
class Op:
    type: OpType
    site: Site | None = None
    inputs: tuple = ()
    wire: Wire | None = None
    origin: str | None = None

    def __post_init__(self):
        if self.type is OpType.SET:
            target, source = self.inputs
            if not isinstance(target, Expr) or target._op not in (ExprOp.VALUE, ExprOp.BUFFER):
                raise TypeError('SET requires a writable value or buffer')
            if not isinstance(source, Expr):
                raise TypeError('SET source must be an expression')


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
                site, wire = op.site, op.wire
                if site is None:
                    lines.append('    ' + label)
                    continue
                if op.type in (OpType.CALL, OpType.RESUME):
                    label += ' ' + self.children[self.child_index(site)]
                elif op.type is OpType.SET:
                    target, source = op.inputs
                    label += f' {target!r} ← {source!r}'
                    if wire and (wire.signed or wire.endian != 'big'):
                        label += f' [{wire.describe(())}]'
                elif wire is not None:
                    if op.type is OpType.ADVANCE and wire.type is WireType.INTEGER:
                        label += f' {wire.bits}'
                    else:
                        label += ' ' + wire.describe(op.inputs)
                elif op.type is OpType.INIT:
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
