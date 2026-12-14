"""Declaration-free search instructions, control flow and result layout."""

from dataclasses import dataclass
from enum import Enum, auto

from .expr import Expr


class OpType(Enum):
    ENTER = auto()
    LEAVE = auto()
    READ = auto()
    WRITE = auto()
    INIT = auto()
    FINISH = auto()
    CALL = auto()
    RESUME = auto()
    RETURN = auto()


class Role(Enum):
    FIELD = auto()
    BRANCH = auto()
    ITEM = auto()


class WireType(Enum):
    INTEGER = auto()
    BYTES = auto()
    EMPTY = auto()
    ALIGN = auto()
    PADDING = auto()


class ResultType(Enum):
    INTEGER = auto()
    BYTES = auto()
    NONE = auto()
    STRUCT = auto()
    CHOICE = auto()
    LIST = auto()


@dataclass(frozen=True, slots=True)
class Wire:
    """Static format of a primitive. Dynamic operands are evaluated at the op."""

    type: WireType
    bits: int = 0
    signed: bool = False
    endian: str = 'big'
    checked: bool = False

    def describe(self, inputs):
        if self.type is WireType.INTEGER:
            label = 'Int' if self.signed else 'UInt'
            return f'{label}{self.bits}' + (' little' if self.endian == 'little' else '')
        if self.type is WireType.EMPTY:
            return 'Empty'
        return f'{self.type.name.title()}({inputs[0]!r})'


@dataclass(frozen=True, slots=True)
class Result:
    """Indexed by site id. Parts are branch or list item ids, target is a child graph."""

    type: ResultType
    parts: tuple[int, ...] = ()
    target: int | None = None
    scalar: bool = False


@dataclass(frozen=True, slots=True)
class Site:
    id: int
    role: Role
    index: int
    name: str | None = None
    has_default: bool = False


@dataclass(frozen=True, slots=True)
class Op:
    type: OpType
    site: Site | None = None
    inputs: tuple = ()
    wire: Wire | None = None


@dataclass(frozen=True, slots=True)
class Edge:
    target: int
    guard: Expr | None = None
    commit: bool = False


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
    results: tuple[Result, ...]
    children: tuple[str, ...]
    entry: int = 0

    def __str__(self):
        direction = 'encode' if self.encoding else 'decode'
        lines = [f'{direction} {self.name}']
        for i, block in enumerate(self.blocks):
            lines.append(f'B{i}')
            for op in block.ops:
                label = op.type.name
                site = op.site
                if op.type in (OpType.CALL, OpType.RESUME):
                    label += ' ' + self.children[self.results[site.id].target]
                elif op.wire is not None:
                    label += ' ' + op.wire.describe(op.inputs)
                elif op.type is OpType.INIT:
                    label += f' Repeat{op.inputs!r}'
                elif op.type is OpType.ENTER:
                    if site.role is Role.FIELD:
                        label += ' ' + (site.name or '_')
                    elif site.role is Role.BRANCH:
                        label += f' branch {site.index}'
                    else:
                        label += ' item'
                if site is not None:
                    label += f' @{site.id}'
                lines.append('    ' + label)
            for edge in block.edges:
                guard = edge.guard
                label = f'    -> B{edge.target}'
                if guard is not None:
                    label += f' if {guard!r}'
                lines.append(label + (' commit' if edge.commit else ''))
        return '\n'.join(lines)


def graph(cls, *, encoding=False):
    from .lower import bind_graph

    return bind_graph(cls, encoding=encoding).graph
