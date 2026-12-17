"""Search graph construction and instructions."""

from ..analysis.domain import Result, ResultType
from ..nodes import StructNode
from .lower import bind_graph
from .model import Block, DefaultType, Edge, Graph, Op, OpType, Role, Site, Wire, WireType

__all__ = [
    'Block', 'DefaultType', 'Edge', 'Graph', 'Op', 'OpType', 'Result', 'ResultType', 'Role',
    'Site', 'Wire', 'WireType', 'bind_graph', 'graph',
]


def graph(cls: StructNode, *, encoding: bool = False) -> Graph:
    return bind_graph(cls, encoding=encoding).graph
