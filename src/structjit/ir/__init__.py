"""Search graph construction and instructions."""

from ..analysis.domain import Result, ResultType
from ..nodes import StructNode
from .lower import bind_graph
from .model import (
    AdvanceOp, InitOp, Op, OpType, ReturnOp, SetOp, SiteOp,
    Block, DefaultType, Edge, Graph, Role, Site, Wire, WireType,
)

__all__ = [
    'AdvanceOp', 'Block', 'DefaultType', 'Edge', 'Graph', 'InitOp', 'Op', 'OpType', 'Result',
    'ResultType', 'ReturnOp', 'Role', 'SetOp', 'Site', 'SiteOp', 'Wire', 'WireType',
    'bind_graph', 'graph',
]


def graph(cls: StructNode, *, encoding: bool = False) -> Graph:
    return bind_graph(cls, encoding=encoding).graph
