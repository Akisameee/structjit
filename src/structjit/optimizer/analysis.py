"""Locate insertion points in an execution graph. Facts belong to the declaration."""

from ..constraints import Facts
from ..ir import Graph, OpType


class Index:
    def __init__(self, plan):
        self.plan = plan
        self.leaves = {}
        self.inits = {}
        for number, block in enumerate(plan.blocks):
            for offset, op in enumerate(block.ops):
                if op.type is OpType.LEAVE:
                    self.leaves[op.site.id] = (number, offset)
                elif op.type is OpType.INIT:
                    self.inits[op.site.id] = (number, offset)


def analyze(plan: Graph, *, children=None) -> Facts:
    return plan.constraints.solve(children)
