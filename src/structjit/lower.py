"""Translate declarations into search IR and keep process-local bindings separate."""

from dataclasses import dataclass

from .expr import MISSING, Expr
from .ir import Block, Edge, Graph, Op, OpType, Result, ResultType, Role, Site, Wire, WireType
from .nodes import (
    AlignNode,
    Assert,
    BytesNode,
    ChoiceNode,
    EmptyNode,
    IntegerNode,
    PaddingNode,
    RepeatNode,
    StructNode,
    StructRefNode,
)

ctx = Expr('ctx')


def _condition(expr):
    return expr if isinstance(expr, Expr) else Expr('literal', (expr,))


@dataclass(frozen=True, slots=True)
class BoundGraph:
    graph: Graph
    root: type
    children: tuple[type, ...]
    defaults: dict[int, object]


def bind_graph(cls, *, encoding=False):
    """Cache the graph and its local class/default bindings together."""
    key = '_encode_graph' if encoding else '_decode_graph'
    cached = vars(cls).get(key)
    if cached is not None:
        fields, bounds, plan = cached
        if fields is cls.fields and bounds is cls._bounds:
            return plan
    plan = _Builder(cls, encoding).build()
    setattr(cls, key, (cls.fields, cls._bounds, plan))
    return plan


class _Builder:
    def __init__(self, root, encoding):
        self.root = root
        self.encoding = encoding
        self.names = {}
        self.children = {}
        self.ops = []
        self.edges = {}
        self.fields = []
        self.results = []
        self.defaults = {}
        self.path = []

    def block(self):
        self.ops.append([])
        return len(self.ops) - 1

    def link(self, source, *edges):
        assert source not in self.edges
        self.edges[source] = edges

    def bind(self, expr, candidate=None):
        if not isinstance(expr, Expr):
            return expr
        if expr._op == 'value' and candidate is not None:
            return Expr('value', (candidate,))
        if expr._op == 'i':
            for depth, site in enumerate(reversed(self.path)):
                if site.role is Role.ITEM:
                    return Expr('i', (depth,))
        if expr._op == '.' and expr._args[0]._op == 'this':
            name = expr._args[1]
            if name in self.names:
                return Expr('field', (self.names[name], name))
        return Expr(expr._op, tuple(self.bind(arg, candidate) for arg in expr._args))

    def build(self):
        if hasattr(self.root, 'next'):
            raise NotImplementedError(f'{self.root.__name__}.next is no longer supported')
        at = self.block()
        for field in self.root.fields:
            if isinstance(field, Assert):
                at = self.checks(at, (field,))
                continue
            index = len(self.fields)
            at = self.lower(at, field.node, Role.FIELD, index, name=field.name)
            if field.name is not None:
                self.names[field.name] = index
        # -1 denotes the enclosing Struct, outside the table of local sites.
        at = self.checks(at, self.root._bounds, -1)
        self.ops[at].append(Op(OpType.RETURN))
        blocks = tuple(
            Block(tuple(ops), self.edges.get(i, ()))
            for i, ops in enumerate(self.ops)
        )
        plan = Graph(
            self.root.__name__, self.encoding, blocks, tuple(self.fields),
            tuple(self.results), tuple(cls.__name__ for cls in self.children),
        )
        return BoundGraph(plan, self.root, tuple(self.children), self.defaults)

    def checks(self, at, assertions, candidate=None, *, skip_absent=False):
        for assertion in assertions:
            expr = self.bind(assertion.expr, candidate)
            if assertion.kind != 'match':
                expr = Expr(assertion.kind, (ctx.size_bits, expr))
            if skip_absent:
                expr = Expr('or', (ctx.absent, expr))
            after = self.block()
            self.link(at, Edge(after, _condition(expr)))
            at = after
        return at

    def lower(self, at, node, role, index=0, *, name=None, progress=False):
        if not isinstance(node, StructNode) and hasattr(type(node), 'next'):
            raise NotImplementedError(f'{type(node).__name__}.next is no longer supported')
        has_default = self.encoding and node.default is not MISSING
        site = Site(len(self.results), role, index, name, has_default)
        self.results.append(None)
        if has_default:
            self.defaults[site.id] = node.default
        if role is Role.FIELD:
            self.fields.append(site)
        self.path.append(site)
        self.ops[at].append(Op(OpType.ENTER, site))
        if isinstance(node, ChoiceNode):
            at, result = self.choice(at, node)
        elif isinstance(node, RepeatNode):
            at, result = self.repeat(at, site, node)
        elif isinstance(node, (StructNode, StructRefNode)):
            target = node.target if isinstance(node, StructRefNode) else node
            child = self.children.setdefault(target, len(self.children))
            at = self.call(at, site)
            result = Result(ResultType.STRUCT, target=child)
        else:
            result = self.primitive(at, site, node)
        self.results[site.id] = result
        candidate = None if isinstance(node, EmptyNode) else site.id
        at = self.checks(
            at, node.assertions, candidate, skip_absent=isinstance(node, ChoiceNode),
        )
        self.path.pop()
        if progress:
            append = self.block()
            self.link(at, Edge(append, ctx.size_bits > 0))
            at = append
        self.ops[at].append(Op(OpType.LEAVE, site))
        return at

    def primitive(self, at, site, node):
        inputs = ()
        if isinstance(node, IntegerNode):
            wire = Wire(WireType.INTEGER, node.bits, node.signed, node.endian)
        elif isinstance(node, BytesNode):
            wire = Wire(WireType.BYTES)
            inputs = (self.bind(node.length),)
        elif isinstance(node, PaddingNode):
            wire = Wire(WireType.PADDING, checked=bool(node.assertions))
            inputs = (self.bind(node.bits),)
        elif isinstance(node, AlignNode):
            wire = Wire(WireType.ALIGN, checked=bool(node.assertions))
            inputs = (self.bind(node.unit),)
        elif isinstance(node, EmptyNode):
            wire = Wire(WireType.EMPTY)
        else:
            raise NotImplementedError(f'cannot lower {type(node).__name__}')
        kind = OpType.WRITE if self.encoding else OpType.READ
        self.ops[at].append(Op(kind, site, inputs, wire))
        if wire.type is WireType.BYTES:
            return Result(ResultType.BYTES)
        if wire.type is WireType.EMPTY:
            return Result(ResultType.NONE, scalar=True)
        return Result(ResultType.INTEGER, scalar=True)

    def choice(self, at, choice):
        join = self.block()
        edges = []
        parts = []
        for tag, (guard, node) in enumerate(choice.branches):
            start = self.block()
            test = None if guard is None else _condition(self.bind(guard))
            edges.append(Edge(start, test, commit=guard is not None))
            parts.append(len(self.results))
            end = self.lower(start, node, Role.BRANCH, tag)
            self.link(end, Edge(join))
        if choice.optional and self.encoding:
            present, empty = edges
            edges = [Edge(empty.target, ctx.input_absent, commit=True), present]
        self.link(at, *edges)
        scalar = all(self.results[i].scalar for i in parts)
        return join, Result(ResultType.CHOICE, tuple(parts), scalar=scalar)

    def repeat(self, at, site, node):
        bounds = (self.bind(node.minimum), self.bind(node.maximum))
        self.ops[at].append(Op(OpType.INIT, site, bounds))
        head, body, finish = self.block(), self.block(), self.block()
        self.link(at, Edge(head))
        more = ctx.i < ctx.hi if self.encoding or node.maximum is not None else None
        self.link(
            head,
            Edge(body, ctx.i < ctx.lo, commit=True),
            Edge(body, more),
            Edge(finish),
        )
        item = len(self.results)
        end = self.lower(body, node.node, Role.ITEM, progress=node.maximum is None)
        self.link(end, Edge(head))
        self.ops[finish].append(Op(OpType.FINISH, site))
        return finish, Result(ResultType.LIST, (item,))

    def call(self, at, site):
        dispatch, resume, after = self.block(), self.block(), self.block()
        for block, kind in ((at, OpType.CALL), (resume, OpType.RESUME)):
            self.ops[block].append(Op(kind, site))
            self.link(block, Edge(dispatch))
        self.link(
            dispatch,
            Edge(after, ctx.pending == 0, commit=True),
            Edge(after),
            Edge(resume),
        )
        return after
