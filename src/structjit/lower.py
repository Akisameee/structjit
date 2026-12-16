"""Translate declarations into search IR and keep process-local bindings separate."""

from dataclasses import dataclass

from .assignment import Assignments
from .dependencies import Attr, Ref
from .expr import FIELD_REFS, MISSING, Expr, pos, value
from .inference import ExprTypes
from .ir import (
    Block,
    DefaultType,
    Edge,
    Graph,
    Op,
    OpType,
    Result,
    ResultType,
    Role,
    Site,
    Wire,
    WireType,
)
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
from .static import StaticLayout

ctx = Expr('ctx')
input_value = Expr('input')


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
        fields, bounds, plan, dependencies = cached
        if fields is cls.fields and bounds is cls._bounds:
            if not dependencies or all(
                child.fields is layout and child._bounds is limits
                for child, (layout, limits) in dependencies.items()
            ):
                return plan
    builder = _Builder(cls, encoding)
    plan = builder.build()
    dependencies = builder.static.dependencies if builder.static else {}
    setattr(cls, key, (cls.fields, cls._bounds, plan, dependencies))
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
        self.assignments = Assignments(root.fields, encoding)
        self.types = ExprTypes(root)
        self.sources = {
            index: self.bind(field.node.assign, forward=True)
            for index, field in enumerate(self.assignments.fields)
            if isinstance(field.node.assign, Expr)
        }
        self.static = None
        if self.sources or any(
            type(field.node.assign) is int
            or (
                isinstance(field.node, ChoiceNode)
                and any(isinstance(part.assign, Expr) for _, part in field.node.branches)
            )
            for field in self.assignments.fields
        ):
            self.static = StaticLayout(
                self.assignments.fields, self.assignments.indices, self.sources,
            )

    def block(self):
        self.ops.append([])
        return len(self.ops) - 1

    def link(self, source, *edges):
        assert source not in self.edges
        self.edges[source] = edges

    def bind(
        self,
        expr,
        candidate=None,
        *,
        forward=False,
        post=False,
        current=None,
        needed=None,
    ):
        if not isinstance(expr, Expr):
            return expr
        op, args = expr._op, expr._args
        if op in FIELD_REFS:
            field = args[0]
            if field._op != 'field':
                name = field._args[1]
                if not forward and not post and name not in self.names:
                    raise NameError(f'this.{name} is not available here')
                expr = self.assignments.measure(op, name)
                field = expr._args[0]
            if not forward and not post and op in ('sizeof', 'bitsizeof'):
                # Bind the end at the point of emission. A future field record
                # might still contain a start from a failed candidate.
                following = field._args[0] + 1
                end = following if following < len(self.fields) else None
                return Expr(op, (field, end))
            return expr
        if op == 'field':
            if current is not None and args[0] == current.index:
                return Expr('value', (current.id,))
            return expr
        if forward and op in ('pos', 'value'):
            raise ValueError(f'assignment cannot depend on {op}')
        if op == 'value' and candidate is not None:
            return Expr('value', (candidate,))
        if op == 'i':
            for depth, site in enumerate(reversed(self.path)):
                if site.role is Role.ITEM:
                    return Expr('i', (depth,))
        if op == '.' and args[0]._op == 'this':
            name = args[1]
            if forward or (post and name in self.assignments.indices):
                return self.assignments.field(name)
            if name in self.names:
                index = self.names[name]
                self.assignments.require_value(index, needed=needed)
                return self.assignments.field(name)
        return Expr(op, tuple(
            self.bind(arg, candidate, forward=forward, post=post, current=current, needed=needed)
            for arg in args
        ))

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
        self.assignments.finish()
        # -1 denotes the enclosing Struct, outside the table of local sites.
        for bound in self.root._bounds:
            self.types.require_integer(bound.expr, self.root)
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

    def guard(self, at, expr):
        after = self.block()
        self.link(at, Edge(after, _condition(expr)))
        return after

    def checks(self, at, assertions, candidate=None, *, skip_absent=False):
        for assertion in assertions:
            if assertion.kind == 'match':
                expr = self.bind(assertion.expr, candidate, post=True)
                if self.assignments.defer_check(expr, self.path, skip_absent=skip_absent):
                    continue
                current = self.path[0] if len(self.path) == 1 else None
                expr = self.bind(expr, current=current)
            else:
                expr = self.bind(assertion.expr, candidate)
                expr = Expr(assertion.kind, (ctx.size_bits, expr))
            if skip_absent:
                expr = Expr('or', (ctx.absent, expr))
            at = self.guard(at, expr)
        return at

    def lower(self, at, node, role, index=0, *, name=None, progress=False):
        if not isinstance(node, StructNode) and hasattr(type(node), 'next'):
            raise NotImplementedError(f'{type(node).__name__}.next is no longer supported')
        self.types.check(node)
        assignment = node.assign
        fixed = assignment is not MISSING and not isinstance(assignment, Expr)
        fallback = assignment if fixed else node.default
        default_type = DefaultType.NONE
        if self.encoding and node.default_factory is not MISSING:
            default_type = DefaultType.FACTORY
            fallback = node.default_factory
        elif self.encoding and fallback is not MISSING:
            default_type = DefaultType.VALUE
        site = Site(len(self.results), role, index, name, default_type)
        self.results.append(None)
        if default_type is not DefaultType.NONE:
            self.defaults[site.id] = fallback
        if role is Role.FIELD:
            self.fields.append(site)
            self.assignments.publish(index, Attr.START)
        self.path.append(site)
        self.ops[at].append(Op(OpType.ENTER, site))
        checks = node.assertions
        source = input_value if self.encoding else None
        if fixed:
            checks = (Assert(value == assignment), *checks)
        elif isinstance(assignment, Expr):
            expr = self.sources[index] if role is Role.FIELD else self.bind(assignment, forward=True)
            immediate = self.assignments.prepare(node, self.path, expr, self.static)
            if self.encoding:
                source = self.bind(immediate)
            elif immediate is not None:
                checks = (Assert(value == immediate), *checks)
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
            result = self.primitive(at, site, node, source)
        self.results[site.id] = result
        if role is Role.FIELD:
            at = self.emit_actions(at, self.assignments.resolve(site), site)
        candidate = None if isinstance(node, EmptyNode) else site.id
        at = self.checks(at, checks, candidate, skip_absent=isinstance(node, ChoiceNode))
        self.path.pop()
        if progress:
            append = self.block()
            self.link(at, Edge(append, ctx.size_bits > 0))
            at = append
        self.ops[at].append(Op(OpType.LEAVE, site))
        return at

    def layout(self, at, attr, *expressions):
        # Only a mandatory field dominates all later uses. A patch in one
        # alternative or a possibly empty item loop cannot publish a value.
        needed = {} if len(self.path) == 1 else None
        operands = tuple(self.bind(expr, needed=needed) for expr in expressions)
        if needed:
            consumer = Ref(self.path[0].index, attr)
            at = self.emit_actions(at, self.assignments.demand(needed, consumer))
        if self.static is not None:
            operands = tuple(self.fold_extent(expr) for expr in operands)
        return at, operands

    def fold_extent(self, expr):
        if not isinstance(expr, Expr):
            return expr
        # Never turn a forward layout reference into an implicit constant.
        if self.assignments.missing(expr, self.assignments.indices):
            return expr
        exact = self.static.term(expr).exact
        if exact is None or exact >= 1 << 63:
            return expr
        return exact

    def emit_actions(self, at, actions, current=None):
        for action in actions:
            if isinstance(action, Assert):
                at = self.guard(at, self.bind(action.expr, current=current))
                continue
            target = action.target
            field = self.assignments.field(target.name)
            if action.branch is not None:
                selected = self.assignments.measure('branchof', target.name) == action.branch
                apply, join = self.block(), self.block()
                self.link(at, Edge(apply, selected, commit=True), Edge(join))
                at = apply
            source = self.bind(action.source, current=current)
            self.transfer(at, target, action.wire, (), source, start=Expr('offset', (field,)))
            if action.branch is not None:
                self.link(at, Edge(join))
                at = join
        return at

    def primitive(self, at, site, node, source):
        extent = ()
        if isinstance(node, IntegerNode):
            wire = Wire(WireType.INTEGER, node.bits, node.signed, node.endian)
        elif isinstance(node, BytesNode):
            wire = Wire(WireType.BYTES)
            at, extent = self.layout(at, Attr.SIZE, node.length)
        elif isinstance(node, PaddingNode):
            wire = Wire(WireType.PADDING, checked=bool(node.assertions))
            at, extent = self.layout(at, Attr.SIZE, node.bits)
        elif isinstance(node, AlignNode):
            wire = Wire(WireType.ALIGN, checked=bool(node.assertions))
            at, extent = self.layout(at, Attr.SIZE, node.unit)
        elif isinstance(node, EmptyNode):
            wire = Wire(WireType.EMPTY)
        else:
            raise NotImplementedError(f'cannot lower {type(node).__name__}')
        if not self.encoding or source is not None:
            self.transfer(at, site, wire, extent, source)
        if wire.type is not WireType.EMPTY:
            self.ops[at].append(Op(OpType.ADVANCE, site, extent, wire))
        if wire.type is WireType.BYTES:
            return Result(ResultType.BYTES)
        if wire.type is WireType.EMPTY:
            return Result(ResultType.NONE, scalar=True)
        return Result(ResultType.INTEGER, scalar=True)

    def transfer(self, at, site, wire, extent, source, *, start=pos):
        """A SET targets this site, while its source can refer to the active candidate."""
        slot = Expr('value', (site.id,))
        if wire.type is WireType.EMPTY:
            source = input_value if self.encoding else Expr('literal', (None,))
            self.ops[at].append(Op(OpType.SET, site, (slot, source), wire))
            return
        span = Expr('buffer', (start, wire.width(extent)))
        if self.encoding:
            self.ops[at].append(Op(OpType.SET, site, (slot, source), wire))
            self.ops[at].append(Op(OpType.SET, site, (span, slot), wire))
        elif wire.checked or wire.type not in (WireType.PADDING, WireType.ALIGN):
            self.ops[at].append(Op(OpType.SET, site, (slot, span), wire))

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
        at, bounds = self.layout(at, Attr.COUNT, node.minimum, node.maximum)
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
