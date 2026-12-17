"""Translate declarations into search IR and keep process-local bindings separate."""

from dataclasses import dataclass

from .analysis import analyze_struct
from .assignment import Assignments, Check
from .dependencies import Attr, Ref
from .expr import FIELD_REFS, MISSING, Expr, ExprOp, pos, rewrite, value
from .ir import (
    Block,
    DefaultType,
    Edge,
    Graph,
    Op,
    OpType,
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

ctx = Expr(ExprOp.CONTEXT)
input_value = Expr(ExprOp.INPUT)


def _condition(expr):
    return expr if isinstance(expr, Expr) else Expr(ExprOp.LITERAL, (expr,))


@dataclass(frozen=True, slots=True)
class BoundGraph:
    graph: Graph
    root: type
    children: tuple[type, ...]
    defaults: dict[int, object]


def bind_graph(cls, *, encoding=False):
    """Cache the graph and its local class/default bindings together."""
    key = '_encode_graph' if encoding else '_decode_graph'
    plan = vars(cls).get(key)
    if plan is None:
        plan = _Builder(cls, encoding).build()
        setattr(cls, key, plan)
    return plan


class _Builder:
    def __init__(self, root, encoding):
        self.root = root
        self.encoding = encoding
        self.analysis = analyze_struct(root)
        self.ops = []
        self.edges = {}
        self.fields = []
        self.site_count = 0
        self.loop_limits = []
        self.defaults = {}
        self.path = []
        self.assignments = Assignments(self.analysis, encoding)

    def block(self):
        self.ops.append([])
        return len(self.ops) - 1

    def link(self, source, *edges):
        assert source not in self.edges
        self.edges[source] = edges

    def origin(self, expr, role, *extra):
        if not isinstance(expr, Expr) and not any(isinstance(arg, Expr) for arg in extra):
            return None
        label = self.root.__name__
        if self.path and self.path[0].name is not None:
            label += '.' + self.path[0].name
        operands = ', '.join(map(repr, (expr, *extra))) if extra else repr(expr)
        return f'{label} fields[{self.position}] {role} {operands}'

    def resolve(self, expr, current=None):
        """Only addresses relative to the actual execution point remain unbound."""
        def locate(term):
            op, args = term._op, term._args
            if op in FIELD_REFS:
                if op in (ExprOp.SIZEOF, ExprOp.BITSIZEOF):
                    following = args[0]._args[0] + 1
                    end = following if following < len(self.fields) else None
                    return Expr(op, (args[0], end))
                return term
            if op == ExprOp.FIELD and current is not None and args[0] == current.index:
                return Expr(ExprOp.VALUE, (current.id,))
            if op == ExprOp.VALUE and not args:
                return Expr(ExprOp.VALUE, (self.path[-1].id if self.path else -1,))
            if op == ExprOp.INDEX_VAR and not args:
                for depth, site in enumerate(reversed(self.path)):
                    if site.role is Role.ITEM:
                        return Expr(ExprOp.INDEX_VAR, (depth,))
                raise NameError('i is only available inside a Repeat item')

        return rewrite(expr, locate)

    def operand(self, expr, needed=None, *, fold=False):
        if not isinstance(expr, Expr):
            return expr
        site = self.path[-1].id if self.path else -1
        info = self.analysis.info(expr, site)
        for ref in info.refs:
            if ref.attr is Attr.VALUE:
                self.assignments.require_value(ref.index, needed=needed)
        if fold:
            exact = info.measure.literal
            if exact is not None and exact < 1 << 63:
                return exact
        return self.resolve(info.expr)

    def build(self):
        if hasattr(self.root, 'next'):
            raise NotImplementedError(f'{self.root.__name__}.next is no longer supported')
        at = self.block()
        for self.position, field in enumerate(self.root.fields):
            if isinstance(field, Assert):
                at = self.checks(at, (field,))
                continue
            index = len(self.fields)
            at = self.lower(at, field.node, Role.FIELD, index, name=field.name)
        self.assignments.finish()
        self.position = len(self.root.fields)
        at = self.checks(at, self.root._bounds, -1)
        self.ops[at].append(Op(OpType.RETURN))
        blocks = tuple(
            Block(tuple(ops), self.edges.get(i, ()))
            for i, ops in enumerate(self.ops)
        )
        plan = Graph(
            self.root.__name__, self.encoding, blocks, tuple(self.fields),
            tuple(cls.__name__ for cls in self.analysis.children), self.analysis.constraints,
            tuple(self.loop_limits),
        )
        return BoundGraph(plan, self.root, self.analysis.children, self.defaults)

    def guard(self, at, expr, origin=None):
        after = self.block()
        self.link(at, Edge(after, _condition(expr), origin=origin))
        return after

    def checks(self, at, assertions, candidate=-1):
        nullable = candidate >= 0 and self.analysis.shapes[candidate].nullable
        for check in assertions:
            expr = check.expr
            origin = self.origin(expr, check.kind)
            if check.kind == 'match':
                info = self.analysis.info(expr, candidate) if isinstance(expr, Expr) else None
                if info is not None:
                    expr = info.expr
                if nullable:
                    expr = Expr(ExprOp.OR, (Expr(ExprOp.ABSENT, (value,)), expr))
                if info and self.assignments.defer_check(info, expr, self.path, origin):
                    continue
                current = self.path[0] if len(self.path) == 1 else None
                expr = self.resolve(expr, current)
            else:
                expr = Expr(check.kind, (ctx.size_bits, self.operand(expr)))
                if nullable:
                    expr = Expr(ExprOp.OR, (ctx.absent, expr))
            at = self.guard(at, expr, origin)
        return at

    def lower(self, at, node, role, index=0, *, name=None, progress=False):
        if not isinstance(node, StructNode) and hasattr(type(node), 'next'):
            raise NotImplementedError(f'{type(node).__name__}.next is no longer supported')
        assignment = node.assign
        fixed = assignment is not MISSING and not isinstance(assignment, Expr)
        fallback = assignment if fixed else node.default
        default_type = DefaultType.NONE
        if self.encoding and node.default_factory is not MISSING:
            default_type = DefaultType.FACTORY
            fallback = node.default_factory
        elif self.encoding and fallback is not MISSING:
            default_type = DefaultType.VALUE
        site = Site(self.site_count, role, index, name, default_type)
        self.site_count += 1
        if default_type is not DefaultType.NONE:
            self.defaults[site.id] = fallback
        if role is Role.FIELD:
            self.fields.append(site)
            self.assignments.publish(index, Attr.START)
        self.path.append(site)
        self.ops[at].append(Op(OpType.ENTER, site))
        source = input_value if self.encoding else None
        expected = assignment if fixed else None
        origin = self.origin(assignment, 'assign')
        if isinstance(assignment, Expr):
            info = self.analysis.info(assignment, site.id)
            immediate = self.assignments.prepare(node, self.path, info, origin)
            if self.encoding:
                source = self.resolve(immediate)
            else:
                expected = immediate
        if isinstance(node, ChoiceNode):
            at = self.choice(at, node)
        elif isinstance(node, RepeatNode):
            at = self.repeat(at, site, node)
        elif isinstance(node, (StructNode, StructRefNode)):
            at = self.call(at, site)
        else:
            at = self.primitive(at, site, node, source, origin)
        if role is Role.FIELD:
            at = self.emit_actions(at, self.assignments.resolve(site), site)
        if expected is not None:
            at = self.guard(at, self.resolve(value == expected), origin)
        at = self.checks(at, node.assertions, site.id)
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
        operands = tuple(self.operand(expr, needed, fold=True) for expr in expressions)
        if needed:
            consumer = Ref(self.path[0].index, attr)
            at = self.emit_actions(at, self.assignments.demand(needed, consumer))
        return at, operands

    def emit_actions(self, at, actions, current=None):
        for action in actions:
            if isinstance(action, Check):
                at = self.guard(at, self.resolve(action.expr, current), action.origin)
                continue
            target = action.target
            field = self.analysis.field(target.name)
            if action.branch is not None:
                selected = Expr(ExprOp.BRANCHOF, (field,)) == action.branch
                apply, join = self.block(), self.block()
                self.link(at, Edge(apply, selected, commit=True), Edge(join))
                at = apply
            source = self.resolve(action.source, current)
            self.transfer(
                at, target, action.wire, (), source, start=Expr(ExprOp.OFFSET, (field,)),
                origin=action.origin,
            )
            if action.branch is not None:
                self.link(at, Edge(join))
                at = join
        return at

    def primitive(self, at, site, node, source, origin):
        extent = ()
        if isinstance(node, IntegerNode):
            wire = Wire(WireType.INTEGER, node.bits, node.signed, node.endian)
        elif isinstance(node, BytesNode):
            wire = Wire(WireType.BYTES)
            at, extent = self.layout(at, Attr.SIZE, node.length)
            origin = self.origin(node.length, 'length')
        elif isinstance(node, PaddingNode):
            wire = Wire(WireType.PADDING, checked=bool(node.assertions))
            at, extent = self.layout(at, Attr.SIZE, node.bits)
            origin = self.origin(node.bits, 'bits')
        elif isinstance(node, AlignNode):
            wire = Wire(WireType.ALIGN, checked=bool(node.assertions))
            at, extent = self.layout(at, Attr.SIZE, node.unit)
            origin = self.origin(node.unit, 'unit')
            if type(extent[0]) is int and extent[0] <= 0:
                # An invalid dynamic unit rejects this alternative, even when folded.
                return self.guard(at, False)
        elif isinstance(node, EmptyNode):
            wire = Wire(WireType.EMPTY)
        else:
            raise NotImplementedError(f'cannot lower {type(node).__name__}')
        if not self.encoding or source is not None:
            self.transfer(at, site, wire, extent, source, origin=origin)
        if wire.type is not WireType.EMPTY:
            self.ops[at].append(Op(OpType.ADVANCE, site, extent, wire, origin))
        return at

    def transfer(self, at, site, wire, extent, source, *, start=pos, origin=None):
        """A SET targets this site, while its source can refer to the active candidate."""
        slot = Expr(ExprOp.VALUE, (site.id,))
        if wire.type is WireType.EMPTY:
            source = input_value if self.encoding else Expr(ExprOp.LITERAL, (None,))
            self.ops[at].append(Op(OpType.SET, site, (slot, source), wire, origin))
            return
        span = Expr(ExprOp.BUFFER, (start, wire.width(extent)))
        if self.encoding:
            self.ops[at].append(Op(OpType.SET, site, (slot, source), wire, origin))
            self.ops[at].append(Op(OpType.SET, site, (span, slot), wire, origin))
        elif wire.checked or wire.type not in (WireType.PADDING, WireType.ALIGN):
            self.ops[at].append(Op(OpType.SET, site, (slot, span), wire, origin))

    def choice(self, at, choice):
        join = self.block()
        edges = []
        for tag, (guard, node) in enumerate(choice.branches):
            start = self.block()
            test = None if guard is None else _condition(self.operand(guard))
            edges.append(Edge(start, test, commit=guard is not None, origin=self.origin(guard, 'when')))
            end = self.lower(start, node, Role.BRANCH, tag)
            self.link(end, Edge(join))
        if choice.optional and self.encoding:
            present, empty = edges
            edges = [Edge(empty.target, ctx.input_absent, commit=True), present]
        self.link(at, *edges)
        return join

    def repeat(self, at, site, node):
        at, bounds = self.layout(at, Attr.COUNT, node.minimum, node.maximum)
        # Only the scheduler knows which lengths are available at INIT.
        # Bind record endpoints here, before the first item is entered.
        for check in node.assertions:
            if check.kind == 'match':
                continue
            length = check.expr
            if isinstance(length, Expr):
                info = self.analysis.info(length, site.id)
                if info.context or self.assignments.missing(info.refs):
                    continue
                length = self.resolve(info.expr)
            self.loop_limits.append((site.id, check.kind, length))
        origin = self.origin(node.minimum, 'repeat', node.maximum)
        self.ops[at].append(Op(OpType.INIT, site, bounds, origin=origin))
        head, body, finish = self.block(), self.block(), self.block()
        self.link(at, Edge(head))
        more = ctx.i < ctx.hi if self.encoding or node.maximum is not None else None
        self.link(
            head,
            Edge(body, ctx.i < ctx.lo, commit=True),
            Edge(body, more),
            Edge(finish),
        )
        end = self.lower(body, node.node, Role.ITEM, progress=node.maximum is None)
        self.link(end, Edge(head))
        self.ops[finish].append(Op(OpType.FINISH, site))
        return finish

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
