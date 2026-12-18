"""Translate declarations into search IR and keep process-local bindings separate."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from ..analysis import analyze_struct
from ..analysis.expressions import Attr, Ref
from ..expr import FIELD_REFS, MISSING, Expr, ExprOp, pos, rewrite, value
from ..nodes import (
    AlignNode,
    Assert,
    BytesNode,
    ChoiceNode,
    EmptyNode,
    IntegerNode,
    Node,
    PaddingNode,
    RepeatNode,
    StructNode,
    StructRefNode,
)
from .assignment import Assignments, Check, Patch
from .model import (
    AdvanceOp, InitOp, Op, OpType, ReturnOp, SetOp, SiteOp,
    Block, DefaultType, Edge, Graph, Role, Site, Wire, WireType,
)

ctx = Expr(ExprOp.CONTEXT)
input_value = Expr(ExprOp.INPUT)


def _condition(expr: int | Expr) -> Expr:
    return expr if isinstance(expr, Expr) else Expr(ExprOp.LITERAL, (expr,))


@dataclass(frozen=True, slots=True)
class BoundGraph:
    graph: Graph
    root: StructNode
    children: tuple[StructNode, ...]
    defaults: dict[int, object]


def bind_graph(cls: StructNode, *, encoding: bool = False, nested: bool = False) -> BoundGraph:
    """Cache the graph and its local class/default bindings together."""
    key = '_encode_graph' if encoding else '_decode_graph'
    plan = vars(cls).get(key)
    if plan is None:
        plan = _Builder(cls, encoding).build()
        setattr(cls, key, plan)
    if not nested and plan.graph.parent_fields:
        name = plan.graph.parent_fields[0]
        raise NameError(f'{cls.__name__}: parent.{name} requires an enclosing Struct')
    return plan


class _Builder:
    def __init__(self, root: StructNode, encoding: bool) -> None:
        self.root = root
        self.encoding = encoding
        self.analysis = analyze_struct(root)
        self.ops: list[list[Op]] = []
        self.edges: dict[int, tuple[Edge, ...]] = {}
        self.fields: list[Site] = []
        self.loop_limits: list[tuple[int, str, Expr | int]] = []
        self.defaults: dict[int, object] = {}
        self.path: list[Site] = []
        self.assignments = Assignments(self.analysis, encoding)

    def block(self) -> int:
        self.ops.append([])
        return len(self.ops) - 1

    def link(self, source: int, *edges: Edge) -> None:
        assert source not in self.edges
        self.edges[source] = edges

    def origin(self, expr: object, role: str, *extra: object) -> str | None:
        if not isinstance(expr, Expr) and not any(isinstance(arg, Expr) for arg in extra):
            return None
        label = self.root.__name__
        if self.path and self.path[0].name is not None:
            label += '.' + self.path[0].name
        operands = ', '.join(map(repr, (expr, *extra))) if extra else repr(expr)
        return f'{label} fields[{self.position}] {role} {operands}'

    def resolve(self, expr: object, current: Site | None = None):
        """Only addresses relative to the actual execution point remain unbound."""
        def locate(term: Expr) -> Expr | None:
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
            return None

        return rewrite(expr, locate)

    def operand(
        self,
        expr: int | Expr | None,
        needed: dict[int, None] | None = None,
        *,
        fold: bool = False,
    ):
        if not isinstance(expr, Expr):
            return expr
        info = self.analysis.info(expr)
        for ref in info.refs:
            if ref.attr is Attr.VALUE:
                self.assignments.require_value(ref.index, needed=needed)
        if fold:
            exact = info.measure.literal
            if exact is not None and exact < 1 << 63:
                return exact
        return self.resolve(info.expr)

    def build(self) -> BoundGraph:
        if hasattr(self.root, 'next'):
            raise NotImplementedError(f'{self.root.__name__}.next is no longer supported')
        at = self.block()
        for position, field in enumerate(self.root.fields):
            self.position = position
            if isinstance(field, Assert):
                at = self.checks(at, (field,))
                continue
            index = len(self.fields)
            at = self.lower(at, field.node, Role.FIELD, index)
        self.assignments.finish()
        self.position = len(self.root.fields)
        at = self.checks(at, self.root._bounds, -1)
        self.ops[at].append(ReturnOp())
        blocks = tuple(
            Block(tuple(ops), self.edges.get(i, ()))
            for i, ops in enumerate(self.ops)
        )
        plan = Graph(
            self.root.__name__, self.encoding, blocks, tuple(self.fields),
            tuple(cls.__name__ for cls in self.analysis.children),
            self.analysis.parent_fields, self.analysis.arguments, self.analysis.constraints,
            tuple(self.loop_limits),
        )
        return BoundGraph(plan, self.root, self.analysis.children, self.defaults)

    def guard(self, at: int, expr: Expr | int, origin: str | None = None) -> int:
        after = self.block()
        self.link(at, Edge(after, _condition(expr), origin=origin))
        return after

    def checks(self, at: int, assertions: tuple[Assert, ...], candidate: int = -1) -> int:
        nullable = candidate >= 0 and self.analysis.shapes[candidate].nullable
        for check in assertions:
            expr = check.expr
            origin = self.origin(expr, check.kind)
            if check.kind == 'match':
                info = self.analysis.info(expr) if isinstance(expr, Expr) else None
                if info is not None:
                    expr = info.expr
                if nullable:
                    expr = Expr(ExprOp.OR, (Expr(ExprOp.ABSENT, (value,)), expr))
                if (
                    info is not None
                    and isinstance(expr, Expr)
                    and self.assignments.defer_check(info, expr, self.path, origin)
                ):
                    continue
                current = self.path[0] if len(self.path) == 1 else None
                expr = self.resolve(expr, current)
            else:
                expr = Expr(ExprOp(check.kind), (ctx.size_bits, self.operand(expr)))
                if nullable:
                    expr = Expr(ExprOp.OR, (ctx.absent, expr))
            at = self.guard(at, expr, origin)
        return at

    def bind_site(self, node: Node, role: Role, index: int) -> Site:
        layout = self.analysis.constraints
        if role is Role.FIELD:
            site_id = layout.field_sites[index]
            name = self.analysis.names[index]
        else:
            site_id = layout.results[self.path[-1].id].parts[index]
            name = None
        default_type = DefaultType.NONE
        if self.encoding:
            if node.default_factory is not MISSING:
                default_type = DefaultType.FACTORY
                self.defaults[site_id] = node.default_factory
            elif node.assign is not MISSING and not isinstance(node.assign, Expr):
                default_type = DefaultType.VALUE
                self.defaults[site_id] = node.assign
            elif node.default is not MISSING:
                default_type = DefaultType.VALUE
                self.defaults[site_id] = node.default
        return Site(site_id, role, index, name, default_type)

    def lower(
        self,
        at: int,
        node: Node,
        role: Role,
        index: int = 0,
        *,
        progress: bool = False,
    ) -> int:
        if not isinstance(node, StructNode) and hasattr(type(node), 'next'):
            raise NotImplementedError(f'{type(node).__name__}.next is no longer supported')
        site = self.bind_site(node, role, index)
        if role is Role.FIELD:
            self.fields.append(site)
            self.assignments.publish(index, Attr.START)
        self.path.append(site)
        self.ops[at].append(SiteOp(OpType.ENTER, site))
        expected = None
        origin = self.origin(node.assign, 'assign')
        if isinstance(node, ChoiceNode):
            at = self.choice(at, node)
        elif isinstance(node, RepeatNode):
            at = self.repeat(at, site, node)
        elif isinstance(node, (StructNode, StructRefNode)):
            at = self.call(at, site)
        else:
            at, expected = self.primitive(at, site, node, origin)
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
        self.ops[at].append(SiteOp(OpType.LEAVE, site))
        return at

    def layout(self, at: int, attr: Attr, *expressions: int | Expr | None) -> tuple[int, tuple]:
        # Only a mandatory field dominates all later uses. A patch in one
        # alternative or a possibly empty item loop cannot publish a value.
        needed: dict[int, None] | None = {} if len(self.path) == 1 else None
        operands = tuple(self.operand(expr, needed, fold=True) for expr in expressions)
        if needed:
            consumer = Ref(self.path[0].index, attr)
            at = self.emit_actions(at, self.assignments.demand(needed, consumer))
        return at, operands

    def emit_actions(
        self,
        at: int,
        actions: Iterable[Patch | Check],
        current: Site | None = None,
    ) -> int:
        for action in actions:
            if isinstance(action, Check):
                at = self.guard(at, self.resolve(action.expr, current), action.origin)
                continue
            target = action.target
            field = self.analysis.field(target.index)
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

    def primitive(self, at: int, site: Site, node: Node, origin: str | None) -> tuple[int, object]:
        extent: tuple = ()
        source = input_value if self.encoding else None
        expected = None if node.assign is MISSING else node.assign
        if isinstance(node, IntegerNode):
            wire = Wire(WireType.INTEGER, node.bits, node.signed, node.endian)
            if isinstance(node.assign, Expr):
                info = self.analysis.info(node.assign)
                immediate = self.assignments.prepare(wire, self.path, info, origin)
                if self.encoding:
                    source, expected = self.resolve(immediate), None
                else:
                    expected = immediate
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
                return self.guard(at, False), None
        elif isinstance(node, EmptyNode):
            wire = Wire(WireType.EMPTY)
        else:
            raise NotImplementedError(f'cannot lower {type(node).__name__}')
        if not self.encoding or source is not None:
            self.transfer(at, site, wire, extent, source, origin=origin)
        if wire.type is not WireType.EMPTY:
            self.ops[at].append(AdvanceOp(site, wire, extent, origin))
        return at, expected

    def transfer(
        self,
        at: int,
        site: Site,
        wire: Wire,
        extent: tuple,
        source: Expr | None,
        *,
        start: Expr = pos,
        origin: str | None = None,
    ) -> None:
        """A SET targets this site, while its source can refer to the active candidate."""
        slot = Expr(ExprOp.VALUE, (site.id,))
        if wire.type is WireType.EMPTY:
            source = input_value if self.encoding else Expr(ExprOp.LITERAL, (None,))
            self.ops[at].append(SetOp(site, wire, (slot, source), origin))
            return
        span = Expr(ExprOp.BUFFER, (start, wire.width(extent)))
        if source is not None:
            self.ops[at].append(SetOp(site, wire, (slot, source), origin))
            self.ops[at].append(SetOp(site, wire, (span, slot), origin))
        elif wire.checked or wire.type not in (WireType.PADDING, WireType.ALIGN):
            self.ops[at].append(SetOp(site, wire, (slot, span), origin))

    def choice(self, at: int, choice: ChoiceNode) -> int:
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

    def repeat(self, at: int, site: Site, node: RepeatNode) -> int:
        at, bounds = self.layout(at, Attr.COUNT, node.minimum, node.maximum)
        # Only the scheduler knows which lengths are available at INIT.
        # Bind record endpoints here, before the first item is entered.
        for check in node.assertions:
            if check.kind == 'match':
                continue
            length = check.expr
            if isinstance(length, Expr):
                info = self.analysis.info(length)
                if info.context or self.assignments.missing(info.refs):
                    continue
                length = self.resolve(info.expr)
            self.loop_limits.append((site.id, check.kind, length))
        origin = self.origin(node.minimum, 'repeat', node.maximum)
        self.ops[at].append(InitOp(site, bounds, origin))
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
        self.ops[finish].append(SiteOp(OpType.FINISH, site))
        return finish

    def call(self, at: int, site: Site) -> int:
        target = self.analysis.constraints.results[site.id].target
        assert target is not None
        for index in self.analysis.arguments[target]:
            if index >= self.path[0].index:
                name = self.analysis.names[index]
                raise NameError(f'{self.root.__name__}: parent.{name} is not available here')
            self.assignments.require_value(index)
        dispatch, resume, after = self.block(), self.block(), self.block()
        self.ops[at].append(SiteOp(OpType.CALL, site))
        self.ops[resume].append(SiteOp(OpType.RESUME, site))
        self.link(at, Edge(dispatch))
        self.link(resume, Edge(dispatch))
        self.link(
            dispatch,
            Edge(after, ctx.pending == 0, commit=True),
            Edge(after),
            Edge(resume),
        )
        return after
