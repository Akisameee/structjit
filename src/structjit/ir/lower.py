"""Translate declarations into search IR and keep process-local bindings separate."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from ..analysis import analyze_struct
from ..analysis.domain import ResultType
from ..analysis.expressions import Ref
from ..expr import FIELD_REFS, MISSING, Attr, Expr, ExprOp, pos, rewrite, value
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
        self.sites: list[Site] = []
        # A later size uses both endpoints. A bytes comparison rereads the span.
        self.start_fields: set[int] = set()
        for info in self.analysis.expressions.values():
            for ref in info.refs:
                if ref.attr is Attr.SIZE:
                    self.start_fields.update((ref.index, ref.index + 1))
                elif ref.attr is Attr.VALUE and self.analysis.result_type(ref.index) is ResultType.BYTES:
                    self.start_fields.add(ref.index)
        self.ends: list[tuple[int, int]] = []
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

    def resolve(self, expr: object):
        """Bind field ordinals and contextual names at the point of execution."""
        def locate(term: Expr) -> Expr | None:
            op, args = term._op, term._args
            if op == ExprOp.FIELD:
                return self.fields[args[0]].value
            if op == ExprOp.VALUE and self.path:
                return self.path[-1].value
            if op in FIELD_REFS:
                index = args[0]._args[0]
                field = self.fields[index]
                if op == ExprOp.BRANCHOF:
                    return field.branch
                if op == ExprOp.COUNTOF:
                    return Expr(op, (field.value,))
                end = self.fields[index + 1].start if index + 1 < len(self.fields) else pos
                return Expr(op, (field.start, end))
            if op == ExprOp.INDEX_VAR:
                for site in reversed(self.path):
                    if site.role is Role.ITEM:
                        assert site.parent is not None
                        return self.sites[site.parent].i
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
        at = self.checks(at, self.root._bounds)
        self.ops[at].append(ReturnOp())
        blocks = tuple(
            Block(tuple(ops), self.edges.get(i, ()))
            for i, ops in enumerate(self.ops)
        )
        plan = Graph(
            self.root.__name__, self.encoding, blocks, tuple(self.fields),
            tuple(self.sites), tuple(self.ends),
            tuple(cls.__name__ for cls in self.analysis.children),
            self.analysis.parent_fields, self.analysis.arguments, self.analysis.constraints,
            tuple(self.loop_limits),
        )
        return BoundGraph(plan, self.root, self.analysis.children, self.defaults)

    def guard(self, at: int, expr: Expr | int, origin: str | None = None) -> int:
        after = self.block()
        self.link(at, Edge(after, _condition(expr), origin=origin))
        return after

    def checks(self, at: int, assertions: tuple[Assert, ...]) -> int:
        site = self.path[-1] if self.path else None
        nullable = site is not None and self.analysis.shapes[site.id].nullable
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
                expr = self.resolve(expr)
            else:
                size = site.bits if site is not None else pos
                expr = Expr(ExprOp(check.kind), (size, self.operand(expr)))
                if site is not None and nullable:
                    absent = Expr(ExprOp.ABSENT, (site.value,))
                    expr = Expr(ExprOp.OR, (absent, expr))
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
        parent = self.path[-1].id if self.path else None
        site = Site(site_id, role, index, name, default_type, parent)
        assert site_id == len(self.sites)
        self.sites.append(site)
        self.ends.append((0, 0))
        return site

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
        entry = self.ops[at]
        offset = len(entry)
        if self.encoding:
            self.ops[at].append(SiteOp(OpType.INPUT, site))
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
        # A deferred write in a branch reserves the enclosing field's position.
        if (
            progress
            or isinstance(node, (RepeatNode, StructNode, StructRefNode))
            or (isinstance(node, BytesNode) and (node.assertions or node.assign is not MISSING))
            or (role is Role.FIELD and index in self.start_fields)
            or any(check.kind != 'match' for check in node.assertions)
        ):
            entry.insert(offset, SetOp(site, None, (site.start, pos)))
        if role is Role.FIELD:
            at = self.emit_actions(at, self.assignments.resolve(site))
        if expected is not None:
            at = self.guard(at, self.resolve(value == expected), origin)
        at = self.checks(at, node.assertions)
        self.path.pop()
        if progress:
            append = self.block()
            self.link(at, Edge(append, site.bits > 0))
            at = append
        if role is Role.ITEM:
            self.ops[at].append(SiteOp(OpType.APPEND, self.path[-1]))
        self.ends[site.id] = at, len(self.ops[at])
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

    def emit_actions(self, at: int, actions: Iterable[Patch | Check]) -> int:
        for action in actions:
            if isinstance(action, Check):
                at = self.guard(at, self.resolve(action.expr), action.origin)
                continue
            target = action.target
            if action.branch is not None:
                selected = target.branch == action.branch
                apply, join = self.block(), self.block()
                self.link(at, Edge(apply, selected, commit=True), Edge(join))
                at = apply
            source = self.resolve(action.source)
            self.transfer(at, target, action.wire, (), source, start=target.start, origin=action.origin)
            if action.branch is not None:
                self.link(at, Edge(join))
                at = join
        return at

    def primitive(self, at: int, site: Site, node: Node, origin: str | None) -> tuple[int, object]:
        extent: tuple = ()
        source = site.input if self.encoding else None
        expected = None if node.assign is MISSING else node.assign
        if isinstance(node, IntegerNode):
            wire = Wire(WireType.INTEGER, node.bits, node.signed, node.endian)
            if isinstance(node.assign, Expr):
                info = self.analysis.info(node.assign)
                immediate = self.assignments.prepare(wire, self.path, info, origin)
                if self.encoding:
                    source, expected = self.resolve(immediate), None
                    if source is None:
                        self.start_fields.add(self.path[0].index)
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
                # End this path without a successor. The unreachable suffix
                # must not make an undefined candidate live at a checkpoint.
                return self.block(), None
        elif isinstance(node, EmptyNode):
            wire = Wire(WireType.EMPTY)
        else:
            raise NotImplementedError(f'cannot lower {type(node).__name__}')
        if not self.encoding or source is not None:
            self.transfer(at, site, wire, extent, source, origin=origin)
        if site.role is not Role.FIELD and (
            (self.encoding and source is None)
            or (not self.encoding and wire.type in (WireType.PADDING, WireType.ALIGN) and not wire.checked)
        ):
            self.ops[at].append(SetOp(site, None, (site.value, _condition(0))))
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
        slot = site.value
        if wire.type is WireType.EMPTY:
            if source is None:
                source = Expr(ExprOp.LITERAL, (None,))
            self.ops[at].append(SetOp(site, wire, (slot, source), origin))
            return
        span = Expr(ExprOp.BUFFER, (start, wire.width(extent)))
        if source is not None:
            self.ops[at].append(SetOp(site, wire, (slot, source), origin))
            self.ops[at].append(SetOp(site, wire, (span, slot), origin))
        elif wire.checked or wire.type not in (WireType.PADDING, WireType.ALIGN):
            self.ops[at].append(SetOp(site, wire, (slot, span), origin))

    def choice(self, at: int, choice: ChoiceNode) -> int:
        owner = self.path[-1]
        join = self.block()
        edges = []
        for tag, (guard, node) in enumerate(choice.branches):
            start = self.block()
            test = None if guard is None else _condition(self.operand(guard))
            edges.append(Edge(start, test, commit=guard is not None, origin=self.origin(guard, 'when')))
            self.ops[start].append(SetOp(owner, None, (owner.branch, _condition(tag))))
            end = self.lower(start, node, Role.BRANCH, tag)
            child = self.analysis.constraints.results[owner.id].parts[tag]
            copy = owner.value, self.sites[child].value
            self.ops[end].append(SetOp(owner, None, copy))
            self.link(end, Edge(join))
        if choice.optional and self.encoding:
            present, empty = edges
            edges = [Edge(empty.target, Expr(ExprOp.INPUT_ABSENT, (owner.input,)), commit=True), present]
        self.link(at, *edges)
        return join

    def repeat(self, at: int, site: Site, node: RepeatNode) -> int:
        at, bounds = self.layout(at, Attr.COUNT, node.minimum, node.maximum)
        # Only the scheduler knows which lengths are available at INIT.
        # Bind the endpoints here, before the first item is attempted.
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
        more = site.i < site.var(Attr.HIGH) if self.encoding or node.maximum is not None else None
        self.link(
            head,
            Edge(body, site.i < site.var(Attr.LOW), commit=True),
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
            Edge(after, site.var(Attr.PENDING) == 0, commit=True),
            Edge(after),
            Edge(resume),
        )
        return after
