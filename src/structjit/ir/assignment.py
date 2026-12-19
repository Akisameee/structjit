"""Schedule writes and assertions on the field properties they consume."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Collection, Iterable, Iterator, Sequence
from dataclasses import dataclass, replace
from heapq import heappop, heappush

from ..analysis.binding import ExprInfo, StructAnalysis
from ..analysis.domain import ResultType
from ..analysis.expressions import Ref, reference, references
from ..expr import Attr, Expr, ExprOp, rewrite
from .model import Role, Site, Wire


@dataclass(frozen=True, slots=True)
class Patch:
    target: Site
    source: Expr
    wire: Wire
    branch: int | None
    origin: str | None


@dataclass(frozen=True, slots=True)
class Check:
    expr: Expr
    origin: str | None


def only_selected(target: Expr, branch: int | None, expr: Expr) -> Expr:
    if branch is None:
        return expr
    inactive = Expr(ExprOp.BRANCHOF, (target,)) != branch
    return Expr(ExprOp.OR, (inactive, expr))


class Assignments:
    """One queue per Struct. A ready action emits IR once, executed on each retry."""

    def __init__(self, analysis: StructAnalysis, encoding: bool) -> None:
        self.analysis = analysis
        self.encoding = encoding
        self.available: set[Ref] = set()
        self.waiting: defaultdict[Ref, list[int]] = defaultdict(list)
        self.actions: list[tuple[Patch | Check, dict[Ref, None]]] = []
        self.ready: list[tuple[int, Patch | Check]] = []
        # Only outstanding writes are indexed here, by field and direct branch.
        self.patches: defaultdict[int, dict[int | None, int]] = defaultdict(dict)

    def missing(self, refs: Iterable[Ref]) -> dict[Ref, None]:
        return {ref: None for ref in refs if ref not in self.available}

    def require_value(
        self,
        index: int,
        consumer: Ref | None = None,
        *,
        needed: dict[int, None] | None = None,
    ) -> None:
        if Ref(index, Attr.VALUE) not in self.available:
            if needed is not None:
                needed[index] = None
                return
            path = self.dependency_path(index, consumer)
            raise ValueError(f'layout needs a value before its assignment is ready: {path}')

    def dependency_path(self, index: int, consumer: Ref | None = None) -> str:
        ref = Ref(index, Attr.VALUE)
        path = []
        seen = set()
        while True:
            name = self.analysis.names[ref.index]
            path.append(f'{name}.{ref.attr.value}')
            if ref.attr is not Attr.VALUE or ref.index in seen or ref.index not in self.patches:
                break
            seen.add(ref.index)
            _, missing = self.actions[min(self.patches[ref.index].values())]
            if not missing:
                break
            ref = next(iter(missing))
        if consumer is not None and ref.index == consumer.index:
            if ref.attr is Attr.SIZE and consumer.attr is Attr.COUNT:
                path.append(f'{name}.count')
            path.append(path[0])
        return ' -> '.join(path)

    def finish(self):
        if self.patches:
            path = self.dependency_path(min(self.patches))
            raise ValueError(f'cyclic assignment: {path}')
        if self.waiting:
            raise ValueError('unresolved assignment dependencies')

    def comparison(
        self,
        target: Site,
        expected: Expr,
        branch: int | None,
        origin: str | None,
    ) -> Check:
        field = self.analysis.field(target.index)
        return Check(only_selected(field, branch, field == expected), origin)

    def prepare(
        self,
        wire: Wire,
        path: Sequence[Site],
        info: ExprInfo,
        origin: str | None,
    ) -> Expr | None:
        """Schedule a single assigned SET or compare a value read from the wire."""
        target = path[0]
        if any(ref.index == target.index for ref in info.refs):
            raise ValueError(f'self-referential assignment to {target.name}')

        expr = info.expr
        missing = self.missing(info.refs)
        if not wire.signed:
            folded = info.simplified(target.index)
            if folded is not expr:
                deps = self.missing(references(folded))
                # A later count field must not replace an input measurement
                # that can already supply a length needed by an earlier field.
                if (
                    not self.encoding
                    or deps.keys() <= missing.keys()
                    or not any(self.input_measure(ref) for ref in missing)
                ):
                    expr, missing = folded, deps
        if not missing:
            return Expr(ExprOp.ASSIGNED, (expr,)) if self.encoding else expr

        branch = None
        if len(path) == 2 and path[-1].role is Role.BRANCH:
            branch = path[-1].index
        elif len(path) != 1:
            raise ValueError('forward assignment requires a field or a direct choice branch')

        early = self.from_input(expr, missing) if self.encoding else None
        if not self.encoding or early is not None:
            self.enqueue(self.comparison(target, expr, branch, origin), missing)
            return None if early is None else Expr(ExprOp.ASSIGNED, (early,))

        self.enqueue(Patch(target, Expr(ExprOp.ASSIGNED, (expr,)), wire, branch, origin), missing)
        return None

    def enqueue(self, action: Patch | Check, missing: dict[Ref, None]) -> None:
        order = len(self.actions)
        self.actions.append((action, missing))
        if isinstance(action, Patch):
            self.patches[action.target.index][action.branch] = order
        for ref in missing:
            self.waiting[ref].append(order)

    def awaits_patch(self, path: Sequence[Site]) -> bool:
        if not path or path[0].index not in self.patches:
            return False
        if len(path) == 1:
            return True
        return (
            len(path) == 2
            and path[-1].role is Role.BRANCH
            and path[-1].index in self.patches[path[0].index]
        )

    def defer_check(
        self,
        info: ExprInfo,
        expr: Expr,
        path: Sequence[Site],
        origin: str | None,
    ) -> bool:
        """Promote a check only if its active candidate has a stable record."""
        pending_value = ExprOp.VALUE in info.context and self.awaits_patch(path)
        if not pending_value and not self.missing(info.refs):
            return False
        if info.context.intersection((ExprOp.POS, ExprOp.INDEX_VAR)):
            raise ValueError('deferred assertion cannot move a position or index')
        if path:
            target = path[0]
            if (
                target.name is None
                or len(path) > 2
                or (len(path) == 2 and path[-1].role is not Role.BRANCH)
            ):
                raise ValueError('deferred assertion cannot leave this candidate scope')
            field = self.analysis.field(target.index)
            expr = rewrite(expr, lambda term: field if term._op == ExprOp.VALUE else None)
            if len(path) == 2:
                expr = only_selected(field, path[-1].index, expr)
        # The injected absence test only needs the result tag. Only user
        # operands must remain readable as scalars after the candidate ends.
        indices = {ref.index for ref in info.refs if ref.attr is Attr.VALUE}
        if ExprOp.VALUE in info.context:
            indices.add(path[0].index)
        if any(not self.analysis.scalar(index) for index in indices):
            raise ValueError('deferred assertion requires stable scalar field references')
        self.enqueue(Check(expr, origin), self.missing(references(expr)))
        return True

    def input_measure(self, ref: Ref) -> bool:
        return ref.attr is Attr.COUNT or (
            ref.attr is Attr.SIZE and self.analysis.result_type(ref.index) is ResultType.BYTES
        )

    def from_input(self, expr: Expr, missing: dict[Ref, None]) -> Expr | None:
        # These measurements are available from the payload itself. An optional
        # supplied value for the assignment target never makes it ready.
        if not all(self.input_measure(ref) for ref in missing):
            return None

        def shortcut(term: Expr) -> Expr | None:
            ref = reference(term)
            if ref not in missing:
                return None
            # The field's INPUT has not run yet. Read from the Struct input.
            site = self.analysis.constraints.field_sites[ref.index]
            if ref.attr is Attr.COUNT:
                return Expr(ExprOp.INPUT_COUNT, (site,))
            size = Expr(ExprOp.INPUT_SIZE, (site,))
            return size * 8 if term._op == ExprOp.BITSIZEOF else size

        return rewrite(expr, shortcut)

    def publish(self, index: int, attr: Attr) -> None:
        ref = Ref(index, attr)
        self.available.add(ref)
        for order in self.waiting.pop(ref, ()):
            action, missing = self.actions[order]
            del missing[ref]
            if not missing:
                heappush(self.ready, (order, action))

    def demand(self, required: Collection[int], consumer: Ref) -> Iterator[Patch | Check]:
        """An extent now needs a pending value. Try payload measurements only.

        Keep the original action waiting as a check against the wire result.
        Do not consume a later iterator just because some other field finished.
        """
        while any(index in self.patches for index in required):
            self.request_inputs(required)
            if not self.ready:
                break
            yield from self.drain()
        for index in required:
            self.require_value(index, consumer)

    def request_inputs(self, required: Collection[int]) -> None:
        visited = set()
        stack = list(required)
        while stack:
            index = stack.pop()
            if index in visited:
                continue
            visited.add(index)
            for order in self.patches.get(index, {}).values():
                patch, missing = self.actions[order]
                assert isinstance(patch, Patch)
                early = self.from_input(patch.source, missing)
                if early is None:
                    stack.extend(ref.index for ref in missing if ref.attr is Attr.VALUE)
                    continue
                # Only an assigned(...) source can request a payload snapshot.
                expected, = patch.source._args
                check = self.comparison(patch.target, expected, patch.branch, patch.origin)
                self.actions[order] = check, missing
                heappush(self.ready, (order, replace(patch, source=early)))

    def resolve(self, current: Site) -> Iterator[Patch | Check]:
        # The active field has its final extent, even if its slot is reserved.
        index = current.index
        result = self.analysis.result_type(index)
        self.publish(index, Attr.SIZE)
        if result is ResultType.LIST:
            self.publish(index, Attr.COUNT)
        elif result is ResultType.CHOICE:
            self.publish(index, Attr.BRANCH)
        if index not in self.patches:
            self.publish(index, Attr.VALUE)
        yield from self.drain()

    def drain(self) -> Iterator[Patch | Check]:
        while self.ready:
            _, action = heappop(self.ready)
            if isinstance(action, Patch):
                index = action.target.index
                del self.patches[index][action.branch]
                # At a Choice join every possible branch must have a producer.
                if not self.patches[index]:
                    del self.patches[index]
                    self.publish(index, Attr.VALUE)
            yield action
