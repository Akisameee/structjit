"""Schedule assignments as their field properties become available during lowering."""

from collections import defaultdict
from dataclasses import dataclass, replace
from heapq import heappop, heappush

from .dependencies import Attr, Ref, reads, reference
from .expr import Expr
from .ir import Role, Site, Wire, WireType
from .nodes import Assert, BytesNode, ChoiceNode, EmptyNode, RepeatNode


@dataclass(frozen=True, slots=True)
class Action:
    target: Site
    expr: Expr
    selected: Expr | None
    wire: Wire | None
    checks: tuple[Assert, ...]


def _uses(expr, op):
    return isinstance(expr, Expr) and (
        expr._op == op or any(_uses(arg, op) for arg in expr._args)
    )


def _replace(expr, rewrite):
    if not isinstance(expr, Expr):
        return expr
    result = rewrite(expr)
    if result is not None:
        return result
    return Expr(expr._op, tuple(_replace(arg, rewrite) for arg in expr._args))


class Assignments:
    """One queue per Struct. A ready action emits IR once, executed on each retry."""

    def __init__(self, fields, encoding):
        self.fields = tuple(field for field in fields if not isinstance(field, Assert))
        self.indices = {
            field.name: index
            for index, field in enumerate(self.fields)
            if field.name is not None
        }
        self.encoding = encoding
        self.available = set()
        self.waiting = defaultdict(list)
        self.actions = []
        self.ready = []
        self.pending = defaultdict(set)
        self.after_write = {}

    def field(self, name):
        if name not in self.indices:
            raise NameError(f'unknown assignment source this.{name}')
        return Expr('field', (self.indices[name], name))

    def measure(self, kind, name):
        field = self.field(name)
        node = self.fields[field._args[0]].node
        if kind == 'countof' and not isinstance(node, RepeatNode):
            raise TypeError(f'countof requires a repeated field, got this.{name}')
        if kind == 'branchof' and not isinstance(node, ChoiceNode):
            raise TypeError(f'branchof requires a choice field, got this.{name}')
        return Expr(kind, (field,))

    def require_value(self, index, consumer=None):
        if index in self.pending:
            path = self.dependency_path(index, consumer)
            raise ValueError(f'layout needs a value before its assignment is ready: {path}')

    def dependency_path(self, index, consumer=None):
        ref = Ref(index, Attr.VALUE)
        path = []
        seen = set()
        while True:
            name = self.fields[ref.index].name
            path.append(f'{name}.{ref.attr.value}')
            if ref in seen or ref.attr is not Attr.VALUE or ref.index not in self.pending:
                break
            seen.add(ref)
            _, missing = self.actions[min(self.pending[ref.index])]
            if not missing:
                break
            ref = next(iter(missing))
        if consumer is not None and ref.index == consumer.index:
            if ref.attr is Attr.SIZE and consumer.attr is Attr.COUNT:
                path.append(f'{name}.count')
            path.append(path[0])
        return ' -> '.join(path)

    def finish(self):
        if self.pending:
            path = self.dependency_path(min(self.pending))
            raise ValueError(f'cyclic assignment: {path}')
        if self.waiting:
            raise ValueError('unresolved assignment dependencies')

    def prepare(self, node, path, expr):
        """Return local checks, an immediate expression and a reservation flag."""
        target = path[0]
        dependencies = dict.fromkeys(reads(expr))
        if any(ref.index == target.index for ref in dependencies):
            raise ValueError(f'self-referential assignment to {target.name}')
        missing = {ref: None for ref in dependencies if ref not in self.available}
        if not missing:
            return node.assertions, expr, False

        selected = None
        if len(path) == 2 and path[-1].role is Role.BRANCH:
            selected = self.measure('branchof', target.name) == path[-1].index
        elif len(path) != 1:
            raise ValueError('forward assignment requires a field or a direct choice branch')

        early = self.from_input(expr, missing) if self.encoding else None
        wire = None
        checks, delayed = node.assertions, ()
        if self.encoding and early is None:
            wire = Wire(WireType.INTEGER, node.bits, node.signed, node.endian)
            checks, delayed = self.split_checks(target, checks)
        action = Action(target, expr, selected, wire, delayed)
        order = self.enqueue(action, missing)
        if wire is not None:
            self.pending[target.index].add(order)
        return checks, early, wire is not None

    def enqueue(self, action, missing):
        order = len(self.actions)
        self.actions.append((action, missing))
        for ref in missing:
            self.waiting[ref].append(order)
        return order

    def wait_check(self, expr, needed, selected):
        if selected is not None:
            expr = Expr('or', (selected == 0, expr))
        self.enqueue(Assert(expr), {Ref(index, Attr.VALUE): None for index in needed})

    def from_input(self, expr, missing):
        # These measurements are available from the payload itself. An optional
        # supplied value for the assignment target never makes it ready.
        for ref in missing:
            node = self.fields[ref.index].node
            if ref.attr is Attr.COUNT or (ref.attr is Attr.SIZE and isinstance(node, BytesNode)):
                continue
            return None

        def shortcut(term):
            ref = reference(term)
            if ref not in missing:
                return None
            args = term._args[0]._args
            if ref.attr is Attr.COUNT:
                return Expr('input_count', args)
            size = Expr('input_size', args)
            return size * 8 if term._op == 'bitsizeof' else size

        return _replace(expr, shortcut)

    def split_checks(self, target, checks):
        delayed = []
        local = []
        field = self.field(target.name)
        for check in checks:
            if not _uses(check.expr, 'value'):
                local.append(check)
            elif check.kind != 'match' or _uses(check.expr, 'pos'):
                raise ValueError('deferred assignment cannot move a position-dependent check')
            else:
                expr = _replace(check.expr, lambda term: field if term._op == 'value' else None)
                delayed.append(Assert(expr))
        return tuple(local), tuple(delayed)

    def choice_checks(self, target, branches, checks):
        if target.index not in self.pending or not checks:
            return checks
        local, delayed = self.split_checks(target, checks)
        if delayed and isinstance(branches[-1][1], EmptyNode):
            absent = self.measure('branchof', target.name) == len(branches) - 1
            delayed = tuple(Assert(Expr('or', (absent, check.expr))) for check in delayed)
        self.after_write[target.index] = delayed
        return local

    def publish(self, index, attr):
        ref = Ref(index, attr)
        self.available.add(ref)
        for order in self.waiting.pop(ref, ()):
            action, missing = self.actions[order]
            del missing[ref]
            if not missing:
                heappush(self.ready, (order, action))

    def demand(self, required, consumer):
        """An extent now needs a pending value. Try payload measurements only.

        Keep the original action waiting as a check against the wire result.
        Do not consume a later iterator just because some other field finished.
        """
        while any(index in self.pending for index in required):
            self.request_inputs(required)
            if not self.ready:
                break
            yield from self.drain()
        for index in required:
            self.require_value(index, consumer)

    def request_inputs(self, required):
        visited = set()
        stack = list(required)
        while stack:
            index = stack.pop()
            if index in visited:
                continue
            visited.add(index)
            for order in self.pending.get(index, ()):
                action, missing = self.actions[order]
                early = self.from_input(action.expr, missing)
                if early is None:
                    stack.extend(ref.index for ref in missing if ref.attr is Attr.VALUE)
                    continue
                self.actions[order] = replace(action, wire=None, checks=()), missing
                heappush(self.ready, (order, replace(action, expr=early)))

    def resolve(self, current):
        # The active field has its final extent, even if its slot is reserved.
        index = current.index
        node = self.fields[index].node
        self.publish(index, Attr.END)
        self.publish(index, Attr.SIZE)
        if isinstance(node, RepeatNode):
            self.publish(index, Attr.COUNT)
        if isinstance(node, ChoiceNode):
            self.publish(index, Attr.BRANCH)
        if index not in self.pending:
            self.publish(index, Attr.VALUE)
        yield from self.drain()

    def drain(self):
        while self.ready:
            order, action = heappop(self.ready)
            after_write = ()
            if isinstance(action, Action) and action.wire is not None:
                index = action.target.index
                self.pending[index].remove(order)
                # At a Choice join every possible branch must have a producer.
                if not self.pending[index]:
                    del self.pending[index]
                    self.publish(index, Attr.VALUE)
                    after_write = self.after_write.pop(index, ())
            yield action, after_write
