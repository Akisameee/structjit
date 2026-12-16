"""Schedule writes and assertions on the field properties they consume."""

from collections import defaultdict
from dataclasses import dataclass, replace
from heapq import heappop, heappush

from .dependencies import Attr, Ref, reads, reference
from .expr import Expr
from .ir import Role, Site, Wire, WireType
from .nodes import Assert, BytesNode, ChoiceNode, EmptyNode, IntegerNode, RepeatNode


@dataclass(frozen=True, slots=True)
class Patch:
    target: Site
    source: Expr
    wire: Wire
    branch: int | None


def _scalar(node):
    if isinstance(node, ChoiceNode):
        return all(_scalar(child) for _, child in node.branches)
    return isinstance(node, (IntegerNode, EmptyNode))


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
        # Only outstanding writes are indexed here, by field and direct branch.
        self.patches = defaultdict(dict)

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

    def missing(self, expr, indices=None):
        return {
            ref: None
            for ref in reads(expr, indices)
            if ref not in self.available
        }

    def require_value(self, index, consumer=None, *, needed=None):
        if Ref(index, Attr.VALUE) not in self.available:
            if needed is not None:
                needed[index] = None
                return
            path = self.dependency_path(index, consumer)
            raise ValueError(f'layout needs a value before its assignment is ready: {path}')

    def dependency_path(self, index, consumer=None):
        ref = Ref(index, Attr.VALUE)
        path = []
        seen = set()
        while True:
            name = self.fields[ref.index].name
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

    def comparison(self, target, expected, branch):
        check = self.field(target.name) == expected
        if branch is not None:
            inactive = self.measure('branchof', target.name) != branch
            check = Expr('or', (inactive, check))
        return Assert(check)

    def prepare(self, node, path, expr, layout):
        """Schedule a single assigned SET or compare a value read from the wire."""
        target = path[0]
        if any(ref.index == target.index for ref in reads(expr)):
            raise ValueError(f'self-referential assignment to {target.name}')

        missing = self.missing(expr)
        if layout is not None and not node.signed:
            folded = layout.simplify(expr, target.index)
            if folded is not expr:
                deps = self.missing(folded)
                # A later count field must not replace an input measurement
                # that can already supply a length needed by an earlier field.
                if (
                    not self.encoding
                    or deps.keys() <= missing.keys()
                    or not any(self.input_measure(ref) for ref in missing)
                ):
                    expr, missing = folded, deps
        if not missing:
            return Expr('assigned', (expr,)) if self.encoding else expr

        branch = None
        if len(path) == 2 and path[-1].role is Role.BRANCH:
            branch = path[-1].index
        elif len(path) != 1:
            raise ValueError('forward assignment requires a field or a direct choice branch')

        early = self.from_input(expr, missing) if self.encoding else None
        if not self.encoding or early is not None:
            self.enqueue(self.comparison(target, expr, branch), missing)
            return None if early is None else Expr('assigned', (early,))

        wire = Wire(WireType.INTEGER, node.bits, node.signed, node.endian)
        self.enqueue(Patch(target, Expr('assigned', (expr,)), wire, branch), missing)
        return None

    def enqueue(self, action, missing):
        order = len(self.actions)
        self.actions.append((action, missing))
        if isinstance(action, Patch):
            self.patches[action.target.index][action.branch] = order
        for ref in missing:
            self.waiting[ref].append(order)

    def awaits_patch(self, path):
        if not path or path[0].index not in self.patches:
            return False
        if len(path) == 1:
            return True
        return (
            len(path) == 2
            and path[-1].role is Role.BRANCH
            and path[-1].index in self.patches[path[0].index]
        )

    def defer_check(self, expr, path, *, skip_absent):
        """A field or direct alternative may promote a scalar check to Struct exit.

        An item, cursor or deeper alternative has no stable record at that exit.
        Checks that are ready stay on the original edge, including inside loops.
        """
        if not self.missing(expr) and not (self.awaits_patch(path) and _uses(expr, 'value')):
            return False
        if _uses(expr, 'pos') or _uses(expr, 'i'):
            raise ValueError('deferred assertion cannot move a position or index')
        if path:
            target = path[0]
            if target.name is None or len(path) > 2 or (
                len(path) == 2 and path[-1].role is not Role.BRANCH
            ):
                raise ValueError('deferred assertion cannot leave this candidate scope')
            if _uses(expr, 'value'):
                field = self.field(target.name)
                expr = _replace(expr, lambda term: field if term._op == 'value' else None)
            if len(path) == 2:
                inactive = self.measure('branchof', target.name) != path[-1].index
                expr = Expr('or', (inactive, expr))
            elif skip_absent:
                branches = self.fields[target.index].node.branches
                if isinstance(branches[-1][1], EmptyNode):
                    absent = self.measure('branchof', target.name) == len(branches) - 1
                    expr = Expr('or', (absent, expr))
        for ref in reads(expr):
            if ref.attr is Attr.VALUE and not _scalar(self.fields[ref.index].node):
                raise ValueError('deferred assertion requires stable scalar field references')
        self.enqueue(Assert(expr), self.missing(expr))
        return True

    def input_measure(self, ref):
        node = self.fields[ref.index].node
        return ref.attr is Attr.COUNT or (ref.attr is Attr.SIZE and isinstance(node, BytesNode))

    def from_input(self, expr, missing):
        # These measurements are available from the payload itself. An optional
        # supplied value for the assignment target never makes it ready.
        if not all(self.input_measure(ref) for ref in missing):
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
        while any(index in self.patches for index in required):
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
            for order in self.patches.get(index, {}).values():
                patch, missing = self.actions[order]
                early = self.from_input(patch.source, missing)
                if early is None:
                    stack.extend(ref.index for ref in missing if ref.attr is Attr.VALUE)
                    continue
                # Only an assigned(...) source can request a payload snapshot.
                expected, = patch.source._args
                self.actions[order] = self.comparison(patch.target, expected, patch.branch), missing
                heappush(self.ready, (order, replace(patch, source=early)))

    def resolve(self, current):
        # The active field has its final extent, even if its slot is reserved.
        index = current.index
        node = self.fields[index].node
        self.publish(index, Attr.SIZE)
        if isinstance(node, RepeatNode):
            self.publish(index, Attr.COUNT)
        if isinstance(node, ChoiceNode):
            self.publish(index, Attr.BRANCH)
        if index not in self.patches:
            self.publish(index, Attr.VALUE)
        yield from self.drain()

    def drain(self):
        while self.ready:
            order, action = heappop(self.ready)
            if isinstance(action, Patch):
                index = action.target.index
                del self.patches[index][action.branch]
                # At a Choice join every possible branch must have a producer.
                if not self.patches[index]:
                    del self.patches[index]
                    self.publish(index, Attr.VALUE)
            yield action
