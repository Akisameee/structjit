"""Rewrite existing search instructions without changing ordered dispatch or commit."""

from collections import defaultdict
from dataclasses import dataclass, replace
from graphlib import CycleError, TopologicalSorter
from math import gcd, inf

from ..dependencies import Attr, Ref, reference
from ..expr import Expr
from ..ir import Block, DefaultType, Edge, Graph, ResultType, Role, WireType
from .analysis import Index, Relations, unsigned_range
from .domain import Interval

_CTX = Expr('ctx')
_LIMIT = 1 << 63


def _fold(expr, known):
    """Only substitute values already checked by a successful field exit."""
    if not isinstance(expr, Expr):
        return expr
    op, args = expr._op, expr._args
    if op == 'field':
        return known.get(args[0], expr)
    if op in ('buffer', 'byte_bits'):
        folded = tuple(_fold(arg, known) for arg in args)
        if any(a is not b for a, b in zip(args, folded, strict=True)):
            return Expr(op, folded)
        return expr
    if op not in ('+', '*', '%', '//'):
        return expr
    a, b = (_fold(arg, known) for arg in args)
    if type(a) is int and type(b) is int and 0 <= a < _LIMIT and 0 <= b < _LIMIT:
        if op == '+':
            result = a + b
        elif op == '*':
            result = a * b
        elif b:
            result = a % b if op == '%' else a // b
        else:
            return expr
        if result < _LIMIT:
            return result
    return expr


def _constants(index):
    known = {}
    for site, guard in index.guards:
        if guard._op != '==' or unsigned_range(index.ops.get(site)) is None:
            continue
        left, right = guard._args
        if (
            index.ops[site].site.role is Role.FIELD
            and isinstance(left, Expr)
            and left._op == 'value'
            and left._args == (site,)
            and type(right) is int
        ):
            known[index.ops[site].site.index] = right
    return known


def _bound(expr, domains):
    """Upper bound on total unsigned expressions. None excludes unsafe speculation."""
    if type(expr) in (int, bool):
        return int(expr) if 0 <= expr < _LIMIT else None
    if not isinstance(expr, Expr):
        return None
    op, args = expr._op, expr._args
    ref = reference(expr)
    if ref is not None:
        upper = domains.get(ref)
        if op == 'sizeof':
            return upper // 8 if upper is not None and ('aligned', ref.index) in domains else None
        return upper
    if op == 'literal':
        return _bound(args[0], domains)
    if op == 'value' and args:
        return domains.get(('value', args[0]))
    if op == '.' and args[0]._op == 'ctx':
        return _LIMIT - 1
    if len(args) != 2:
        return None
    a, b = (_bound(arg, domains) for arg in args)
    if a is None or b is None:
        return None
    if op in ('==', '!=', '<', '<=', '>', '>=', 'and', 'or', 'min_len', 'max_len'):
        return 1
    if op == '&':
        return min(a, b)
    if op in ('|', '^'):
        return (1 << max(a, b).bit_length()) - 1
    if op in ('+', '*'):
        upper = a + b if op == '+' else a * b
        return upper if upper < _LIMIT else None
    if op in ('//', '%') and type(args[1]) is int and b > 0:
        return a // b if op == '//' else b - 1
    return None


@dataclass(frozen=True, slots=True)
class Summary:
    size: Interval
    safe: bool


def _safe(index, domains, children, root):
    # An early mismatch must never hide an exception on the original path.
    # In particular, consuming an encoding iterable can run arbitrary Python.
    if index.plan.encoding:
        return False
    aligned = root
    has_bytes = False
    for result in index.plan.results:
        if result.type is ResultType.STRUCT:
            child = children.get(result.target)
            if child is None or not child.safe:
                return False
            if child.size.exact is None or child.size.exact % 8:
                aligned = False
    for op in index.ops.values():
        if any(_bound(arg, domains) is None for arg in op.inputs if arg is not None):
            return False
        wire = op.wire
        if wire is None:
            continue
        if wire.type is WireType.BYTES:
            has_bytes = True
        elif wire.type is WireType.PADDING:
            if type(op.inputs[0]) is not int or op.inputs[0] % 8:
                aligned = False
        elif wire.type is WireType.INTEGER and wire.bits % 8:
            aligned = False
    if has_bytes and not aligned:
        return False
    return all(
        edge.guard is None or _bound(edge.guard, domains) is not None
        for block in index.plan.blocks
        for edge in block.edges
    )


def _conjoin(a, b):
    return b if a is None else Expr('and', (a, b))


def _apply(plan, inputs, guards, heads):
    # A guard inside an existing straight-line block requires a new continuation.
    # Keep original block numbers stable, including CALL and RESUME destinations.
    blocks = list(plan.blocks)
    for number, block in enumerate(plan.blocks):
        dest = number
        ops = []
        for offset, op in enumerate(block.ops):
            if (number, offset) in inputs:
                op = replace(op, inputs=inputs[number, offset])
            ops.append(op)
            guard = guards.get((number, offset))
            if guard is not None:
                if offset + 1 == len(block.ops) and len(block.edges) == 1:
                    edge = block.edges[0]
                    test = guard if edge.guard is None else _conjoin(guard, edge.guard)
                    block = replace(block, edges=(replace(edge, guard=test),))
                else:
                    after = len(blocks)
                    blocks[dest] = Block(tuple(ops), (Edge(after, guard),))
                    blocks.append(None)
                    dest = after
                    ops = []
        edges = block.edges
        if number in heads:
            required, more, stop = edges
            edges = (required, replace(more, guard=_CTX.i < _CTX.hi), stop)
        blocks[dest] = Block(tuple(ops), edges)
    return replace(plan, blocks=tuple(blocks))


def _key(expr):
    # Expr.__eq__ builds a predicate, so compare syntax only on proven pure operands.
    if isinstance(expr, Expr):
        return expr._op, tuple(map(_key, expr._args))
    return type(expr), expr


def _counts(width, limits, bounds, inferred):
    """Invert lower/upper length bounds with ceil/floor integer division."""
    low, high = bounds
    check = None
    maxima = {_key(length) for kind, length in limits if kind == 'max_len'}
    for kind, length in limits:
        minimum = kind == 'min_len'
        bits = width.hi if minimum else width.lo
        if not 0 < bits < _LIMIT // 16:
            continue
        factor = gcd(bits, 8)
        divisor = bits // factor
        total = length if factor == 8 else length * (8 // factor)
        if minimum and type(low) is int and low == 0:
            if divisor == 1:
                low = total
            elif width.exact is not None and _key(length) in maxima and isinstance(total, Expr):
                check = _conjoin(check, total % divisor == 0)
                low = total // divisor
            else:
                low = (total + (divisor - 1)) // divisor
        if not minimum and high is None:
            high = total if divisor == 1 else total // divisor

    # Context (e.g. a fixed header, trailer and enclosing length bound) can
    # tighten a repeat even if it carries no explicit length annotation.
    if inferred is not None:
        if type(low) is int and low < inferred.lo < _LIMIT:
            low = inferred.lo
        if (high is None or type(high) is int) and inferred.hi < _LIMIT:
            high = inferred.hi if high is None else min(high, inferred.hi)
    return (low, high), check


def _suffix(width, limits, bounds, domains, *, encoding=False):
    """After i items, can any remaining suffix still meet the length bounds?"""
    low, high = bounds
    if width.exact is not None or width.hi == inf:
        return None
    if encoding:
        # INIT has already materialized and validated the actual input count.
        low = high = _CTX.hi
    else:
        lower, upper = (_bound(count, domains) for count in bounds)
        if lower is None or upper is None or max(lower, upper) * width.hi >= _LIMIT // 4:
            return None
    check = None
    for kind, length in limits:
        # size + (count - i) * bits vs length * 8, without unsigned subtraction.
        minimum = kind == 'min_len'
        count, bits = (high, width.hi) if minimum else (low, width.lo)
        possible = _CTX.size_bits + count * bits
        needed = length * 8 + _CTX.i * bits
        test = possible >= needed if minimum else possible <= needed
        check = _conjoin(check, test)
    if encoding and check is not None:
        # Bound both sums even when an unbounded iterable supplies the count.
        large = _CTX.hi > (_LIMIT // 4 - 1) // width.hi
        check = Expr('or', (large, check))
    return check


def _local_suffix(index, site, width, limits, domains):
    """Only skip a pure integer loop up to its own mandatory size checks."""
    plan = index.plan
    loop = index.ops[site]
    if loop.site.role is not Role.FIELD or width.exact is not None or width.hi == inf:
        return None
    item = plan.results[site].parts[0]
    if plan.results[item].type not in (ResultType.INTEGER, ResultType.CHOICE):
        return None
    parts = plan.results[item].parts or (item,)
    if not all(unsigned_range(index.ops.get(part)) is not None for part in parts):
        return None
    for part in {site, item, *parts}:
        if part != site and (
            part in index.assignments or index.entries[part].default_type is not DefaultType.NONE
        ):
            return None
        if any(_bound(test, domains) is None for test in index.conditions.get(part, ())):
            return None

    hint = None
    patches = index.assignments.get(site, ())
    if patches:
        # A direct size assignment at FINISH is an equality with an optional
        # original input. Never read the reserved field's VALUE here.
        if len(patches) != 1:
            return None
        patch = patches[0]
        source = patch.inputs[1]._args[0]
        owner = patch.site
        if (
            source._op != 'sizeof'
            or reference(source) != Ref(loop.site.index, Attr.SIZE)
            or _bound(source, domains) is None
            or plan.results[owner.id].type is not ResultType.INTEGER
            or owner.index >= loop.site.index
        ):
            return None
        hint = Expr('input_hint', (owner.index, owner.name))
        limits = [('min_len', hint), ('max_len', hint)]
    else:
        # Only earlier, immutable scalar lengths are stable throughout a loop.
        limits = [
            (kind, length)
            for kind, length in limits
            if type(length) is int or (
                isinstance(length, Expr)
                and length._op == 'field'
                and length._args[0] < loop.site.index
            )
        ]
    suffix = _suffix(width, limits, loop.inputs, domains, encoding=plan.encoding)
    if suffix is not None and plan.encoding:
        if hint is not None:
            suffix = Expr('or', (hint >= _LIMIT // 16, suffix))
        # Query this lazily, only when we would actually skip input conversion.
        suffix = Expr('or', (suffix, _CTX.opaque_items))
    return suffix


def _repetitions(index, widths, facts, domains, inputs, guards, heads, *, safe):
    lengths = defaultdict(dict)
    for site, guard in index.guards:
        if site not in index.inits:
            continue
        if guard._op in ('min_len', 'max_len'):
            length = guard._args[1]
            kinds = (guard._op,)
        elif guard._op == '==' and not index.plan.encoding:
            # A delayed assignment check alone can specify the exact target.
            length, size = guard._args
            loop = index.entries[site]
            if (
                loop.role is not Role.FIELD
                or not isinstance(size, Expr)
                or size._op != 'sizeof'
                or reference(size) != Ref(loop.index, Attr.SIZE)
                or _bound(size, domains) is None
                or not isinstance(length, Expr)
                or length._op != 'field'
                or length._args[0] >= loop.index
            ):
                continue
            kinds = ('min_len', 'max_len')
        else:
            continue
        maximum = _bound(length, domains)
        if maximum is not None and maximum < _LIMIT // 16:
            for kind in kinds:
                lengths[site][kind, _key(length)] = (kind, length)

    for site, position in index.inits.items():
        op = index.ops[site]
        limits = tuple(lengths[site].values())
        item = index.plan.results[site].parts[0]
        width = widths[item]
        if not safe:
            suffix = _local_suffix(index, site, width, limits, domains)
            if suffix is not None:
                guards[index.leaves[item]] = suffix
            continue
        count = facts.fields[op.site.index].count if op.site.role is Role.FIELD else None
        bounds, check = _counts(width, limits, inputs.get(position, op.inputs), count)
        if check is not None:
            guards[position] = check
        if any(a is not b for a, b in zip(bounds, op.inputs, strict=True)):
            inputs[position] = bounds
        if op.inputs[1] is None and bounds[1] is not None:
            heads.add(index.plan.blocks[position[0]].edges[0].target)
        suffix = _suffix(width, limits, bounds, domains)
        if suffix is not None:
            guards[index.leaves[item]] = suffix


def transform(plan, children, *, root):
    index = Index(plan)
    widths = index.widths({i: child.size for i, child in children.items()})
    relations = Relations(index, widths)
    facts = relations.solve()
    domains = {}
    for i, op in index.ops.items():
        domain = unsigned_range(op)
        if domain is not None:
            domains['value', i] = domain.hi
    for site in plan.fields:
        result = plan.results[site.id]
        domains[Ref(site.index, Attr.SIZE)] = min(_LIMIT - 1, widths[site.id].hi)
        if site.id in relations.aligned:
            domains['aligned', site.index] = True
        if result.type is ResultType.LIST:
            domains[Ref(site.index, Attr.COUNT)] = _LIMIT - 1
        if result.type is ResultType.CHOICE:
            domains[Ref(site.index, Attr.BRANCH)] = len(result.parts) - 1
        if ('value', site.id) in domains:
            domains[Ref(site.index, Attr.VALUE)] = domains['value', site.id]
    safe = _safe(index, domains, children, root)
    summary = Summary(facts.size, safe)
    known = _constants(index)
    inputs = {}
    guards = {}
    heads = set()
    if known:
        for number, block in enumerate(plan.blocks):
            for offset, op in enumerate(block.ops):
                if op.inputs and (op.wire is None or op.wire.type is WireType.BYTES):
                    args = tuple(_fold(arg, known) for arg in op.inputs)
                    if any(a is not b for a, b in zip(args, op.inputs, strict=True)):
                        inputs[number, offset] = args

    if safe and facts.feasible:
        for site, field in zip(plan.fields, facts.fields, strict=True):
            if field.value is None or site.index in known:
                continue
            original = unsigned_range(index.ops[site.id])
            ref = Expr('field', (site.index, site.name))
            test = None
            if field.value.lo > original.lo:
                test = ref >= field.value.lo
            if field.value.hi < original.hi:
                test = _conjoin(test, ref <= field.value.hi)
            if test is not None:
                guards[index.leaves[site.id]] = test

    if facts.feasible:
        _repetitions(index, widths, facts, domains, inputs, guards, heads, safe=safe)
    if inputs or guards:
        plan = _apply(plan, inputs, guards, heads)
    return plan, summary


def optimize(plan: Graph) -> Graph:
    """Optimize a standalone graph. Unresolved calls are conservatively opaque."""
    return transform(plan, {}, root=True)[0]


def optimize_plans(plans, bindings, root):
    """Summarize callees first. Recursive or unresolved calls stay conservative."""
    summaries = {}
    optimized = {}
    dependencies = {cls: binding.children for cls, binding in bindings.items()}
    try:
        order = tuple(TopologicalSorter(dependencies).static_order())
    except CycleError:
        return plans
    for cls in order:
        children = {
            i: summaries[target]
            for i, target in enumerate(bindings[cls].children)
        }
        optimized[cls], summaries[cls] = transform(plans[cls], children, root=cls is root)
    return {cls: optimized[cls] for cls in plans}
