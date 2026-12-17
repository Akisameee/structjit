"""Rewrite existing search instructions without changing ordered dispatch or commit."""

from collections import defaultdict
from dataclasses import replace
from math import gcd

from ..dependencies import Attr, Ref
from ..domain import LIMIT, measure
from ..expr import Expr, ExprOp, conjunction, rewrite, structural_key
from ..ir import Block, Edge, Graph, Role, WireType
from .analysis import Index, analyze

_CTX = Expr(ExprOp.CONTEXT)


def _fold(expr, known):
    """The solver's future constraints must never become replacement values."""
    def fold(term):
        if term._op in (ExprOp.BUFFER, ExprOp.BYTE_BITS):
            return None
        exact = measure(term, known).literal
        return exact if exact is not None and exact < LIMIT else term

    return rewrite(expr, fold)


def _bound(expr, domains):
    upper = measure(expr, domains).bounds.hi
    return upper if upper < LIMIT else None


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
                    test = guard if edge.guard is None else conjunction(guard, edge.guard)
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


def _counts(width, limits, bounds, inferred):
    """Invert lower/upper length bounds with ceil/floor integer division."""
    low, high = bounds
    check = None
    maxima = {structural_key(length) for kind, length in limits if kind == 'max_len'}
    for kind, length in limits:
        minimum = kind == 'min_len'
        bits = width.hi if minimum else width.lo
        if not 0 < bits < LIMIT // 16:
            continue
        factor = gcd(bits, 8)
        divisor = bits // factor
        total = length if factor == 8 else length * (8 // factor)
        if minimum and type(low) is int and low == 0:
            if divisor == 1:
                low = total
            elif (
                width.exact is not None
                and structural_key(length) in maxima
                and isinstance(total, Expr)
            ):
                check = conjunction(check, total % divisor == 0)
                low = total // divisor
            else:
                low = (total + (divisor - 1)) // divisor
        if not minimum and high is None:
            high = total if divisor == 1 else total // divisor

    # Context (e.g. a fixed header, trailer and enclosing length bound) can
    # tighten a repeat even if it carries no explicit length annotation.
    if inferred is not None:
        if type(low) is int and low < inferred.lo < LIMIT:
            low = inferred.lo
        if (high is None or type(high) is int) and inferred.hi < LIMIT:
            high = inferred.hi if high is None else min(high, inferred.hi)
    return (low, high), check


def _suffix(width, limits, bounds, domains, *, inferred=None, hint=None, encoding=False):
    """After i items, can any remaining suffix still meet the length bounds?"""
    if width.exact is not None or not 0 < width.hi < LIMIT // 16:
        return None
    low, high = bounds
    if encoding:
        # INIT has already materialized and validated the actual input count.
        low = high = _CTX.hi
    else:
        lower, upper = (_bound(count, domains) for count in bounds)
        if lower is None or upper is None or max(lower, upper) * width.hi >= LIMIT // 4:
            return None

    def possible(minimum, target_bits):
        # size + (count - i) * bits vs target_bits, without unsigned subtraction.
        count, bits = (high, width.hi) if minimum else (low, width.lo)
        actual = _CTX.size_bits + count * bits
        target = target_bits + _CTX.i * bits
        return actual >= target if minimum else actual <= target

    check = None
    for kind, length in limits:
        check = conjunction(check, possible(kind == 'min_len', length * 8))
    if inferred is not None:
        # These bounds include enclosing constraints and remain valid when
        # an optional header was omitted or cannot safely serve as a hint.
        size, count = inferred.size, inferred.count
        if count.lo * width.lo < size.lo < LIMIT // 4:
            check = conjunction(check, possible(True, size.lo))
        if size.hi < min(count.hi * width.hi, LIMIT // 4):
            check = conjunction(check, possible(False, size.hi))
    if hint is not None:
        fits = conjunction(possible(True, hint * 8), possible(False, hint * 8))
        check = conjunction(check, Expr(ExprOp.OR, (hint >= LIMIT // 16, fits)))
    if encoding and check is not None:
        large = _CTX.hi > (LIMIT // 4 - 1) // width.hi
        check = Expr(ExprOp.OR, (large, check))
    return check


def _lengths(plan, facts, loops):
    """Only move lengths whose operands are stable at this loop's entry."""
    lengths = defaultdict(dict)
    for site, kind, length in plan.loop_limits:
        if plan.encoding and isinstance(length, Expr) and length._op != ExprOp.FIELD:
            continue
        maximum = _bound(length, facts.domains)
        if maximum is not None and maximum < LIMIT // 16:
            lengths[site][kind, structural_key(length)] = (kind, length)
    if not plan.encoding:
        for site, index in facts.measured_by.items():
            if site not in loops:
                continue
            length = Expr(ExprOp.FIELD, (index, plan.fields[index].name))
            if facts.domains[Ref(index, Attr.VALUE)].bounds.hi < LIMIT // 16:
                for kind in ('min_len', 'max_len'):
                    lengths[site][kind, structural_key(length)] = (kind, length)
    return lengths


def _repetitions(index, facts, inputs, guards, heads):
    plan = index.plan
    lengths = _lengths(plan, facts, index.inits)
    for site, position in index.inits.items():
        op = plan.blocks[position[0]].ops[position[1]]
        item = plan.results[site].parts[0]
        width = facts.widths[item]
        limits = lengths[site].values()
        field = facts.fields[op.site.index] if op.site.role is Role.FIELD else None
        bounds = inputs.get(position, op.inputs)
        hint = None
        if plan.encoding:
            if field is None or plan.shapes[item].unsigned is None:
                continue
            owner = facts.measured_by.get(site)
            if owner is not None:
                hint = Expr(ExprOp.INPUT_HINT, (owner, plan.fields[owner].name))
        else:
            count = field.count if field is not None else None
            bounds, check = _counts(width, limits, bounds, count)
            if check is not None:
                guards[position] = check
            if any(a is not b for a, b in zip(bounds, op.inputs, strict=True)):
                inputs[position] = bounds
            if op.inputs[1] is None and bounds[1] is not None:
                heads.add(plan.blocks[position[0]].edges[0].target)
        suffix = _suffix(
            width, limits, bounds, facts.domains,
            inferred=field, hint=hint, encoding=plan.encoding,
        )
        if suffix is not None:
            guards[index.leaves[item]] = suffix


def optimize(plan: Graph) -> Graph:
    """Rewrite a copy using the shared declaration facts."""
    index = Index(plan)
    facts = analyze(plan)
    known = facts.constants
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

    if not plan.encoding and facts.feasible:
        for site, field in zip(plan.fields, facts.fields, strict=True):
            if field.value is None or Ref(site.index, Attr.VALUE) in known:
                continue
            original = plan.shapes[site.id].unsigned
            ref = Expr(ExprOp.FIELD, (site.index, site.name))
            test = None
            if field.value.lo > original.lo:
                test = ref >= field.value.lo
            if field.value.hi < original.hi:
                test = conjunction(test, ref <= field.value.hi)
            if test is not None:
                guards[index.leaves[site.id]] = test

    if facts.feasible:
        _repetitions(index, facts, inputs, guards, heads)
    if inputs or guards:
        plan = _apply(plan, inputs, guards, heads)
    return plan


def optimize_plans(plans):
    return {cls: optimize(plan) for cls, plan in plans.items()}
