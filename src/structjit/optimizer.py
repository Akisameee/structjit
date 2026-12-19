"""Rewrite existing search instructions without changing ordered dispatch or commit."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Collection, Iterator, Mapping
from dataclasses import replace
from math import gcd

from .analysis.constraints import Facts, FieldFacts, RepeatBounds
from .analysis.domain import LIMIT, Interval, Measurements, measure
from .expr import Attr, Expr, ExprOp, conjunction, is_var, rewrite, structural_key
from .ir import (
    AdvanceOp, InitOp, Op, SetOp,
    Block, Edge, Graph, ResultType, Role, Site, WireType,
)
from .nodes import StructNode

__all__ = ['Facts', 'FieldFacts', 'Interval', 'analyze', 'optimize', 'optimize_plans']

type Length = tuple[str, int | Expr]


def _fold(op: Op, known: Measurements) -> Op:
    """The solver's future constraints must never become replacement values."""
    if isinstance(op, (SetOp, AdvanceOp)):
        if op.wire is None or op.wire.type is not WireType.BYTES:
            return op
    elif not isinstance(op, InitOp):
        return op

    def fold(term: Expr) -> int | Expr | None:
        if term._op in (ExprOp.BUFFER, ExprOp.BYTE_BITS):
            return None
        exact = measure(term, known).literal
        return exact if exact is not None and exact < LIMIT else term

    inputs = tuple(rewrite(arg, fold) for arg in op.inputs)
    if all(a is b for a, b in zip(inputs, op.inputs, strict=True)):
        return op
    if isinstance(op, InitOp):
        return replace(op, inputs=inputs)
    assert op.wire is not None
    return type(op)(op.site, op.wire, inputs, op.origin)


def _bound(expr: int | Expr | None, domains: Measurements) -> int | None:
    upper = measure(expr, domains).bounds.hi
    return upper if isinstance(upper, int) and upper < LIMIT else None


def _apply(
    plan: Graph,
    replacements: dict[tuple[int, int], Op],
    guards: dict[tuple[int, int], Expr],
    heads: dict[int, Site],
) -> Graph:
    # A guard inside an existing straight-line block requires a new continuation.
    # Keep original block numbers stable, including CALL and RESUME destinations.
    blocks = list(plan.blocks)
    boundaries = {end: end for end in plan.ends}
    for number, block in enumerate(plan.blocks):
        dest = number
        ops: list[Op] = []
        for offset in range(len(block.ops) + 1):
            if dest != number and (number, offset) in boundaries:
                boundaries[number, offset] = dest, len(ops)
            guard = guards.get((number, offset))
            if guard is not None:
                if offset == len(block.ops) and len(block.edges) == 1:
                    edge, = block.edges
                    test = guard if edge.guard is None else conjunction(guard, edge.guard)
                    block = replace(block, edges=(replace(edge, guard=test),))
                else:
                    after = len(blocks)
                    blocks[dest] = Block(tuple(ops), (Edge(after, guard),))
                    blocks.append(block)
                    dest = after
                    ops = []
            if offset < len(block.ops):
                ops.append(replacements.get((number, offset), block.ops[offset]))
        edges = block.edges
        if number in heads:
            required, more, stop = edges
            loop = heads[number]
            test = loop.i < loop.var(Attr.HIGH)
            edges = (required, replace(more, guard=test), stop)
        blocks[dest] = Block(tuple(ops), edges)
    return replace(plan, blocks=tuple(blocks), ends=tuple(map(boundaries.__getitem__, plan.ends)))


def _counts(
    width: Interval,
    limits: Collection[Length],
    bounds: RepeatBounds,
    inferred: Interval | None,
) -> tuple[RepeatBounds, Expr | None]:
    """Invert lower/upper length bounds with ceil/floor integer division."""
    low, high = bounds
    check = None
    maxima = {structural_key(length) for kind, length in limits if kind == 'max_len'}
    for kind, length in limits:
        minimum = kind == 'min_len'
        bits = width.hi if minimum else width.lo
        if not isinstance(bits, int) or not 0 < bits < LIMIT // 16:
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
        if (
            (high is None or type(high) is int)
            and isinstance(inferred.hi, int)
            and inferred.hi < LIMIT
        ):
            high = inferred.hi if high is None else min(high, inferred.hi)
    return (low, high), check


def _suffix(
    loop: Site,
    width: Interval,
    limits: Collection[Length],
    bounds: RepeatBounds,
    domains: Measurements,
    *,
    inferred: FieldFacts | None = None,
    hint: Expr | None = None,
    encoding: bool = False,
) -> Expr | None:
    """After i items, can any remaining suffix still meet the length bounds?"""
    if width.exact is not None or not 0 < width.hi < LIMIT // 16:
        return None
    hi = loop.var(Attr.HIGH)
    low, high = bounds
    if encoding:
        # INIT has already materialized and validated the actual input count.
        low = high = hi
    else:
        lower, upper = (_bound(count, domains) for count in bounds)
        if lower is None or upper is None or max(lower, upper) * width.hi >= LIMIT // 4:
            return None

    def possible(minimum: bool, target_bits: int | Expr) -> Expr:
        # size + (count - i) * bits vs target_bits, without unsigned subtraction.
        count, bits = (high, width.hi) if minimum else (low, width.lo)
        assert count is not None
        actual = loop.bits + count * bits
        target = target_bits + loop.i * bits
        return actual >= target if minimum else actual <= target

    check = None
    for kind, length in limits:
        check = conjunction(check, possible(kind == 'min_len', length * 8))
    if inferred is not None:
        # These bounds include enclosing constraints and remain valid when
        # an optional header was omitted or cannot safely serve as a hint.
        size, count = inferred.size, inferred.count
        assert count is not None
        if count.lo * width.lo < size.lo < LIMIT // 4:
            check = conjunction(check, possible(True, size.lo))
        if isinstance(size.hi, int) and size.hi < min(count.hi * width.hi, LIMIT // 4):
            check = conjunction(check, possible(False, size.hi))
    if hint is not None:
        fits = conjunction(possible(True, hint * 8), possible(False, hint * 8))
        check = conjunction(check, Expr(ExprOp.OR, (hint >= LIMIT // 16, fits)))
    if encoding and check is not None:
        large = hi > (LIMIT // 4 - 1) // width.hi
        check = Expr(ExprOp.OR, (large, check))
    return check


def _lengths(plan: Graph, facts: Facts):
    """Only move lengths whose operands are stable at this loop's entry."""
    lengths: defaultdict[int, dict[tuple, Length]] = defaultdict(dict)
    for site, kind, length in plan.loop_limits:
        if plan.encoding and isinstance(length, Expr) and not is_var(length, Attr.VALUE):
            continue
        maximum = _bound(length, facts.domains)
        if maximum is not None and maximum < LIMIT // 16:
            lengths[site][kind, structural_key(length)] = (kind, length)
    if not plan.encoding:
        for site, index in facts.measured_by.items():
            if plan.results[site].type is not ResultType.LIST:
                continue
            length = plan.fields[index].value
            if facts.domains[length._args].bounds.hi < LIMIT // 16:
                for kind in ('min_len', 'max_len'):
                    lengths[site][kind, structural_key(length)] = (kind, length)
    return lengths


def _repeat(
    plan: Graph,
    facts: Facts,
    site: Site,
    bounds: RepeatBounds,
    limits: Collection[Length],
) -> tuple[RepeatBounds, Expr | None, Expr | None]:
    """Return item bounds, the entry check and the check after each item."""
    item, = plan.results[site.id].parts
    width = facts.widths[item]
    field = facts.fields[site.index] if site.role is Role.FIELD else None
    hint = check = None
    if plan.encoding:
        if field is None or plan.shapes[item].unsigned is None:
            return bounds, None, None
        owner = facts.measured_by.get(site.id)
        if owner is not None:
            hint = Expr(ExprOp.INPUT_HINT, (plan.fields[owner].input,))
    else:
        count = field.count if field is not None else None
        bounds, check = _counts(width, limits, bounds, count)
    suffix = _suffix(
        site, width, limits, bounds, facts.domains,
        inferred=field, hint=hint, encoding=plan.encoding,
    )
    return bounds, check, suffix


def _field_guards(plan: Graph, facts: Facts) -> Iterator[tuple[tuple[int, int], Expr]]:
    for site, field in zip(plan.fields, facts.fields, strict=True):
        if field.value is None or (site.id, Attr.VALUE) in facts.constants:
            continue
        original = plan.shapes[site.id].unsigned
        test = None
        assert original is not None
        if field.value.lo > original.lo:
            test = site.value >= field.value.lo
        if field.value.hi < original.hi:
            test = conjunction(test, site.value <= field.value.hi)
        if test is not None:
            yield plan.ends[site.id], test


def analyze(plan: Graph, *, children: Mapping[int, Interval] | None = None) -> Facts:
    return plan.constraints.solve(children)


def optimize(plan: Graph) -> Graph:
    """Rewrite a copy using the shared declaration facts."""
    facts = analyze(plan)
    guards = dict(_field_guards(plan, facts)) if facts.feasible and not plan.encoding else {}
    lengths = _lengths(plan, facts) if facts.feasible else {}
    replacements: dict[tuple[int, int], Op] = {}
    heads = {}
    for number, block in enumerate(plan.blocks):
        for offset, original in enumerate(block.ops):
            op = _fold(original, facts.constants) if facts.constants else original
            if isinstance(op, InitOp) and facts.feasible:
                site = op.site
                bounds, entry, suffix = _repeat(plan, facts, site, op.inputs, lengths[site.id].values())
                if entry is not None:
                    guards[number, offset + 1] = entry
                if suffix is not None:
                    item, = plan.results[site.id].parts
                    guards[plan.ends[item]] = suffix
                if op.inputs[1] is None and bounds[1] is not None:
                    heads[block.edges[0].target] = site
                if bounds[0] is not op.inputs[0] or bounds[1] is not op.inputs[1]:
                    op = replace(op, inputs=bounds)
            if op is not original:
                replacements[number, offset] = op
    return _apply(plan, replacements, guards, heads) if replacements or guards else plan


def optimize_plans(plans: Mapping[StructNode, Graph]) -> dict[StructNode, Graph]:
    return {cls: optimize(plan) for cls, plan in plans.items()}
