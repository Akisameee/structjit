"""Emit integer and padding transfers within an already checked bit span."""

import sys

from llvmlite import ir

from ..ir import Wire
from .emitter import I8, I64


def _swap(b: ir.IRBuilder, value: ir.Value, width: int) -> ir.Value:
    # Swapping the full register also works for odd byte counts such as UInt24.
    return b.lshr(b.bswap(value), I64(64 - width))


def transfer(
    b: ir.IRBuilder,
    data: ir.Value,
    start: ir.Value,
    end: ir.Value,
    wire: Wire,
    number: ir.Value | None = None,
) -> ir.Value | None:
    """Emit a load when number is None, otherwise a store. Never advance POS."""
    width = wire.bits  # Zero for Padding and Align, whose size comes from the span.
    if not width or width % 8:
        if width > 8 and wire.endian == 'little':
            raise NotImplementedError('LLVM little-endian width must use whole bytes')
        return _chunks(b, data, start, end, number)

    aligned = b.icmp_unsigned('==', b.and_(start, I64(7)), I64(0))
    with b.if_else(aligned) as (direct, partial):
        with direct:
            word = ir.IntType(width)
            address = b.gep(data, [b.lshr(start, I64(3))])
            ptr = b.bitcast(address, word.as_pointer())
            value = b.zext(b.load(ptr, align=1), I64) if number is None else number
            if width > 8 and wire.endian != sys.byteorder:
                value = _swap(b, value, width)
            if number is not None:
                b.store(b.trunc(value, word), ptr, align=1)
            direct_end = b.block
        with partial:
            # The byte loop consumes bits MSB first regardless of host byte order.
            little = width > 8 and wire.endian == 'little'
            source = _swap(b, number, width) if little and number is not None else number
            chunked = _chunks(b, data, start, end, source)
            if little and number is None:
                chunked = _swap(b, chunked, width)
            partial_end = b.block
    if number is None:
        result = b.phi(I64)
        result.add_incoming(value, direct_end)
        result.add_incoming(chunked, partial_end)
        return result
    return None


def _chunks(
    b: ir.IRBuilder,
    data: ir.Value,
    start: ir.Value,
    end: ir.Value,
    number: ir.Value | None,
) -> ir.Value | None:
    """Process the intersection of [start, end) with one byte per iteration."""
    before = b.block
    test, step, done = (b.append_basic_block(name) for name in ('bytes', 'chunk', 'done'))
    b.branch(test)
    b.position_at_end(test)
    at = b.phi(I64)
    at.add_incoming(start, before)
    if number is None:
        acc = b.phi(I64)
        acc.add_incoming(I64(0), before)
    b.cbranch(b.icmp_unsigned('<', at, end), step, done)

    b.position_at_end(step)
    ptr = b.gep(data, [b.lshr(at, I64(3))])
    left = b.sub(end, at)
    room = b.sub(I64(8), b.and_(at, I64(7)))
    take = b.select(b.icmp_unsigned('<', left, room), left, room)
    shift = b.trunc(b.sub(room, take), I8)
    mask = b.trunc(b.sub(b.shl(I64(1), take), I64(1)), I8)
    old = b.load(ptr)
    if number is None:
        part = b.zext(b.and_(b.lshr(old, shift), mask), I64)
        acc.add_incoming(b.or_(b.shl(acc, take), part), step)
    else:
        # Padding can exceed 64 bits. Zero-extend it without an oversized shift.
        index = b.sub(left, take)
        bits = b.trunc(b.lshr(number, b.and_(index, I64(63))), I8)
        part = b.select(b.icmp_unsigned('<', index, I64(64)), b.and_(bits, mask), I8(0))
        keep = b.and_(old, b.not_(b.shl(mask, shift)))
        b.store(b.or_(keep, b.shl(part, shift)), ptr)
    at.add_incoming(b.add(at, take), step)
    b.branch(test)
    b.position_at_end(done)
    if number is None:
        return acc
    return None
