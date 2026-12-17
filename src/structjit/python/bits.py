"""Bit positions are absolute and MSB-first, including across byte boundaries."""

from ..nodes import Endian


def read(data: bytes, start: int, end: int) -> int | bytes:
    if start % 8 == end % 8 == 0:
        return data[start // 8:end // 8]
    chunk = int.from_bytes(data[start // 8:(end + 7) // 8])
    return (chunk >> (-end % 8)) & ((1 << (end - start)) - 1)


def write(data: bytearray, start: int, end: int, number: int) -> None:
    """Replace just this span, including on a retry or a deferred write."""
    if start % 8 == end % 8 == 0:
        data[start // 8:end // 8] = number.to_bytes((end - start) // 8)
        return
    first, stop = start // 8, (end + 7) // 8
    shift = -end % 8
    mask = ((1 << (end - start)) - 1) << shift
    old = int.from_bytes(data[first:stop])
    data[first:stop] = ((old & ~mask) | (number << shift)).to_bytes(stop - first)


def little_wire(number: int, width: int) -> int:
    # Whole low-order octets first, followed by any remaining high bits.
    size, tail = divmod(width, 8)
    high, low = divmod(number, 1 << (size * 8))
    return (int.from_bytes(low.to_bytes(size, 'little')) << tail) | high


def unpack(data: bytes, start: int, end: int, endian: Endian = 'big') -> int:
    chunk = read(data, start, end)
    if isinstance(chunk, bytes):
        return int.from_bytes(chunk, endian)
    if endian == 'big':
        return chunk
    size, tail = divmod(end - start, 8)
    low, high = divmod(chunk, 1 << tail)
    return high << (size * 8) | int.from_bytes(low.to_bytes(size), 'little')
