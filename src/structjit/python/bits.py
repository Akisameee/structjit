"""Bit positions are absolute and MSB-first, including across byte boundaries."""


def read(data, start, end):
    if start % 8 == end % 8 == 0:
        return data[start // 8:end // 8]
    chunk = int.from_bytes(data[start // 8:(end + 7) // 8])
    return (chunk >> (-end % 8)) & ((1 << (end - start)) - 1)


def write(data, start, end, number):
    # Keep only the prefix before the cursor. A failed longer path may have
    # written arbitrary bits, including in the byte straddling this position.
    first, offset = divmod(start, 8)
    if offset:
        prefix = data[first] >> (8 - offset)
        number |= prefix << (end - start)
    data[first:] = (number << (-end % 8)).to_bytes((end + 7) // 8 - first)


def little_wire(number, width):
    # Whole low-order octets first, followed by any remaining high bits.
    size, tail = divmod(width, 8)
    high, low = divmod(number, 1 << (size * 8))
    return (int.from_bytes(low.to_bytes(size, 'little')) << tail) | high


def unpack(data, start, end, endian='big'):
    chunk = read(data, start, end)
    if isinstance(chunk, bytes):
        return int.from_bytes(chunk, endian)
    if endian == 'big':
        return chunk
    size, tail = divmod(end - start, 8)
    low, high = divmod(chunk, 1 << tail)
    return high << (size * 8) | int.from_bytes(low.to_bytes(size), 'little')
