"""Run with uv run python examples/search.py. The hex vectors are independent of the encoder."""

from collections.abc import Iterable

from structjit import (
    MANY,
    Align,
    Assert,
    Bytes,
    DecodeError,
    Padding,
    Struct,
    UInt,
    UInt8,
    UInt16,
    pos,
    this,
    value,
)


class Samples(Struct):
    fields = [
        'values' / (UInt8 > 10) * MANY,
        'end' / UInt8 << 0,
    ]


class Filtered(Struct):
    fields = [
        'minimum' / UInt8,
        'values' / (UInt8(match=value > this.minimum) * MANY) & (value != []),
        'end' / UInt8 << 0,
    ]


class Child(Struct):
    number: int
    fields = ['number' / UInt8 | UInt16]


class Parent(Struct):
    child: Child
    fields = ['child' / Child, 'end' / UInt8 << 255]


class Pair(Struct):
    fields = ['a' / UInt8 | UInt16, 'b' / UInt8 | UInt16]


class Address(Struct):
    fields = [
        'version' / UInt(4, default=1),
        'flags' / UInt(4),
        'origin' / (
            'length' / UInt8
            + 'address' / Bytes(this.length + 1)
        ) @ (this.flags & 8),
    ]


class TLV(Struct):
    fields = [
        'kind' / UInt8,
        'flags' / UInt8,
        ('length' / UInt16 @ (this.flags & 8) | UInt8) @ (this.flags & 16),
        'data' / Bytes(this.length) @ (this.flags & 16),
    ]


class Block(Struct):
    fields = [
        'length' / UInt16,
        'items' / (TLV * MANY)[this.length],
    ]


class Message(Struct):
    """Illustrative framing, only a subset of the fields of a MANET message."""

    min_len = max_len = this.size
    fields = [
        'kind' / UInt8,
        'flags' / UInt(4),
        'address_length' / UInt(4),
        'size' / UInt16,
        'originator' / Bytes(this.address_length + 1) @ (this.flags & 8),
        'block' / Block,
        'end' / UInt8 << 255,
    ]


class Row(Struct):
    fields = [
        'wide' / UInt(1),
        'count' / UInt(7) > 0,
        'values' / (UInt16 @ this.wide | UInt8) * this.count & (value[0] > 0),
        Align(4) == 0,
        Assert(pos.bits % 32 == 0),
    ]


class Matrix(Struct):
    fields = [
        Padding(4) == 0,
        'count' / UInt(4),
        'length' / UInt8,
        'rows' / (Row * this.count)[this.length],
        'end' / UInt8 << 255,
    ]


def show(cls: type[Struct], *vectors: str, invalid: Iterable[str] = ()) -> None:
    print(f'\n{cls.tree()}')
    for wire in vectors:
        raw = bytes.fromhex(wire)
        obj = cls.decode(raw)
        encoded = bytes(obj)
        print(f'  {raw.hex(" ")}  ->  {obj!r}\n  encoded  {encoded.hex(" ")}')
        assert encoded == raw
    for wire in invalid:
        try:
            cls.decode(bytes.fromhex(wire))
        except DecodeError as exc:
            print(f'  {wire}  ->  {exc}')
        else:
            raise AssertionError(f'unexpected match: {wire}')


def main():
    show(Samples, '0b 0c 00', '00', invalid=['0a 00'])
    show(Filtered, '0a 0b 0c 00', invalid=['0a 00'])
    show(Parent, '01 ff', '01 02 ff', invalid=['01 02 03'])
    assert Parent.decode(bytes.fromhex('01 02 ff')).child.number == 258
    show(Pair, '01 02 03')
    for pair in (Pair(a=1, b=515), Pair(a=258, b=3)):
        print(f'  {pair!r}  ->  {bytes(pair).hex(" ")}  ->  {Pair.decode(bytes(pair))!r}')

    show(Address, '18 03 c0 00 02 01', '10')
    show(TLV, '01 00', '02 10 00', '03 18 00 01 ff', invalid=['03 18 00'])
    show(
        Message,
        '01 93 0016 c0000201 000b 01 10 02 6162 02 18 0002 7879 ff',
        '00 03 0007 0000 ff',
        invalid=['00 03 0008 0000 ff', '00 03 0007 0001 ff'],
    )
    show(
        Matrix,
        '02 0c 02 0b0c 00 82 0102 0304 000000 ff',
        invalid=['01 04 02 0b0c 01 ff', '01 04 02 000c 00 ff'],
    )
    matrix = Matrix(
        count=2, length=12,
        rows=[Row(wide=0, count=2, values=[11, 12]), Row(wide=1, count=2, values=[258, 772])],
    )
    assert bytes(matrix) == bytes.fromhex('02 0c 02 0b0c 00 82 0102 0304 000000 ff')


if __name__ == '__main__':
    main()
