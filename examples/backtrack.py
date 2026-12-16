"""Trace the Python reference engine. Run with uv run python examples/backtrack.py."""

from structjit import Struct, UInt8, UInt16
from structjit.python import Search


class Child(Struct):
    fields = ['number' / UInt8 | UInt16]


class Pair(Struct):
    fields = ['items' / Child * 2, 'end' / UInt8 << 255]


class Trace(Search):
    def advance(self, width):
        at = self.at
        ok = super().advance(width)
        result = int.from_bytes(self.data[at // 8:self.at // 8]) if ok else 'truncated'
        print(f'  read UInt{width} at bit {at} -> {result}')
        return ok

    def backtrack(self):
        resume = super().backtrack()
        if resume is not None:
            print(f'  resume at bit {self.at}')
        return resume


if __name__ == '__main__':
    print(Pair.tree())
    raw = bytes.fromhex('01 02 03 ff')
    print('input', raw.hex(' '))
    results = []
    for obj, end in Trace(raw).struct(Pair, 0):
        numbers = [child.number for child in obj.items]
        print(f'  found {numbers} ending at bit {end}')
        results.append(numbers)
    assert results == [[1, 515], [258, 3]]
    assert [child.number for child in Pair.decode(raw).items] == results[0]
