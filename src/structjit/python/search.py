"""Interpret the search IR with one checkpoint stack for the whole invocation."""

from collections.abc import Iterable, Mapping
from copy import deepcopy
from dataclasses import dataclass

from ..errors import DecodeError, EncodeError
from ..expr import MISSING, evaluate
from ..ir import OpType, Role, WireType
from ..lower import bind_graph
from .bits import little_wire, read, unpack, write


@dataclass(slots=True)
class _Cell:
    start: int
    source: object
    parent: object = None
    value: object = MISSING
    lower: int = 0
    upper: int | None = None
    floor: int = 0


@dataclass(slots=True)
class _Context:
    """A view of the active path. No field values or iterator state are copied."""

    base: _Cell
    cell: _Cell
    at: int
    stack_size: int

    @property
    def fields(self):
        return vars(self.base.value)

    @property
    def value(self):
        return self.cell.value

    @property
    def bits(self):
        return self.at - self.base.start

    @property
    def size_bits(self):
        return self.at - self.cell.start

    @property
    def i(self):
        return len(self.cell.value)

    @property
    def lo(self):
        return self.cell.lower

    @property
    def hi(self):
        return self.cell.upper

    @property
    def input_absent(self):
        return self.cell.source is MISSING or self.cell.source is None

    @property
    def absent(self):
        return self.cell.value is None

    @property
    def pending(self):
        return self.stack_size > self.cell.floor

    def index(self, depth):
        item = self.cell
        for _ in range(depth):
            item = item.parent
        return len(item.parent.value)


@dataclass(slots=True)
class _Checkpoint:
    at: int
    cell: _Cell
    block: int
    edge: int
    undo: int


class Search:
    def __init__(self, data=None):
        self.encoding = data is None
        self.data = bytearray() if self.encoding else data
        self.furthest = 0
        self.iterators = {}
        self.stack = []
        self.undo = []
        self.at = 0

    def backtrack(self):
        saved = self.stack.pop()
        while len(self.undo) > saved.undo:
            target, key = self.undo.pop()
            del target[key]
        self.at = saved.at
        return saved

    def struct(self, cls, start, source=MISSING, *, complete=False):
        """Enumerate independent snapshots, or deliver the first complete match."""
        self.at = start
        base = _Cell(start, source)
        plan = bind_graph(cls, encoding=self.encoding)
        resume = False
        try:
            while self.run(plan, base, resume):
                if not complete:
                    yield deepcopy(base.value), self.at
                elif self.complete():
                    yield base.value, self.at
                    return
                resume = True
        finally:
            self.stack.clear()
            self.undo.clear()

    def complete(self):
        if self.encoding:
            return self.at % 8 == 0
        return self.at == len(self.data) * 8

    def open_struct(self, plan, base):
        if self.encoding:
            if isinstance(base.source, plan.root):
                base.source = vars(base.source)
            elif not isinstance(base.source, Mapping):
                return False
        base.floor = len(self.stack)
        base.value = plan.root.__new__(plan.root)
        return True

    def run(self, plan, base, resume):
        """Run nested graphs without using Python recursion for calls or retries."""
        callers = []
        if not resume and not self.open_struct(plan, base):
            return False
        cell = base
        pc = plan.graph.entry
        while True:
            if resume:
                if len(self.stack) == base.floor:
                    if not callers:
                        return False
                    plan, base, pc = callers.pop()
                    continue
                saved = self.backtrack()
                cell, pc = saved.cell, saved.block
                first = saved.edge
            else:
                first = 0
                call = None
                for op in plan.graph.blocks[pc].ops:
                    # Calls and returns always terminate the operation list.
                    if op.type is OpType.RETURN:
                        if not callers:
                            return True
                        plan, base, pc = callers.pop()
                        break
                    if op.type in (OpType.CALL, OpType.RESUME):
                        call = op
                        break
                    cell = self.execute(op, cell, base, plan)
                    if cell is None:
                        break
                if cell is None:
                    resume = True
                    continue
                if call is not None:
                    target = plan.graph.results[call.site.id].target
                    child = bind_graph(plan.children[target], encoding=self.encoding)
                    resume = call.type is OpType.RESUME
                    if not resume and not self.open_struct(child, cell):
                        resume = True
                        continue
                    callers.append((plan, base, pc))
                    plan, base, pc = child, cell, child.graph.entry
                    continue

            edges = plan.graph.blocks[pc].edges
            resume = True
            for i in range(first, len(edges)):
                edge = edges[i]
                if edge.guard is not None and not self.eval(edge.guard, cell, base):
                    continue
                if not edge.commit and i + 1 < len(edges):
                    self.stack.append(_Checkpoint(self.at, cell, pc, i + 1, len(self.undo)))
                pc = edge.target
                resume = False
                break

    def execute(self, op, cell, base, plan):
        site = op.site
        kind = op.type
        if kind is OpType.ENTER:
            source = MISSING
            if self.encoding:
                if site.role is Role.FIELD:
                    name = site.name
                    if name is not None:
                        source = base.source.get(name, MISSING)
                elif site.role is Role.ITEM:
                    source = cell.source[len(cell.value)]
                else:
                    source = cell.source
                if source is MISSING and site.has_default:
                    source = plan.defaults[site.id]
            return _Cell(self.at, source, cell)

        if kind is OpType.LEAVE:
            parent = cell.parent
            if site.role is Role.FIELD:
                name = site.name
                if name is not None:
                    self.store(vars(base.value), name, cell.value)
            elif site.role is Role.BRANCH:
                parent.value = cell.value
            else:
                if self.stack:
                    self.undo.append((parent.value, -1))
                parent.value.append(cell.value)
            return parent

        if kind in (OpType.READ, OpType.WRITE):
            if not self.primitive(op.wire, op.inputs, cell, base):
                return None
        elif kind is OpType.INIT:
            low, high = op.inputs
            cell.lower = self.size(low, cell, base)
            cell.upper = self.size(high, cell, base) if high is not None else None
            if cell.lower < 0 or (cell.upper is not None and cell.lower > cell.upper):
                return None
            if self.encoding:
                items = cell.source
                if not isinstance(items, Iterable) or isinstance(items, (Mapping, str)):
                    return None
                cell.source = self.sequence(items)
                n = len(cell.source)
                if n < cell.lower or (cell.upper is not None and n > cell.upper):
                    return None
                cell.lower = cell.upper = n
            cell.value = []
        elif kind is not OpType.FINISH:
            raise NotImplementedError(kind)
        return cell

    def eval(self, expr, cell, base):
        return evaluate(expr, _Context(base, cell, self.at, len(self.stack)))

    def size(self, expr, cell, base):
        result = self.eval(expr, cell, base)
        if type(result) is not int:
            raise TypeError(f'{expr!r} must yield an integer')
        return result

    def advance(self, width):
        end = self.at + width
        if width < 0 or (not self.encoding and end > len(self.data) * 8):
            return False
        self.at = end
        self.furthest = max(self.furthest, end)
        return True

    def primitive(self, wire, inputs, cell, base):
        start, source = cell.start, cell.source
        if wire.type is WireType.EMPTY:
            cell.value = None
            return not self.encoding or source is MISSING or source is None
        if wire.type is WireType.INTEGER:
            if not self.advance(wire.bits):
                return False
            if not self.encoding:
                cell.value = unpack(self.data, start, self.at, wire.endian)
                if wire.signed and cell.value >= 1 << (wire.bits - 1):
                    cell.value -= 1 << wire.bits
                return True
            bound = 1 << (wire.bits - wire.signed)
            low = -bound if wire.signed else 0
            if not isinstance(source, int) or not low <= source < bound:
                return False
            cell.value = source
            number = source % (1 << wire.bits)
            if wire.endian == 'little':
                number = little_wire(number, wire.bits)
        elif wire.type is WireType.BYTES:
            length = self.size(inputs[0], cell, base)
            if not self.advance(8 * length):
                return False
            if not self.encoding:
                chunk = read(self.data, start, self.at)
                cell.value = chunk if isinstance(chunk, bytes) else chunk.to_bytes(length)
                return True
            if not isinstance(source, bytes) or len(source) != length:
                return False
            cell.value = source
            number = int.from_bytes(source)
        else:
            width = self.size(inputs[0], cell, base)
            if wire.type is WireType.ALIGN:
                if width <= 0:
                    return False
                width = (base.start - start) % (width * 8)
            if not self.advance(width):
                return False
            if not self.encoding:
                cell.value = unpack(self.data, start, self.at) if wire.checked else 0
                return True
            number = 0 if source is MISSING else source
            if not isinstance(number, int) or number < 0 or number.bit_length() > width:
                return False
            cell.value = number
        write(self.data, start, self.at, number)
        return True

    def sequence(self, supplied):
        key = id(supplied)
        if key not in self.iterators:
            self.iterators[key] = supplied, tuple(supplied)
        return self.iterators[key][1]

    def store(self, fields, name, candidate):
        if self.stack:
            self.undo.append((fields, name))
        fields[name] = candidate


def decode(cls, data):
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise TypeError('expected bytes-like input')
    search = Search(bytes(data))
    for obj, _ in search.struct(cls, 0, complete=True):
        return obj
    raise DecodeError(f'{cls.__name__}: no complete match (reached bit {search.furthest})')


def encode(obj):
    search = Search()
    for _, end in search.struct(type(obj), 0, obj, complete=True):
        return bytes(search.data[:end // 8])
    raise EncodeError(f'{type(obj).__name__}: no byte-aligned encoding')
