"""Interpret the search IR with one checkpoint stack for the whole invocation."""

from collections.abc import Iterable, Mapping
from copy import deepcopy
from dataclasses import dataclass

from ..errors import DecodeError, EncodeError
from ..expr import MISSING, Expr, ExprOp, evaluate, rewrite
from ..ir import DefaultType, OpType, Role, WireType
from ..lower import bind_graph
from .bits import little_wire, read, unpack, write


@dataclass(slots=True)
class _Cell:
    start: int
    source: object
    parent: object = None
    value: object = 0
    lower: int = 0
    upper: int | None = None
    floor: int = 0
    records: list | None = None
    generated: dict | None = None
    branch: int = 0
    width: int | None = None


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

    def field_size(self, index, following, *, bits):
        records = self.base.records
        end = self.at if following is None else records[following].start
        width = end - records[index].start
        if bits:
            return width
        size, tail = divmod(width, 8)
        if tail:
            raise _RejectCandidate
        return size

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


class _RejectCandidate(Exception):
    pass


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
            elif not isinstance(base.source, dict):
                return False
        base.records = [None] * len(plan.graph.fields)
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
                    try:
                        cell = self.execute(op, cell, base, plan)
                    except _RejectCandidate:
                        cell = None
                    except Exception as exc:
                        if op.origin:
                            exc.add_note(op.origin)
                        raise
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
                try:
                    if edge.guard is not None and not self.eval(edge.guard, cell, base):
                        continue
                except _RejectCandidate:
                    break
                except Exception as exc:
                    if edge.origin:
                        exc.add_note(edge.origin)
                    raise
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
                if source is MISSING:
                    source = self.default(site, base, plan)
            if site.role is Role.FIELD:
                # The owning Struct is already the active base. Avoid a parent cycle.
                record = _Cell(self.at, source)
                base.records[site.index] = record
                return record
            return _Cell(self.at, source, cell)

        if kind is OpType.LEAVE:
            parent = cell.parent
            if site.role is Role.FIELD:
                name = site.name
                if name is not None:
                    self.store(vars(base.value), name, cell.value)
                return base
            if site.role is Role.BRANCH:
                parent.branch = site.index
                parent.value = cell.value
            else:
                if self.stack:
                    self.undo.append((parent.value, -1))
                parent.value.append(cell.value)
            return parent

        if kind is OpType.SET:
            self.assign(op, cell, base, plan)
        elif kind is OpType.ADVANCE:
            width = cell.width
            if width is None:
                width = self.bit_width(op.wire.width(op.inputs), cell, base)
                if width < 0:
                    raise _RejectCandidate
                self.ensure(self.at + width)
            self.advance(width)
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

    @staticmethod
    def default(site, base, plan):
        if site.default_type is DefaultType.NONE:
            return MISSING
        fallback = plan.defaults[site.id]
        if site.default_type is DefaultType.VALUE:
            return fallback
        if base.generated is None:
            base.generated = {}
        if site.id not in base.generated:
            base.generated[site.id] = fallback()
        return base.generated[site.id]

    def prepare(self, expr, base, plan):
        def snapshot(term):
            if term._op not in (ExprOp.INPUT_SIZE, ExprOp.INPUT_COUNT):
                return None
            index, name = term._args
            site = plan.graph.fields[index]
            source = base.source.get(name, MISSING)
            if source is MISSING:
                source = self.default(site, base, plan)
            if term._op == ExprOp.INPUT_SIZE:
                if not isinstance(source, bytes):
                    raise _RejectCandidate
                return len(source)
            if not isinstance(source, Iterable) or isinstance(source, (str, Mapping)):
                raise _RejectCandidate
            return len(self.sequence(source))

        return rewrite(expr, snapshot)

    def eval(self, expr, cell, base):
        return evaluate(expr, _Context(base, cell, self.at, len(self.stack)))

    def size(self, expr, cell, base):
        result = self.eval(expr, cell, base)
        if type(result) is not int:
            raise TypeError(f'{expr!r} must yield an integer')
        return result

    def bit_width(self, width, cell, base):
        if isinstance(width, Expr) and width._op == ExprOp.BYTE_BITS:
            return self.size(width._args[0], cell, base) * 8
        if isinstance(width, Expr) and width._op == ExprOp.ALIGN_BITS:
            unit = self.size(width._args[0], cell, base)
            if unit <= 0:
                raise _RejectCandidate
            return (base.start - self.at) % (unit * 8)
        return self.size(width, cell, base)

    def ensure(self, end):
        if end > len(self.data) * 8:
            if not self.encoding:
                raise _RejectCandidate
            self.data.extend(bytes((end + 7) // 8 - len(self.data)))

    def advance(self, width):
        self.at += width
        self.furthest = max(self.furthest, self.at)

    def span(self, expr, cell, base):
        offset, length = expr._args
        start = self.at if offset._op == ExprOp.POS else base.start + self.size(offset, cell, base)
        width = self.bit_width(length, cell, base)
        if start < base.start or width < 0:
            raise _RejectCandidate
        if offset._op == ExprOp.POS:
            cell.width = width
        elif start + width > self.at:
            raise _RejectCandidate
        return start, start + width

    def assign(self, op, cell, base, plan):
        site, wire = op.site, op.wire
        dest, source = op.inputs
        target = base.records[site.index] if site.role is Role.FIELD else cell
        if dest._op == ExprOp.BUFFER:
            start, end = self.span(dest, cell, base)
            data = target.value if source._op == ExprOp.VALUE else self.eval(source, cell, base)
            self.store_buffer(wire, start, end, data)
            return
        if source._op == ExprOp.BUFFER:
            start, end = self.span(source, cell, base)
            self.ensure(end)
            result = self.load_buffer(wire, start, end)
        elif source._op == ExprOp.INPUT:
            result = target.source
            if wire.type is WireType.EMPTY:
                if result is not MISSING and result is not None:
                    raise _RejectCandidate
                result = None
            elif wire.type is WireType.BYTES and not isinstance(result, bytes):
                raise _RejectCandidate
            elif wire.type in (WireType.PADDING, WireType.ALIGN) and result is MISSING:
                result = 0
        elif source._op == ExprOp.ASSIGNED:
            result = self.eval(self.prepare(source._args[0], base, plan), cell, base)
            supplied = target.source
            if supplied is not MISSING and (not isinstance(supplied, int) or supplied != result):
                raise _RejectCandidate
        else:
            result = self.eval(source, cell, base)
        target.value = result
        if target is not cell:
            # LEAVE has already published the earlier field.
            vars(base.value)[site.name] = result

    def load_buffer(self, wire, start, end):
        if wire.type is WireType.BYTES:
            chunk = read(self.data, start, end)
            return chunk if isinstance(chunk, bytes) else chunk.to_bytes((end - start) // 8)
        number = unpack(self.data, start, end, wire.endian)
        if wire.signed and number >= 1 << (wire.bits - 1):
            number -= 1 << wire.bits
        return number

    def store_buffer(self, wire, start, end, data):
        width = end - start
        if wire.type is WireType.BYTES:
            if len(data) * 8 != width:
                raise _RejectCandidate
            self.ensure(end)
            if start % 8 == 0:
                self.data[start // 8:end // 8] = data
                return
            data = int.from_bytes(data)
        else:
            if not isinstance(data, int):
                raise _RejectCandidate
            if wire.signed:
                limit = 1 << (width - 1)
                if not -limit <= data < limit:
                    raise _RejectCandidate
                data %= 1 << width
            elif data < 0 or data.bit_length() > width:
                raise _RejectCandidate
            if wire.endian == 'little':
                data = little_wire(data, width)
            self.ensure(end)
        write(self.data, start, end, data)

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
