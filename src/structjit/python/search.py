"""Interpret the search IR with one checkpoint stack for the whole invocation."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from copy import deepcopy
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, cast

from ..errors import DecodeError, EncodeError
from ..expr import MISSING, Attr, Expr, ExprOp, Slot, evaluate, is_var, rewrite
from ..ir import (
    AdvanceOp, InitOp, OpType, ReturnOp, SetOp, SiteOp,
    DefaultType, Role, Site, Wire, WireType, bind_graph,
)
from ..ir.lower import BoundGraph
from .bits import little_wire, read, unpack, write

if TYPE_CHECKING:
    from ..fields import Struct


type Slots = dict[Slot, Any]
_UNSET = object()  # MISSING is a legitimate input slot value.


@dataclass(slots=True)
class _Context:
    """One Struct call, with a first-write log for its current alternative."""

    plan: BoundGraph
    values: Slots
    result: Struct
    source: Any
    arguments: tuple[int | None, ...]
    start: int
    floor: int
    generated: dict[int, object] = field(default_factory=dict)
    bits: int = 0
    changes: Slots | None = None

    def get(self, site: int, attr: Attr = Attr.VALUE) -> Any:
        return self.values[site, attr]

    def put(self, site: int, value: object, attr: Attr = Attr.VALUE) -> None:
        key = site, attr
        if self.changes is not None and key not in self.changes:
            self.changes[key] = self.values.get(key, _UNSET)
        self.values[key] = value

    def result_object(self) -> Struct:
        fields = vars(self.result)
        for site in self.plan.graph.fields:
            if site.name is not None:
                fields[site.name] = self.get(site.id)
        return self.result

    @staticmethod
    def whole_bytes(width: int) -> int:
        size, tail = divmod(width, 8)
        if tail:
            raise _RejectCandidate
        return size


@dataclass(slots=True)
class _Checkpoint:
    at: int
    block: int
    edge: int
    previous: Slots | None


class _RejectCandidate(Exception):
    pass


class Search:
    def __init__(self, data: bytes | None = None) -> None:
        self.encoding = data is None
        self.data = bytearray() if data is None else data
        self.furthest = 0
        self.snapshots: dict[int, tuple[object, tuple]] = {}
        self.stack: list[_Checkpoint] = []
        self.at = 0
        self.pending_end: int | None = None

    def checkpoint(self, ctx: _Context, pc: int, edge: int) -> None:
        self.stack.append(_Checkpoint(self.at, pc, edge, ctx.changes))
        ctx.changes = {}

    def backtrack(self, ctx: _Context) -> _Checkpoint:
        point = self.stack.pop()
        changes, ctx.changes = ctx.changes, point.previous
        assert changes is not None
        for key, old in changes.items():
            if old is _UNSET:
                del ctx.values[key]
            else:
                ctx.values[key] = old
        # INIT can replace an inner list. Restore its identity before truncating.
        for (site, attr), old in changes.items():
            if attr == Attr.INDEX and old is not _UNSET:
                del ctx.get(site)[old:]
        self.at = point.at
        return point

    def struct[S: Struct](
        self,
        cls: type[S],
        start: int,
        source: object = MISSING,
        *,
        complete: bool = False,
    ) -> Iterator[tuple[S, int]]:
        """Enumerate independent snapshots, or deliver the first complete match."""
        self.at = start
        ctx = self.open_struct(bind_graph(cls, encoding=self.encoding), source)
        if ctx is None:
            return
        resume = False
        try:
            while self.run(ctx, resume):
                result = cast(S, ctx.result)
                if not complete:
                    yield deepcopy(result), self.at
                elif self.complete():
                    yield result, self.at
                    return
                resume = True
        finally:
            self.stack.clear()

    def complete(self) -> bool:
        if self.encoding:
            return self.at % 8 == 0
        return self.at == len(self.data) * 8

    def open_struct(
        self,
        plan: BoundGraph,
        source: object,
        arguments: tuple[int | None, ...] = (),
    ) -> _Context | None:
        cls = cast('type[Struct]', plan.root)
        if self.encoding:
            if isinstance(source, cls):
                source = vars(source)
            elif not isinstance(source, dict):
                return None
        return _Context(
            plan, {}, cls.__new__(cls),
            source, arguments, self.at, len(self.stack),
        )

    def child(self, ctx: _Context, site: Site) -> _Context | None:
        graph = ctx.plan.graph
        target = graph.child_index(site)
        plan = bind_graph(ctx.plan.children[target], encoding=self.encoding, nested=True)
        source = ctx.get(site.id, Attr.INPUT) if self.encoding else MISSING
        arguments = tuple(ctx.get(graph.fields[index].id) for index in graph.arguments[target])
        return self.open_struct(plan, source, arguments)

    def run(self, ctx: _Context, resume: bool) -> bool:
        """Run nested graphs without using Python recursion for calls or retries."""
        callers: list[tuple[_Context, int, int]] = []
        pc = ctx.plan.graph.entry
        while True:
            if resume:
                if len(self.stack) == ctx.floor:
                    if not callers:
                        return False
                    ctx, pc, _ = callers.pop()
                    continue
                saved = self.backtrack(ctx)
                pc, first = saved.block, saved.edge
            else:
                first = 0
                call = None
                self.pending_end = None
                for op in ctx.plan.graph.blocks[pc].ops:
                    # Calls and returns always terminate the operation list.
                    if isinstance(op, ReturnOp):
                        ctx.result_object()
                        if not callers:
                            return True
                        finished = ctx
                        ctx, pc, site_id = callers.pop()
                        ctx.put(site_id, finished.result)
                        ctx.put(site_id, len(self.stack) > finished.floor, Attr.PENDING)
                        break
                    if op.type in (OpType.CALL, OpType.RESUME):
                        call = op
                        break
                    try:
                        self.execute(op, ctx)
                    except _RejectCandidate:
                        resume = True
                        break
                    except Exception as exc:
                        if op.origin:
                            exc.add_note(op.origin)
                        raise
                if resume:
                    continue
                if call is not None:
                    site_id = call.site.id
                    resume = call.type is OpType.RESUME
                    if resume:
                        child = ctx.get(site_id, Attr.CHILD)
                    else:
                        child = self.child(ctx, call.site)
                        if child is None:
                            resume = True
                            continue
                        ctx.put(site_id, child, Attr.CHILD)
                    callers.append((ctx, pc, site_id))
                    ctx, pc = child, child.plan.graph.entry
                    continue

            edges = ctx.plan.graph.blocks[pc].edges
            resume = True
            for i in range(first, len(edges)):
                edge = edges[i]
                try:
                    if edge.guard is not None and not self.eval(edge.guard, ctx):
                        continue
                except _RejectCandidate:
                    break
                except Exception as exc:
                    if edge.origin:
                        exc.add_note(edge.origin)
                    raise
                if not edge.commit and i + 1 < len(edges):
                    self.checkpoint(ctx, pc, i + 1)
                pc = edge.target
                resume = False
                break

    def execute(
        self,
        op: SiteOp | SetOp | AdvanceOp | InitOp,
        ctx: _Context,
    ) -> None:
        site = op.site
        if op.type is OpType.INPUT:
            ctx.put(site.id, self.input_value(site, ctx), Attr.INPUT)
        elif isinstance(op, SetOp):
            self.assign(op, ctx)
        elif isinstance(op, AdvanceOp):
            if self.pending_end is None:
                width = self.bit_width(op.wire.width(op.inputs), ctx)
                if width < 0:
                    raise _RejectCandidate
                self.ensure(self.at + width)
            else:
                width = self.pending_end - self.at
                self.pending_end = None
            self.advance(width)
        elif isinstance(op, InitOp):
            low, high = op.inputs
            lower = self.size(low, ctx)
            upper = self.size(high, ctx) if high is not None else None
            if lower < 0 or (upper is not None and lower > upper):
                raise _RejectCandidate
            if self.encoding:
                items = self.sequence(ctx.get(site.id, Attr.INPUT))
                n = len(items)
                if n < lower or (upper is not None and n > upper):
                    raise _RejectCandidate
                ctx.put(site.id, items, Attr.INPUT)
                lower = upper = n
            ctx.put(site.id, 0, Attr.INDEX)
            ctx.put(site.id, lower, Attr.LOW)
            ctx.put(site.id, upper, Attr.HIGH)
            ctx.put(site.id, [])
        elif op.type is OpType.APPEND:
            item, = ctx.plan.graph.results[site.id].parts
            items = ctx.get(site.id)
            items.append(ctx.get(item))
            ctx.put(site.id, len(items), Attr.INDEX)
        elif op.type is not OpType.FINISH:
            raise NotImplementedError(op.type)

    @staticmethod
    def input_value(site: Site, ctx: _Context) -> object:
        source = MISSING
        if site.parent is not None:
            source = ctx.get(site.parent, Attr.INPUT)
            if site.role is Role.ITEM:
                source = source[ctx.get(site.parent, Attr.INDEX)]
        elif site.name is not None:
            source = dict.get(ctx.source, site.name, MISSING)
        if source is not MISSING or site.default_type is DefaultType.NONE:
            return source
        fallback = ctx.plan.defaults[site.id]
        if site.default_type is DefaultType.VALUE:
            return fallback
        if site.id not in ctx.generated:
            assert callable(fallback)
            ctx.generated[site.id] = fallback()
        return ctx.generated[site.id]

    def prepare(self, expr: Expr, ctx: _Context):
        def snapshot(term: Expr) -> int | None:
            if term._op not in (ExprOp.INPUT_SIZE, ExprOp.INPUT_COUNT):
                return None
            site = ctx.plan.graph.sites[term._args[0]]
            source = self.input_value(site, ctx)
            if term._op == ExprOp.INPUT_SIZE:
                if not isinstance(source, bytes):
                    raise _RejectCandidate
                return len(source)
            return len(self.sequence(source))

        return rewrite(expr, snapshot)

    def eval(self, expr: object, ctx: _Context):
        ctx.bits = self.at - ctx.start
        return evaluate(expr, ctx)

    def size(self, expr: int | Expr, ctx: _Context) -> int:
        result = self.eval(expr, ctx)
        if type(result) is not int:
            raise TypeError(f'{expr!r} must yield an integer')
        return result

    def bit_width(self, width: int | Expr, ctx: _Context) -> int:
        if isinstance(width, Expr) and width._op == ExprOp.BYTE_BITS:
            return self.size(width._args[0], ctx) * 8
        if isinstance(width, Expr) and width._op == ExprOp.ALIGN_BITS:
            unit = self.size(width._args[0], ctx)
            if unit <= 0:
                raise _RejectCandidate
            return (ctx.start - self.at) % (unit * 8)
        return self.size(width, ctx)

    def ensure(self, end: int) -> None:
        if end > len(self.data) * 8:
            if not isinstance(self.data, bytearray):
                raise _RejectCandidate
            self.data.extend(bytes((end + 7) // 8 - len(self.data)))

    def advance(self, width: int) -> None:
        self.at += width
        self.furthest = max(self.furthest, self.at)

    def span(self, expr: Expr, ctx: _Context) -> tuple[int, int]:
        offset, length = expr._args
        start = self.at if offset._op == ExprOp.POS else ctx.start + self.size(offset, ctx)
        width = self.bit_width(length, ctx)
        if start < ctx.start or width < 0:
            raise _RejectCandidate
        if offset._op == ExprOp.POS:
            self.pending_end = start + width
        elif start + width > self.at:
            raise _RejectCandidate
        return start, start + width

    def assign(self, op: SetOp, ctx: _Context) -> None:
        site, wire = op.site, op.wire
        dest, source = op.inputs
        if wire is None:
            ctx.put(site.id, self.eval(source, ctx), dest._args[1])
            return
        if dest._op == ExprOp.BUFFER:
            start, end = self.span(dest, ctx)
            self.store_buffer(wire, start, end, self.eval(source, ctx))
            return
        if source._op == ExprOp.BUFFER:
            start, end = self.span(source, ctx)
            self.ensure(end)
            result = self.load_buffer(wire, start, end)
        elif is_var(source, Attr.INPUT):
            result = ctx.values[source._args]
            if wire.type is WireType.EMPTY:
                if result is not MISSING and result is not None:
                    raise _RejectCandidate
                result = None
            elif wire.type is WireType.BYTES and not isinstance(result, bytes):
                raise _RejectCandidate
            elif wire.type in (WireType.PADDING, WireType.ALIGN) and result is MISSING:
                result = 0
        elif source._op == ExprOp.ASSIGNED:
            result = self.eval(self.prepare(source._args[0], ctx), ctx)
            supplied = ctx.get(site.id, Attr.INPUT)
            if supplied is not MISSING and (not isinstance(supplied, int) or supplied != result):
                raise _RejectCandidate
        else:
            result = self.eval(source, ctx)
        ctx.put(dest._args[0], result)

    def load_buffer(self, wire: Wire, start: int, end: int) -> int | bytes:
        assert isinstance(self.data, bytes)
        if wire.type is WireType.BYTES:
            chunk = read(self.data, start, end)
            return chunk if isinstance(chunk, bytes) else chunk.to_bytes((end - start) // 8)
        number = unpack(self.data, start, end, wire.endian)
        if wire.signed and number >= 1 << (wire.bits - 1):
            number -= 1 << wire.bits
        return number

    def store_buffer(self, wire: Wire, start: int, end: int, data: int | bytes) -> None:
        assert isinstance(self.data, bytearray)
        width = end - start
        if wire.type is WireType.BYTES:
            assert isinstance(data, bytes)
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

    def sequence(self, supplied: object) -> tuple:
        if type(supplied) is tuple:
            return supplied
        key = id(supplied)
        if key not in self.snapshots:
            if isinstance(supplied, (Mapping, str)) or not isinstance(supplied, Iterable):
                raise _RejectCandidate
            self.snapshots[key] = supplied, tuple(supplied)
        return self.snapshots[key][1]


def decode[S: Struct](cls: type[S], data: bytes | bytearray | memoryview) -> S:
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise TypeError('expected bytes-like input')
    search = Search(bytes(data))
    for obj, _ in search.struct(cls, 0, complete=True):
        return obj
    raise DecodeError(f'{cls.__name__}: no complete match (reached bit {search.furthest})')


def encode(obj: Struct) -> bytes:
    search = Search()
    for _, end in search.struct(type(obj), 0, obj, complete=True):
        return bytes(search.data[:end // 8])
    raise EncodeError(f'{type(obj).__name__}: no byte-aligned encoding')
