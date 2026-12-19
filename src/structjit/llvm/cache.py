"""Deterministic search graph identity and relocatable codec cache records."""

from __future__ import annotations

import json
import os
import struct
import sys
import zlib
from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import quote

from ..errors import DecodeError, EncodeError
from ..expr import MISSING, Attr, structural_key
from ..fields import Struct
from ..ir import AdvanceOp, Graph, ReturnOp, SetOp, bind_graph
from ..ir.lower import BoundGraph
from ..nodes import StructNode
from ..optimizer import optimize_plans

# Bump for incompatible code generation or reference recipes.
ABI = 15
_MAGIC = b'SJC\x01'
_HEADER = struct.Struct('>4sI')  # Magic and encoder length. Decoder follows to EOF.
_LENGTHS = struct.Struct('>II')  # Reference table and compressed IR lengths.
_FIXED = {
    'missing': MISSING,
    'none': None,
    'zero': 0,
    'dict': dict,
    'bytes': bytes,
    'int': int,
    'list': list,
    'tuple': tuple,
    'excluded': (Mapping, str),
    'iterable': Iterable,
    'TypeError': TypeError,
    'IndexError': IndexError,
    'OverflowError': OverflowError,
    'NotImplementedError': NotImplementedError,
    'DecodeError': DecodeError,
    'EncodeError': EncodeError,
}
_FIXED_NAMES = {obj: name for name, obj in _FIXED.items()}


def _json(value: object) -> bytes:
    return json.dumps(value, separators=(',', ':'), allow_nan=False).encode('ascii')


class Layout:
    """Number reachable graphs and resolve symbolic references in the current process."""

    def __init__(self, root: type[Struct], encoding: bool, *, optimize: bool = True) -> None:
        self.root = root
        self.encoding = encoding
        self.plans: dict[StructNode, Graph] = {}
        self.ids: dict[StructNode, int] = {}
        self.bindings: dict[StructNode, BoundGraph] = {}
        pending: list[StructNode] = [root]
        while pending:
            cls = pending.pop()
            if cls in self.ids:
                continue
            if not issubclass(cls, Struct) or cls is Struct or cls.__new__ is not object.__new__:
                raise NotImplementedError('LLVM requires a plain Struct with its original layout')
            self.ids[cls] = len(self.ids)
            bound = bind_graph(cls, encoding=encoding, nested=cls is not root)
            self.bindings[cls] = bound
            self.plans[cls] = bound.graph
            pending.extend(reversed(bound.children))
        if optimize:
            self.plans = optimize_plans(self.plans)
        self.classes = tuple(self.plans)
        self.signature = tuple(self._plan(cls) for cls in self.classes)

    def child(self, cls: StructNode, target: int) -> StructNode:
        return self.bindings[cls].children[target]

    def _expr(self, value: object):
        return structural_key(value, self._literal)

    @staticmethod
    def _literal(value: object):
        if isinstance(value, Attr):
            return value.value
        if type(value) is bytes:
            return 'bytes', value.hex()
        if value is None or type(value) in (str, int, bool):
            return value
        if isinstance(value, int):
            # Some operations (index, divisor) require an exact builtin int.
            return 'int_subclass', int(value)
        raise NotImplementedError(f'unsupported LLVM expression: {value!r}')

    def _plan(self, cls: StructNode) -> tuple:
        plan = self.plans[cls]
        children = tuple(self.ids[child] for child in self.bindings[cls].children)
        results = tuple(
            (result.type.name, result.parts, result.target, shape.scalar, shape.nullable)
            for result, shape in zip(plan.results, plan.shapes, strict=True)
        )
        blocks = []
        for block in plan.blocks:
            ops = []
            for op in block.ops:
                location = None if isinstance(op, ReturnOp) else op.site.id
                args = tuple(map(self._expr, op.inputs))
                format_key = None
                if isinstance(op, (SetOp, AdvanceOp)) and op.wire is not None:
                    wire = op.wire
                    format_key = (wire.type.name, wire.bits, wire.signed, wire.endian, wire.checked)
                ops.append((op.type.name, location, args, format_key, op.origin))
            edges = tuple(
                (edge.target, self._expr(edge.guard), edge.commit, edge.origin)
                for edge in block.edges
            )
            blocks.append((ops, edges))
        sites = tuple(
            (site.role.name, site.index, site.name, site.default_type.name, site.parent)
            for site in plan.sites
        )
        return plan.name, children, plan.parent_fields, plan.arguments, results, sites, plan.entry, blocks

    def fingerprint(self, platform: tuple) -> str:
        return sha256(_json((ABI, platform, self.encoding, self.signature))).hexdigest()

    def reference(self, obj: object) -> tuple:
        if isinstance(obj, StructNode) and obj in self.ids:
            return 'struct', self.ids[obj]
        if isinstance(obj, str):
            return 'message', obj
        return 'fixed', _FIXED_NAMES[obj]

    def resolve(self, key: tuple | list):
        match key:
            case 'struct', index:
                return self.classes[index]
            case 'field', index, field:
                return self.plans[self.classes[index]].fields[field].name
            case 'factory_key', site:
                return site
            case 'default', index, site:
                return self.bindings[self.classes[index]].defaults[site]
            case 'fixed', name:
                return _FIXED[name]
            case 'message', str(message):
                return message
        raise ValueError('invalid reference in codec cache')


def path_for(cls: type[Struct], directory: str | os.PathLike[str] | None) -> Path:
    module = sys.modules.get(cls.__module__)
    source = getattr(module, '__file__', None)
    name = cls.__module__
    if directory is None:
        directory = os.environ.get('STRUCTJIT_CACHE_DIR')
    if directory is None:
        parent = Path(source).parent if source else Path.cwd()
        directory = parent / '__pycache__' / 'structjit'
        if source:
            name = Path(source).stem
    elif name == '__main__' and source:
        name = getattr(getattr(module, '__spec__', None), 'name', None) or Path(source).stem
    # Local classes contain <locals>. Dynamic classes can also contain path separators.
    return Path(directory) / quote(f'{name}.{cls.__qualname__}.sjc', safe='')


def _read(path: Path, encoding: bool) -> bytes:
    try:
        with path.open('rb') as file:
            magic, size = _HEADER.unpack(file.read(_HEADER.size))
            if magic != _MAGIC or size + _HEADER.size > os.fstat(file.fileno()).st_size:
                return b''
            if encoding:
                return file.read(size)
            file.seek(size, os.SEEK_CUR)
            return file.read()
    except (FileNotFoundError, struct.error):
        return b''


def load(path: Path, fingerprint: str, layout: Layout) -> tuple[tuple, bytes, bytes] | None:
    data = _read(path, layout.encoding)
    if data[:32] != bytes.fromhex(fingerprint):
        return None
    checksum, payload = data[32:64], data[64:]
    if sha256(data[:32] + payload).digest() != checksum:
        return None
    try:
        refs_len, ir_len = _LENGTHS.unpack_from(payload)
        start = _LENGTHS.size
        end = start + refs_len
        if end + ir_len >= len(payload):
            return None
        keys = json.loads(payload[start:end])
        constants = tuple(map(layout.resolve, keys))
    except (ValueError, KeyError, IndexError, TypeError, struct.error):
        return None
    return constants, payload[end:end + ir_len], payload[end + ir_len:]


@contextmanager
def _write_lock(directory: Path) -> Iterator[None]:
    # Serialize only the read/merge/replace step, never LLVM compilation or cache hits.
    if sys.platform == 'win32':
        import msvcrt

        flags = os.O_CREAT | os.O_RDWR | os.O_TEMPORARY
        with os.fdopen(os.open(directory / '.sjc.lock', flags), 'r+b') as file:
            msvcrt.locking(file.fileno(), msvcrt.LK_LOCK, 1)
            yield
    else:
        import fcntl

        fd = os.open(directory, os.O_RDONLY)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            yield
        finally:
            os.close(fd)


def save(
    path: Path,
    fingerprint: str,
    encoding: bool,
    references: tuple,
    ir: str,
    obj: bytes,
) -> None:
    # Keep the diagnostic text available without parsing it on a warm start.
    refs = _json(references)
    text = zlib.compress(ir.encode(), level=1)
    payload = _LENGTHS.pack(len(refs), len(text)) + refs + text + obj
    key = bytes.fromhex(fingerprint)
    record = key + sha256(key + payload).digest() + payload
    path.parent.mkdir(parents=True, exist_ok=True)
    with _write_lock(path.parent):
        other = _read(path, not encoding)
        encoder, decoder = (record, other) if encoding else (other, record)
        file = NamedTemporaryFile(dir=path.parent, delete=False)
        temp = Path(file.name)
        try:
            with file:
                file.write(_HEADER.pack(_MAGIC, len(encoder)))
                file.write(encoder)
                file.write(decoder)
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)
