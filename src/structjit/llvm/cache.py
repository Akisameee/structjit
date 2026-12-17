"""Deterministic search graph identity and relocatable codec cache records."""

from __future__ import annotations

import json
import struct
import zlib
from collections.abc import Iterable, Mapping
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile

from ..errors import DecodeError, EncodeError
from ..expr import MISSING, structural_key
from ..fields import Struct
from ..ir import Graph, OpType, bind_graph
from ..ir.lower import BoundGraph
from ..nodes import StructNode
from ..optimizer import optimize_plans

# Bump for incompatible code generation, reference recipes, or record layouts.
ABI = 12
_HEADER = struct.Struct('>II')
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
            bound = bind_graph(cls, encoding=encoding)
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
            (result.type.name, result.parts, result.target, shape.scalar)
            for result, shape in zip(plan.results, plan.shapes, strict=True)
        )
        blocks = []
        for block in plan.blocks:
            ops = []
            for op in block.ops:
                site = op.site
                location = None if site is None else site.id
                if op.type is OpType.ENTER:
                    assert site is not None
                    args = (site.role.name, site.index, site.name, site.default_type.name)
                else:
                    args = tuple(map(self._expr, op.inputs))
                wire = op.wire
                format_key = None
                if wire is not None:
                    format_key = (wire.type.name, wire.bits, wire.signed, wire.endian, wire.checked)
                ops.append((op.type.name, location, args, format_key, op.origin))
            edges = tuple(
                (edge.target, self._expr(edge.guard), edge.commit, edge.origin)
                for edge in block.edges
            )
            blocks.append((ops, edges))
        return plan.name, children, results, plan.entry, blocks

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


def load(path: Path, fingerprint: str, layout: Layout) -> tuple[tuple, bytes, bytes] | None:
    try:
        data = path.read_bytes()
    except FileNotFoundError:
        return None
    checksum, payload = data[:32], data[32:]
    if sha256(bytes.fromhex(fingerprint) + payload).digest() != checksum:
        return None
    try:
        refs_len, ir_len = _HEADER.unpack_from(payload)
        start = _HEADER.size
        end = start + refs_len
        if end + ir_len >= len(payload):
            return None
        keys = json.loads(payload[start:end])
        constants = tuple(map(layout.resolve, keys))
    except (ValueError, KeyError, IndexError, TypeError, struct.error):
        return None
    return constants, payload[end:end + ir_len], payload[end + ir_len:]


def save(path: Path, fingerprint: str, references: tuple, ir: str, obj: bytes) -> None:
    # Keep the diagnostic text available without parsing it on a warm start.
    refs = _json(references)
    text = zlib.compress(ir.encode(), level=1)
    payload = _HEADER.pack(len(refs), len(text)) + refs + text + obj
    checksum = sha256(bytes.fromhex(fingerprint) + payload).digest()
    path.parent.mkdir(parents=True, exist_ok=True)
    file = NamedTemporaryFile(dir=path.parent, delete=False)
    temp = Path(file.name)
    try:
        with file:
            file.write(checksum)
            file.write(payload)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)
