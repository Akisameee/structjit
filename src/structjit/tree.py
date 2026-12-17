"""Render the exact nodes used by the search engine."""

from __future__ import annotations

from .expr import MISSING, Expr
from .nodes import (
    AlignNode,
    Assert,
    BytesNode,
    ChoiceNode,
    EmptyNode,
    IntegerNode,
    Node,
    PaddingNode,
    RepeatNode,
    StructNode,
    StructRefNode,
)


def _checks(assertions: tuple[Assert, ...]) -> str:
    return ''.join(f' {check.kind}={check.expr!r}' for check in assertions)


def describe(node: Node) -> str:
    if isinstance(node, IntegerNode):
        label = 'Int' if node.signed else 'UInt'
        return f'{label}{node.bits}' + (' little' if node.endian == 'little' else '')
    if isinstance(node, BytesNode):
        return f'Bytes({node.length!r})'
    if isinstance(node, PaddingNode):
        return f'Padding({node.bits!r})'
    if isinstance(node, AlignNode):
        return f'Align({node.unit!r})'
    if isinstance(node, StructNode):
        return f'Struct {node.__name__}' + _checks(node._bounds)
    if isinstance(node, ChoiceNode):
        return 'Choice OPTIONAL' if node.optional else 'Choice'
    if isinstance(node, EmptyNode):
        return 'Empty (implicit)'
    if not isinstance(node, RepeatNode):
        raise NotImplementedError(f'cannot describe {type(node).__name__}')
    low, high = node.minimum, node.maximum
    if high is None and isinstance(low, int) and low in (0, 1):
        return 'Repeat SOME' if low else 'Repeat MANY'
    return f'Repeat({low!r}, {high!r})'


def _node(
    node: Node | Assert,
    name: str | None = None,
    guard: Expr | bool | None = None,
) -> tuple[str, list]:
    if isinstance(node, Assert):
        return f'Assert({node.expr!r})', []
    original = node
    if isinstance(node, StructRefNode):
        node = node.target
    label = describe(node)
    children = []
    if isinstance(node, ChoiceNode):
        children = [_node(child, guard=condition) for condition, child in node.branches]
    elif isinstance(node, RepeatNode):
        children = [_node(node.node)]
    elif isinstance(node, StructNode):
        children = [
            _node(field) if isinstance(field, Assert) else _node(field.node, field.name)
            for field in node.fields
        ]
    if guard is not None:
        label += f' when={guard!r}'
    label += _checks(original.assertions)
    if original.assign is not MISSING:
        label += f' << {original.assign!r}'
    if original.default is not MISSING:
        label += f' default={original.default!r}'
    if original.default_factory is not MISSING:
        factory = original.default_factory
        label += f' default_factory={getattr(factory, "__qualname__", type(factory).__name__)}'
    if name is not None:
        label = f'{name}: {label}'
    return label, children


def tree(root: StructNode) -> str:
    label, children = _node(root)
    lines = [label]

    def draw(children: list[tuple[str, list]], prefix: str) -> None:
        for index, (label, nested) in enumerate(children):
            last = index == len(children) - 1
            lines.append(prefix + ('└── ' if last else '├── ') + label)
            draw(nested, prefix + ('    ' if last else '│   '))

    draw(children, '')
    return '\n'.join(lines)
