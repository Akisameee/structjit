"""Symbolic expressions. Only a field's own assertion sees its candidate."""

import operator
from dataclasses import dataclass

MISSING = object()
FIELD_REFS = ('branchof', 'countof', 'sizeof', 'bitsizeof')
_BINARY = {
    '+': operator.add, '-': operator.sub, '*': operator.mul,
    '/': operator.truediv, '//': operator.floordiv, '%': operator.mod,
    '<<': operator.lshift, '>>': operator.rshift,
    '&': operator.and_, '|': operator.or_, '^': operator.xor,
    '==': operator.eq, '!=': operator.ne, '<': operator.lt,
    '<=': operator.le, '>': operator.gt, '>=': operator.ge,
}


def _binary(symbol, reverse=False):
    def combine(left, right):
        return Expr(symbol, (right, left) if reverse else (left, right))
    return combine


@dataclass(frozen=True, slots=True, eq=False)
class Expr:
    _op: str
    _args: tuple = ()

    def __getattr__(self, name):
        if self._op == 'pos' and name == 'bits':
            return self
        if name.startswith('_'):
            raise AttributeError(name)
        return Expr('.', (self, name))

    def __getitem__(self, index):
        return Expr('[]', (self, index))

    def __bool__(self):
        raise TypeError('symbolic expressions have no Python truth value, use & or |')

    def __invert__(self):
        return Expr('~', (self,))

    def __neg__(self):
        return Expr('neg', (self,))

    __add__, __radd__ = _binary('+'), _binary('+', True)
    __sub__, __rsub__ = _binary('-'), _binary('-', True)
    __mul__, __rmul__ = _binary('*'), _binary('*', True)
    __truediv__, __rtruediv__ = _binary('/'), _binary('/', True)
    __floordiv__, __rfloordiv__ = _binary('//'), _binary('//', True)
    __mod__, __rmod__ = _binary('%'), _binary('%', True)
    __lshift__, __rlshift__ = _binary('<<'), _binary('<<', True)
    __rshift__, __rrshift__ = _binary('>>'), _binary('>>', True)
    __and__, __rand__ = _binary('&'), _binary('&', True)
    __or__, __ror__ = _binary('|'), _binary('|', True)
    __xor__, __rxor__ = _binary('^'), _binary('^', True)
    __eq__, __ne__ = _binary('=='), _binary('!=')
    __lt__, __le__ = _binary('<'), _binary('<=')
    __gt__, __ge__ = _binary('>'), _binary('>=')

    def __repr__(self):
        if not self._args or self._op in ('i', 'value'):
            return self._op
        a = self._args[0]
        if self._op == 'literal':
            return repr(a)
        if self._op in ('min_len', 'max_len', 'buffer'):
            return f'{self._op}({a!r}, {self._args[1]!r})'
        if self._op in ('offset', 'assigned', 'align_bits', 'byte_bits'):
            return f'{self._op}({a!r})'
        if self._op in FIELD_REFS:
            return f'{self._op}({a!r})'
        if self._op in ('input_size', 'input_count', 'input_hint'):
            return f'{self._op}(this.{self._args[1]})'
        if self._op == 'field':
            return f'this.{self._args[1]}'
        if self._op == '.':
            return f'{a!r}.{self._args[1]}'
        if self._op == '[]':
            return f'{a!r}[{self._args[1]!r}]'
        if len(self._args) == 1:
            return ('-' if self._op == 'neg' else '~') + repr(a)
        return f'({a!r} {self._op} {self._args[1]!r})'


this = Expr('this')
value = Expr('value')
pos = Expr('pos')
i = Expr('i')


def _field_ref(kind, field):
    if (
        not isinstance(field, Expr)
        or field._op != '.'
        or field._args[0]._op != 'this'
    ):
        raise TypeError(f'{kind} expects this.field')
    return Expr(kind, (field,))


def branchof(field):
    """Zero-based index of the selected direct choice branch, including Empty."""
    return _field_ref('branchof', field)


def bitsizeof(field):
    """Bit width of a fixed declaration or the selected field on this path."""
    if isinstance(field, Expr):
        return _field_ref('bitsizeof', field)
    from .nodes import BytesNode, IntegerNode, PaddingNode

    if isinstance(field, IntegerNode | PaddingNode) and type(field.bits) is int:
        return field.bits
    if isinstance(field, BytesNode) and type(field.length) is int:
        return 8 * field.length
    raise TypeError('expected a fixed integer, Bytes, Padding or this.field')


def sizeof(field):
    """Whole bytes occupied by a fixed declaration or a field on the selected path."""
    if isinstance(field, Expr):
        return _field_ref('sizeof', field)
    length, tail = divmod(bitsizeof(field), 8)
    if tail:
        raise ValueError('sizeof requires whole bytes, use bitsizeof for bit fields')
    return length


def countof(field):
    """Number of elements of a repeated field."""
    return _field_ref('countof', field)


def conjunction(old, new):
    if old is None:
        return new
    return Expr('and', (old, new))


def evaluate(expr, context):
    """Read only the references reached on this path, including short-circuit guards."""
    if not isinstance(expr, Expr):
        return expr
    op, args = expr._op, expr._args
    if op == 'literal':
        return args[0]
    if op in FIELD_REFS:
        index = args[0]._args[0]
        if op in ('sizeof', 'bitsizeof'):
            return context.field_size(index, args[1], bits=op == 'bitsizeof')
        record = context.base.records[index]
        return record.branch if op == 'branchof' else len(record.value)
    if op == 'field':
        return context.fields[args[1]]
    if op == 'this':
        return context.fields
    if op == 'ctx':
        return context
    if op == 'value':
        if not args:
            raise NameError('value is only available with a current candidate')
        return context.value
    if op == 'i':
        if not args:
            raise NameError('i is only available inside a Repeat item')
        return context.index(args[0])
    if op == 'pos':
        return context.bits
    if op == 'offset':
        return context.base.records[args[0]._args[0]].start - context.base.start

    left = evaluate(args[0], context)
    if op == '.':
        name = args[1]
        if isinstance(left, dict):
            if name not in left:
                raise NameError(f'{expr!r} is undefined here')
            return left[name]
        return getattr(left, name)
    if op == '~':
        return not left if isinstance(left, bool) else ~left
    if op == 'neg':
        return -left
    if op == 'and' and not left:
        return False
    if op == 'or' and left:
        return True
    right = evaluate(args[1], context)
    if op in ('and', 'or'):
        return bool(right)
    if op in ('min_len', 'max_len'):
        if type(right) is not int:
            raise TypeError(f'{args[1]!r} must yield an integer')
        if right < 0:
            return False
        return left >= right * 8 if op == 'min_len' else left <= right * 8
    if op == '[]':
        return left[right]
    return _BINARY[op](left, right)
