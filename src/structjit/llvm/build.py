"""Construct Python objects from the successful path through the result buffer."""

from llvmlite import ir

from ..ir import ResultType
from ..nodes import StructNode
from .emitter import DATA, END, FIRST_ITEM, HEADER, I32, I64, NULL, PTR, START, TAG, VALUE, Emitter


class BuildEmitter(Emitter):
    """Box only the selected prefix. Each node returns one owned reference."""

    def emit(self, root: StructNode) -> None:
        b = self.b
        _, base, self.refs = self.fn.args
        obj = self.call('PyType_GenericAlloc', self.ref(root), I64(0))
        with b.if_then(b.icmp_unsigned('==', obj, NULL), likely=False):
            b.ret(NULL)
        attrs = self.call('PyObject_GenericGetDict', obj, NULL)
        with b.if_then(b.icmp_unsigned('==', attrs, NULL), likely=False):
            self.call('Py_DecRef', obj)
            b.ret(NULL)
        error = self.block('release')
        self.root = root
        self.plan = self.compiler.plans[root]
        for i, field in enumerate(self.plan.fields):
            if field.name is None:
                continue
            cell = self.read(base, HEADER + i)
            item = self.box(field.id, cell, error)
            self.check(item, error)
            status = self.call('PyDict_SetItem', attrs, self.field_name(root, i), item)
            self.call('Py_DecRef', item)
            with b.if_then(b.icmp_signed('<', status, I32(0)), likely=False):
                b.branch(error)
        self.call('Py_DecRef', attrs)
        b.ret(obj)
        b.position_at_end(error)
        self.call('Py_DecRef', attrs)
        self.call('Py_DecRef', obj)
        b.ret(NULL)

    def check(self, obj: ir.Value, error: ir.Block) -> None:
        with self.b.if_then(self.b.icmp_unsigned('==', obj, NULL), likely=False):
            self.b.branch(error)

    def box(self, site_id: int, cell: ir.Value, error: ir.Block) -> ir.Value:
        b = self.b
        result = self.plan.results[site_id]
        if result.target is not None:
            target = self.compiler.layout.child(self.root, result.target)
            return b.call(self.compiler.builders[target], [self.ctx, cell, self.refs])
        if result.type is ResultType.NONE:
            obj = self.ref(None)
            self.call('Py_IncRef', obj)
            return obj
        if result.type is ResultType.CHOICE:
            join = self.block('join')
            child = b.add(cell, I64(HEADER))
            switch = b.switch(self.read(cell, TAG), error)
            incoming = []
            for i, branch in enumerate(result.parts):
                target = self.block('box_branch')
                switch.add_case(I64(i), target)
                b.position_at_end(target)
                obj = self.box(branch, child, error)
                incoming.append((obj, b.block))
                b.branch(join)
            b.position_at_end(join)
            result = b.phi(PTR)
            for obj, block in incoming:
                result.add_incoming(obj, block)
            return result
        number = self.read(cell, VALUE)
        if result.type is ResultType.BYTES:
            index = b.lshr(self.read(cell, START), I64(3))
            return self.call('PyBytes_FromStringAndSize', b.gep(self.get(DATA), [index]), number)
        if result.type is ResultType.INTEGER:
            return self.call('PyLong_FromUnsignedLongLong', number)

        if result.type is not ResultType.LIST:
            raise NotImplementedError(result.type)
        items = self.call('PyList_New', number)
        self.check(items, error)
        loop, body, failed, end = [self.block(name) for name in ('list', 'append', 'drop', 'end')]
        first = b.add(cell, I64(FIRST_ITEM))
        before = b.block
        b.branch(loop)
        b.position_at_end(loop)
        i, current = b.phi(I64), b.phi(I64)
        i.add_incoming(I64(0), before)
        current.add_incoming(first, before)
        b.cbranch(b.icmp_unsigned('<', i, number), body, end)
        b.position_at_end(body)
        obj = self.box(result.parts[0], current, failed)
        self.check(obj, failed)
        # SetItem steals the new reference, even on failure.
        status = self.call('PyList_SetItem', items, i, obj)
        with b.if_then(b.icmp_signed('<', status, I32(0)), likely=False):
            b.branch(failed)
        current.add_incoming(b.add(self.read(current, END), I64(1)), b.block)
        i.add_incoming(b.add(i, I64(1)), b.block)
        b.branch(loop)
        b.position_at_end(failed)
        self.call('Py_DecRef', items)
        b.branch(error)
        b.position_at_end(end)
        return items
