# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Whether a call of a plain-Python helper is known to change nothing, so
that a rolled loop whose body makes it stays rolled.

A rolled body is traced once: the helper runs once, and every iteration
plays what that one call returned. That is the program only if the helper
changes no state that existed before the call and returns the same value
each time. ``changes_nothing`` reads the helper's code, without running it,
and answers yes only for code made of nothing but what is listed here.
Everything else is not known, and the caller writes the loop out, one
traced iteration after the other, as it does without this module.

**What a helper may hold**, through its arguments, its defaults, the cells
of its closure and the global names its code reads:

- values: ``None``, ``bool``, ``int``, ``float``, ``complex``, ``str``,
  ``bytes`` and ``range`` objects, and tuples and frozensets of values;
- lists, dicts and sets of values (*existing containers*);
- the builtins of ``_BUILTINS`` and the builtin exception classes; not
  ``str`` and ``bytes`` as functions, which run a codec or an error handler
  registered under a name they are given;
- the functions and constants of ``math`` and ``cmath``, read as
  ``math.cos`` or imported by name;
- other Python functions that pass this same check (not as arguments).

Each is recognised by its exact type or by identity. An instance of any
other class, a subclass of the types above, an object whose class has a
metaclass of its own, any other module or callable, and so everything of
NumPy, is not known.

**What the interpreter consults** to call a helper and to find what its
names stand for is held to the same: each of these is of the exact built-in
type named, and each key of a dict is a ``str`` and no subclass of it. A
key of another class could answer the lookup of a name with code of its
own.

- of the function: its ``__defaults__`` and ``__closure__``, tuples or
  ``None``; its ``__kwdefaults__``, a dict or ``None``; its ``__dict__``,
  an empty dict; its ``__globals__``, a dict; and its ``__builtins__``, a
  dict, if a name it reads is not in its globals;
- of its code object: ``co_exceptiontable``, bytes; ``co_names``, a tuple
  of ``str``; and ``co_consts``, a tuple of ``None``, ``Ellipsis``,
  numbers, strings, bytes, and tuples, frozensets and slices of them, and
  the code objects nested in it, held to the same (``co_code`` is bytes
  and the names of locals are strings whatever a code object is made
  from; what the bytes say is read as a compiler's, see below);
- of ``math`` or ``cmath``, where the code reads a member: the module's
  dict, in which the member is still the one this module saw first;
- of the call: its positional arguments, a list, and its keyword
  arguments, a dict.

Local names, annotations and a function's name are not consulted by a call.

**What its code may do**: the instructions of ``_KNOWN``. They compute with
what the helper holds and with the objects it makes, call what it holds,
and read the attributes of ``_ATTRIBUTES``: the methods and fields of those
values and containers, but for the ones that follow attributes named in
text (``str.format``) or look a codec up by name (``str.encode``). Not
among them: an assignment to a global name, to a name of the closure or to
an attribute, an import, a ``while`` loop, a ``try`` that guards a
statement (a body of only ``pass`` guards nothing; under a ``finally`` the
``else`` is guarded too), ``with``, ``match`` with a sequence, mapping or
class pattern, a nested function, lambda or generator expression, a class,
``yield`` and ``await``.

Computing with these values makes only more of them, new containers,
iterators over them and methods of them, so the only state such code can
change that existed before the call is an existing container, and only by
an item assignment, a ``del`` of an item, an augmented assignment or a
method, which is an attribute it reads. So the answer is yes when the code
either holds no existing container, or has none of those instructions and
reads no attribute other than a function or constant of ``math`` or
``cmath``. The check is the same whichever branch the call would take.

Three things are outside what the check follows. A value made from the
address of an object the helper makes, such as the text of an iterator,
may differ from call to call. What the interpreter itself calls while any
code runs, such as a replaced ``warnings.showwarning`` or a trace
function, is not read. And the instructions are taken to be a compiler's:
those that fill a list, set or dict display or a comprehension are taken
to fill the container made for it, which holds for code compiled from
source and not for instructions put together by hand.

The answer is never kept: the values behind a helper's names may be others
at the next call, and so may the keys of a dict, which is why each dict is
walked again at each check, once. What is kept, per code object, is what
its instructions and constants say (``_summary``): code objects do not
change.
"""

from __future__ import annotations

import builtins
import cmath
import math
import types
from itertools import repeat
from operator import is_
from typing import TYPE_CHECKING, Any

from .._errors import _hide
from ._bytecode_normalize import (
    _CONDITIONAL_JUMPS,
    _IN_PLACE_OPS,
    BINARY,
    BUILD_CONST_KEY_MAP,
    BUILD_LIST,
    BUILD_MAP,
    BUILD_SET,
    BUILD_SLICE,
    BUILD_STRING,
    BUILD_TUPLE,
    CALL,
    CALL_EX,
    CALL_KW,
    COMPARE,
    CONTAINS,
    CONVERT,
    COPY,
    DELETE_FAST,
    DELETE_SUBSCR,
    DICT_MERGE,
    FOR_ITER,
    FORMAT,
    GET_ITER,
    IS,
    JUMP,
    LIST_APPEND,
    LIST_EXTEND,
    LOAD_ATTR,
    LOAD_CONST,
    LOAD_DEREF,
    LOAD_FAST,
    LOAD_FAST_AND_CLEAR,
    LOAD_GLOBAL,
    MAP_ADD,
    NOT,
    NOTE_INPLACE,
    POP_TOP,
    RAISE,
    RETURN,
    SET_ADD,
    SET_UPDATE,
    STORE_FAST,
    STORE_FAST_MAYBE,
    STORE_SUBSCR,
    SUBSCR,
    SWAP,
    UNARY,
    UNPACK_EX,
    UNPACK_SEQUENCE,
    decode,
)

# pytest leaves this module's lines out of a PulseError's traceback.
__tracebackhide__ = _hide

if TYPE_CHECKING:
    from types import CodeType

    _SUMMARIES: dict[int, tuple[CodeType, tuple[bool, tuple[tuple[str, str | None], ...]] | None]]

_VALUES = frozenset({type(None), bool, int, float, complex, str, bytes, range})
# What a code object's constants may be, beside tuples, frozensets and
# slices of them and nested code objects.
_CONSTANTS = frozenset({type(None), type(...), bool, int, float, complex, str, bytes})
_CONTAINERS = frozenset({list, dict, set})
# Builtins that change nothing they are given and hand out no object that
# existed before the call, other than what they are given.
_BUILTINS = (
    abs,
    all,
    any,
    bin,
    bool,
    chr,
    complex,
    dict,
    divmod,
    enumerate,
    filter,
    float,
    frozenset,
    hex,
    int,
    isinstance,
    iter,
    len,
    list,
    map,
    max,
    min,
    next,
    oct,
    ord,
    pow,
    range,
    repr,
    reversed,
    round,
    set,
    slice,
    sorted,
    sum,
    tuple,
    zip,
)
# The attributes a helper may read: methods and fields of the values and
# containers above and of exceptions. Not ``format`` and ``format_map``,
# which read the attributes their text names, of any object they are given;
# not ``encode`` and ``decode``, which run a codec or an error handler
# registered under a name.
_ATTRIBUTES = frozenset(
    (
        "real imag numerator denominator conjugate bit_length bit_count as_integer_ratio "
        "is_integer to_bytes from_bytes hex fromhex "
        "capitalize casefold center count endswith expandtabs find index isalnum isalpha "
        "isascii isdecimal isdigit isidentifier islower isnumeric isprintable isspace istitle "
        "isupper join ljust lower lstrip maketrans partition removeprefix removesuffix replace "
        "rfind rindex rjust rpartition rsplit rstrip split splitlines startswith strip swapcase "
        "title translate upper zfill "
        "append clear copy extend insert pop remove reverse sort "
        "fromkeys get items keys popitem setdefault update values "
        "add difference difference_update discard intersection intersection_update isdisjoint "
        "issubset issuperset symmetric_difference symmetric_difference_update union "
        "start stop step indices args"
    ).split()
)
_HEAP_TYPE = 1 << 9


def _members(module: types.ModuleType) -> dict[str, Any]:
    """The constants and the functions of *module*, by name."""
    return {
        name: value
        for name, value in vars(module).items()
        if not name.startswith("_")
        and (
            type(value) in (float, complex)
            or (type(value) is types.BuiltinFunctionType and value.__self__ is module)
        )
    }


def _is_builtin(value: Any) -> bool:
    """Whether *value* is a function or a class the interpreter defines."""
    if type(value) is types.BuiltinFunctionType:
        return value.__self__ is builtins
    return type(value) is type and not value.__flags__ & _HEAP_TYPE


_MODULES = {id(math): (math, _members(math)), id(cmath): (cmath, _members(cmath))}
# What a helper may call, by identity.
_CALLS = frozenset(
    [
        *(value for value in _BUILTINS if _is_builtin(value)),
        *(
            value
            for value in vars(builtins).values()
            if _is_builtin(value) and type(value) is type and issubclass(value, BaseException)
        ),
        *(
            value
            for _, members in _MODULES.values()
            for value in members.values()
            if type(value) is types.BuiltinFunctionType
        ),
    ]
)
_CO_NOT_A_PLAIN_CALL = 0x20 | 0x80 | 0x100 | 0x200  # generator, coroutine, async generator
# The instructions a helper's code may have. Any other, and any that a later
# decoder adds, is not known.
_KNOWN = frozenset(
    {
        LOAD_FAST,
        STORE_FAST,
        DELETE_FAST,
        LOAD_FAST_AND_CLEAR,
        STORE_FAST_MAYBE,
        LOAD_CONST,
        LOAD_GLOBAL,
        LOAD_DEREF,
        LOAD_ATTR,
        CALL,
        CALL_KW,
        CALL_EX,
        BINARY,
        NOTE_INPLACE,
        UNARY,
        NOT,
        COMPARE,
        IS,
        CONTAINS,
        SUBSCR,
        STORE_SUBSCR,
        DELETE_SUBSCR,
        BUILD_SLICE,
        BUILD_TUPLE,
        BUILD_LIST,
        BUILD_MAP,
        BUILD_CONST_KEY_MAP,
        BUILD_SET,
        BUILD_STRING,
        LIST_APPEND,
        LIST_EXTEND,
        SET_ADD,
        SET_UPDATE,
        MAP_ADD,
        DICT_MERGE,
        UNPACK_SEQUENCE,
        UNPACK_EX,
        CONVERT,
        FORMAT,
        POP_TOP,
        COPY,
        SWAP,
        GET_ITER,
        FOR_ITER,
        JUMP,
        *_CONDITIONAL_JUMPS,
        RETURN,
        RAISE,
    }
)
# How many functions and container items one check reads before it gives up.
_HELPER_LIMIT = 32
_ITEM_LIMIT = 4096
_SUMMARY_LIMIT = 4096
_MISSING = object()


class _Reach:
    """What one check has found: whether the helpers hold a list, dict or
    set that existed before the call (``existing``), whether their code has
    an instruction that can change an object (``stores``), the containers
    and the functions read so far, by id, and the functions still to read.
    The objects are kept with their ids, so that no id is given out twice."""

    __slots__ = ("containers", "dicts", "existing", "functions", "items", "stores", "todo")

    def __init__(self) -> None:
        self.existing = False
        self.stores = False
        self.items = 0
        self.containers: dict[int, Any] = {}
        self.dicts: dict[int, Any] = {}
        self.functions: dict[int, Any] = {}
        self.todo: list[Any] = []


def _all_strings(names: Any) -> bool:
    """Whether each item of the tuple or each key of the dict *names*, of
    one of those exact types, is a ``str`` and of no subclass. Nothing but
    the type of each item is looked at, so no item runs code of its own."""
    return all(map(is_, map(type, names), repeat(str)))


def _names(scope: Any, reach: _Reach) -> bool:
    """Whether *scope* is a dict whose keys are all strings, so that the
    lookup of a name in it runs no key's code. Each dict is walked once per
    check; it is not remembered after it, as its keys may change."""
    if id(scope) in reach.dicts:
        return True
    if type(scope) is not dict or not _all_strings(scope):
        return False
    reach.dicts[id(scope)] = scope
    return True


def _plain_code(code: CodeType) -> bool:
    """Whether the parts of *code* that running it consults are of the exact
    types the module's text lists, in *code* and in the code objects nested
    in it."""
    # Read once per code object and kept, so with no limit on their number;
    # each container once, so one that is held many times is no more work.
    stack: list[Any] = [code]
    seen: set[int] = set()
    while stack:
        value = stack.pop()
        cls = type(value)
        if type(cls) is not type:
            return False
        if cls in _CONSTANTS:
            continue
        if id(value) in seen:
            continue
        seen.add(id(value))
        if cls is tuple or cls is frozenset:
            stack.extend(value)
        elif cls is slice:
            stack.extend((value.start, value.stop, value.step))
        elif cls is types.CodeType:
            consts, names = value.co_consts, value.co_names
            if type(consts) is not tuple or type(names) is not tuple or not _all_strings(names):
                return False
            if type(value.co_exceptiontable) is not bytes:
                return False
            stack.extend(consts)
        else:
            return False
    return True


def _is_data(value: Any, reach: _Reach) -> bool:
    """Whether *value* is a value (see the module's text) or a list, dict or
    set of values, which is noted in *reach*. A container that holds itself
    is read once; one with more than ``_ITEM_LIMIT`` items is not known."""
    stack = [value]
    while stack:
        value = stack.pop()
        cls = type(value)
        if type(cls) is not type:
            # A metaclass of its own could answer the lookups below.
            return False
        if cls in _VALUES:
            continue
        if cls in _CONTAINERS:
            if id(value) in reach.containers:
                continue
            reach.containers[id(value)] = value
            reach.existing = True
        elif cls is not tuple and cls is not frozenset:
            return False
        reach.items += len(value)
        if reach.items > _ITEM_LIMIT:
            return False
        if cls is dict:
            stack.extend(value.keys())
            stack.extend(value.values())
        else:
            stack.extend(value)
    return True


def _may_hold(value: Any, reach: _Reach) -> bool:
    """Whether a helper may hold *value* in a default, a cell or a global
    name. A Python function is queued in *reach* to be read like the helper."""
    cls = type(value)
    if type(cls) is not type:
        return False
    if cls in _VALUES:
        return True
    if cls is types.FunctionType:
        reach.todo.append(value)
        return True
    if cls is types.BuiltinFunctionType or cls is type:
        return value in _CALLS
    return _is_data(value, reach)


def _summarize(
    code: CodeType,
) -> tuple[bool, tuple[tuple[str, str | None], ...]] | None:
    """What *code* says: None if a part of it is not of the types the
    module's text lists, if an instruction that a call can reach is not in
    ``_KNOWN``, if an attribute is not in ``_ATTRIBUTES``, or if the code
    is a generator's or a coroutine's. Else
    ``(stores, names)``: whether an instruction can change an object or
    reads an attribute of one, and each global name read, with the
    attribute read from it right away (``math.cos``), if any."""
    if code.co_flags & _CO_NOT_A_PLAIN_CALL or not _plain_code(code):
        return None
    instrs = decode(code).instrs
    n = len(instrs)
    targets: set[int] = set()
    for op, arg in instrs:
        if op == FOR_ITER:
            targets.add(arg[0])
        elif op == JUMP or op in _CONDITIONAL_JUMPS:
            targets.add(arg)
    stores = False
    names: dict[tuple[str, str | None], None] = {}
    reached = bytearray(n)
    todo = [0]
    while todo:
        i = todo.pop()
        while i < n and not reached[i]:
            reached[i] = 1
            op, arg = instrs[i]
            if op not in _KNOWN:
                return None
            if op == RETURN or op == RAISE:
                break
            if op == JUMP:
                i = arg
                continue
            if op == FOR_ITER:
                todo.append(arg[0])
            elif op in _CONDITIONAL_JUMPS:
                todo.append(arg)
            elif op == STORE_SUBSCR or op == DELETE_SUBSCR:
                stores = True
            elif op == BINARY:
                if arg in _IN_PLACE_OPS:
                    stores = True
            elif op == LOAD_ATTR:
                if arg not in _ATTRIBUTES:
                    return None
                stores = True
            elif op == LOAD_GLOBAL:
                # The attribute read from a module comes right after its
                # name, and only that name's value reaches it.
                member = None
                after = i + 1
                if after < n and instrs[after][0] == LOAD_ATTR and after not in targets:
                    member = instrs[after][1]
                    reached[after] = 1
                    i = after
                names[arg, member] = None
            i += 1
    return stores, tuple(names)


_SUMMARIES = {}


def _summary(code: CodeType) -> tuple[bool, tuple[tuple[str, str | None], ...]] | None:
    """``_summarize(code)``, kept per code object: a code object's
    instructions never change, so neither does what they say. A hit is
    checked by identity, as in ``decode``."""
    hit = _SUMMARIES.get(id(code))
    if hit is not None and hit[0] is code:
        return hit[1]
    summary = _summarize(code)
    if len(_SUMMARIES) >= _SUMMARY_LIMIT:
        _SUMMARIES.clear()
    _SUMMARIES[id(code)] = (code, summary)
    return summary


def _reads_only(fn: types.FunctionType, reach: _Reach) -> bool:
    """Whether *fn*, and each function it and they hold, holds only what a
    helper may hold and has only the instructions a helper may have. Each
    function object is read once: two closures of one code object are two
    functions, with their own cells."""
    reach.todo.append(fn)
    while reach.todo:
        helper: Any = reach.todo.pop()
        if id(helper) in reach.functions:
            continue
        reach.functions[id(helper)] = helper
        attributes = helper.__dict__
        if len(reach.functions) > _HELPER_LIMIT or type(attributes) is not dict or attributes:
            return False
        scope = helper.__globals__
        builtin_names = helper.__builtins__
        defaults = helper.__defaults__
        kwdefaults = helper.__kwdefaults__
        closure = helper.__closure__
        if not _names(scope, reach):
            return False
        if defaults is not None and type(defaults) is not tuple:
            return False
        if kwdefaults is not None and not _names(kwdefaults, reach):
            return False
        if closure is not None and type(closure) is not tuple:
            return False
        summary = _summary(helper.__code__)
        if summary is None:
            return False
        stores, names = summary
        if stores:
            reach.stores = True
        held = [*(defaults or ()), *(kwdefaults or {}).values()]
        for cell in closure or ():
            # A function is only ever made with cells in its closure.
            try:
                held.append(cell.cell_contents)
            except ValueError:  # a cell not yet filled
                return False
        for value in held:
            if not _may_hold(value, reach):
                return False
        for name, member in names:
            value = scope.get(name, _MISSING)
            if value is _MISSING:
                # Only now does the interpreter look among the builtins.
                if not _names(builtin_names, reach):
                    return False
                value = builtin_names.get(name, _MISSING)
                if value is _MISSING:
                    return False
            if type(value) is types.ModuleType:
                # math.pi, cmath.exp: the member itself, if the module
                # still has it under that name.
                known = _MODULES.get(id(value))
                if known is None or known[0] is not value or member is None:
                    return False
                members = vars(value)
                expected = known[1].get(member, _MISSING)
                if expected is _MISSING or not _names(members, reach):
                    return False
                if members.get(member, _MISSING) is not expected:
                    return False
                continue
            if member is not None:
                # An attribute of an object, whose methods may change it.
                if member not in _ATTRIBUTES:
                    return False
                reach.stores = True
            if not _may_hold(value, reach):
                return False
    return True


def changes_nothing(fn: Any, args: list[Any], kwargs: dict[str, Any] | None) -> bool:
    """Whether a call ``fn(*args, **kwargs)`` of a Python function is known
    to change no state that existed before it and to return the same value
    each time, so that a rolled body may make it. The module's text says
    what is known. The code is read, not run.

    Always answers: what the check cannot read, it does not know, and no
    object it is given runs code of its own."""
    try:
        reach = _Reach()
        if type(args) is not list:
            return False
        for value in args:
            if not _is_data(value, reach):
                return False
        if kwargs is not None:
            if type(kwargs) is not dict or not _all_strings(kwargs):
                return False
            for value in kwargs.values():
                if not _is_data(value, reach):
                    return False
        return (
            type(fn) is types.FunctionType
            and _reads_only(fn, reach)
            and not (reach.existing and reach.stores)
        )
    except Exception:
        # Whatever could not be read is not known.
        return False
