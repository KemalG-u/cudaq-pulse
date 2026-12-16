# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Bitwise operations, shifts and membership tests of numbers that
measurement results chose, and the error for a division by zero in one.

Such a number is a choice between values, one for each combination of the
outcomes it depends on, so each operation here is Python's own on every
value: on ints and bools, and what Python refuses for one outcome is
refused for the kernel. The tracer imports this module when a trace first
makes a choice.
"""

from __future__ import annotations

import operator
from typing import Any

from .._errors import PulseError, _hide
from ._conditions import (
    _MAX_MEMBERS,
    _text,
    bit_logic,
    contains,
    not_a_number,
    note_builder,
)
from ._emitter import (
    _Choice,
    _choice_map,
    _choices_in,
    _find_choice,
    _in_arm,
    _map_choices,
    _NotMeasurement,
)
from ._kept import _bools, answer_condition, tree_bit
from ._settled import reduced, watch_entering
from .ir_builder import CompilationError, IRValue, UndecidableComparison

# pytest leaves this module's lines out of a PulseError's traceback.
__tracebackhide__ = _hide

# ── An if on a number several results chose ──────────────────────────
#
# The truth of the test is a tree of results: each node a result, each leaf
# True or False. The if is traced as an if on the first result whose two
# arms run the same conditional jump again, on what is left of the tree
# where that result is set and where it is not; a leaf is a jump Python
# takes or does not. So the arms of the if in the kernel are traced once
# for each leaf, as the nested ifs on the results would trace them, and
# everything an if on a result does (the values its arms choose, the lines
# they change) is what the tracer does for any if.


def number_test(choice: _Choice, decided: Any, emitter: Any, frame: Any) -> Any:
    """What the conditional jump the tracer's loop is at (*frame*) branches
    on for the number *choice*, where *decided* is its truth per outcome of
    the results that chose it: a bool, a result or ``not`` of one, as for
    any choice; where conditions on answers alone chose it and its truth
    is an answer's, the condition on answers it is."""
    if not _bools(decided):
        return answer_condition(choice, decided)
    builder = emitter.b
    # A number is tested on its results themselves: in a loop traced as one
    # body one that enters on a name the body rebinds would stand for each
    # round's value.
    watch_entering(builder, emitter._lines)
    # Inside an arm of an if the results the ifs around it tested are known:
    # they are not tested again.
    left = reduced(decided, builder) if getattr(builder, "_regions", True) else decided
    if left is decided:
        if decided.then.__class__ is bool and decided.other.__class__ is bool:
            return decided.cond if decided.then else _NotMeasurement(decided.cond)
    else:
        decided = left
        if decided.__class__ is bool:
            return decided
    # Only the results the truth depends on are tested. The if tests one,
    # and its arms the others, each arm knowing the results on the way to it.
    decided = deciding_tests(decided)
    if decided.__class__ is bool:
        return decided
    if decided.cond.vtype != "measurement":
        # A number the condition on an answer chose: tested as one i1, as a
        # condition kept in a value is.
        if decided.then.__class__ is bool and decided.other.__class__ is bool:
            return decided.cond if decided.then else _NotMeasurement(decided.cond)
        note_builder(builder)
        return tree_bit(decided, decided)
    return split(decided, frame)


def deciding_tests(decided: _Choice) -> Any:
    """*decided*, the truth of a number per outcome of the measurements
    that chose it, without the tests it does not depend on: a test whose
    two outcomes leave the same truth for every outcome of the others gives
    way to what they leave. ``lo + hi >= 2`` of a bit worth 1 and a bit
    worth 2 tests the second alone. Each test is of a measurement no test
    around it is of, so what is left is a bool or tests each measurement
    the truth depends on, once on the way to each outcome."""
    made: dict[tuple[int, int, int], Any] = {}

    def needed(value: Any) -> Any:
        if value.__class__ is bool:
            return value
        then, other = needed(value.then), needed(value.other)
        if then is other:
            return then
        # Equal tests are one object, so `is` above compares whole tests.
        key = (value.cond.vid, id(then), id(other))
        found = made.get(key)
        if found is None:
            if then is value.then and other is value.other:
                found = value
            else:
                found = _Choice(value.cond, then, other, value.name, value.line, value.scope)
            made[key] = found
        return found

    return needed(decided)


class _Split:
    """An if on the result *cond* whose arms test *decided* again."""

    __slots__ = ("emitter", "index", "decided", "cond", "set_start", "arms", "cls")
    emitter: Any
    index: int
    decided: _Choice
    cond: IRValue
    set_start: int
    arms: int
    cls: type


def split(decided: _Choice, frame: Any) -> Any:
    """What the conditional jump the tracer's loop is at (*frame*) branches
    on for *decided*, the truth of a number per outcome of two results or
    more: its first result, or ``not`` of it."""
    from . import _bytecode_normalize as bc

    scope = frame.f_locals
    emitter, prog, index = scope["self"], scope["prog"], scope["pc"] - 1
    target = prog.instrs[index][1]
    held, other = (target, index + 1) if scope["op"] is bc.JUMP_IF_TRUE else (index + 1, target)
    join = bc.join_point(prog, index)

    def empty(start: int) -> bool:
        return start == join or prog.instrs[start] == (bc.JUMP, join)

    # The tracer does not trace an else arm that runs nothing. Both arms of
    # this if run the jump again, so the else arm is given the side of the
    # kernel's if that runs something.
    cond = decided.cond
    branch: Any
    if not empty(other):
        branch, set_start = cond, held
    elif not empty(held):
        branch, set_start = _NotMeasurement(cond), other
    else:
        return False  # neither side runs anything
    entry = _Split()
    entry.emitter, entry.index, entry.decided, entry.cond = emitter, index, decided, cond
    entry.set_start, entry.arms, entry.cls = set_start, 0, emitter.__class__
    builder = emitter.b
    try:
        builder._splits.append(entry)
    except AttributeError:
        builder._splits = [entry]
    emitter.__class__ = _splitting(entry.cls)
    return branch


_SPLITTING: dict[type, type] = {}


def _splitting(cls: type) -> type:
    """*cls*, a tracer's class, with ``_trace_arm`` tracing the arms of a
    ``_Split``: the tracer is of this class from the moment the split is
    made to the start of each arm, and of *cls* at any other time."""
    made = _SPLITTING.get(cls)
    if made is None:
        made = _SPLITTING[cls] = type(cls.__name__, (cls,), {"__slots__": (), "_trace_arm": _arm})
    return made


def _arm(self: Any, view: Any, branch: int, join: int, start: int, snapshot: Any) -> Any:
    builder = self.b
    splits = builder._splits
    entry = splits[-1] if splits else None
    if entry is None or entry.emitter is not self or entry.index != branch:
        # A split whose if a failed trace left behind.
        self.__class__ = type(self).__mro__[1]
        splits.clear()
        return self._trace_arm(view, branch, join, start, snapshot)
    self.__class__ = entry.cls
    taken = start == entry.set_start
    self.stack.append(_in_arm(entry.decided, entry.cond, taken))
    entry.arms += 1
    try:
        # The arm starts at the jump, which takes what is left of the test.
        result = self._trace_arm(view, branch, join, branch, snapshot)
    except BaseException:
        del splits[splits.index(entry) :]
        raise
    if entry.arms == 1:
        self.__class__ = _splitting(entry.cls)
    else:
        splits.pop()
    return result


def chosen_number(value: Any) -> bool:
    """Whether *value* is a number measurement results chose: a choice that
    is not a condition kept in a value."""
    return value.__class__ is _Choice and value.vtype != "condition"


def _bit_values(symbol: str, fn: Any) -> Any:
    """``&``, ``|``, ``^``, ``<<``, ``>>`` or ``~`` of the values numbers
    that measurement results chose take, as Python computes it on ints and
    bools; what Python refuses (a float, a negative shift count) raises, and
    so does ``~`` of a bool, which Python is removing."""

    def apply(*values: Any) -> Any:
        try:
            return fn(*values)
        except (TypeError, ValueError, OverflowError) as error:
            shown = [_value_text(v) for v in values]
            text = f"{symbol}{shown[0]}" if len(shown) == 1 else f"{shown[0]} {symbol} {shown[1]}"
            if symbol == "~" and values[0].__class__ is bool:
                why = "`~` of a bool is its int's, which Python is removing; write `not`"
            elif error.__class__ is TypeError:
                why = f"`{symbol}` takes ints and bools"
            elif error.__class__ is ValueError:
                why = "a shift count is not negative"
            else:
                why = "the shift count is too large"
            raise CompilationError(
                f"cannot trace {text}, a value of a number that measurement results chose: {why}",
                code="runtime_value",
            ) from None

    return apply


# An integer `**` or `<<` computes has at most this many bits. Python
# computes one of any size, given the time: a kernel that asks for one far
# past any pulse parameter (``9 ** 9 ** 9``) would never finish tracing.
# The bound is on the result's own length, told before it is computed
# wherever the operands tell it.
MAX_BITS = 1 << 22


def _too_large(what: str) -> CompilationError:
    return CompilationError(
        f"cannot trace {what}, a value of a number that measurement results chose: the "
        f"result would be an integer of more than {MAX_BITS:,} bits",
        code="limit_exceeded",
    )


def power(base: Any, exponent: Any, *modulus: Any) -> Any:
    """``base ** exponent`` (``pow()`` with *modulus*), refusing an integer
    result of more than ``MAX_BITS`` bits.

    A base of n bits is at least ``2 ** (n - 1)`` and less than ``2 ** n``:
    its power has more than ``(n - 1) * exponent`` bits and at most ``n *
    exponent``. Between the two the result, of less than twice the bound,
    is computed and its length looked at."""
    if not modulus and isinstance(base, int) and isinstance(exponent, int) and exponent > 1:
        bits = base.bit_length()
        if bits * exponent > MAX_BITS:
            if (bits - 1) * exponent >= MAX_BITS:
                raise _too_large(f"{base} ** {exponent}")
            result = base**exponent
            if result.bit_length() > MAX_BITS:
                raise _too_large(f"{base} ** {exponent}")
            return result
    return pow(base, exponent, *modulus)


def _shift_left(value: Any, count: Any) -> Any:
    if (
        isinstance(value, int)
        and isinstance(count, int)
        and value
        and value.bit_length() + count > MAX_BITS
    ):
        raise _too_large(f"{value} << {count}")
    return value << count


def _invert(value: Any) -> Any:
    if value.__class__ is bool:
        raise TypeError
    return ~value


def _value_text(value: Any) -> str:
    if value.__class__ is IRValue and value.vtype != "measurement":
        return f"a pulse {value.vtype}"
    return _text(value)


_BIT_VALUES = {
    "&": _bit_values("&", operator.and_),
    "|": _bit_values("|", operator.or_),
    "^": _bit_values("^", operator.xor),
    "<<": _bit_values("<<", _shift_left),
    ">>": _bit_values(">>", operator.rshift),
    "~": _bit_values("~", _invert),
}


# ``&``, ``|`` and ``^`` of a number the results chose are Python's on each
# value it takes; of conditions alone, the conditions' (``bit_logic``).
def _bitwise(symbol: str) -> tuple[Any, Any]:
    values = _BIT_VALUES[symbol]

    def forward(self: _Choice, other: Any) -> Any:
        if chosen_number(self) or chosen_number(other):
            return _choice_map(values, self, other)
        return bit_logic(symbol, self, other)

    def reflected(self: _Choice, other: Any) -> Any:
        if chosen_number(self) or chosen_number(other):
            return _choice_map(values, other, self)
        # On bools the three commute: as before, the choice is named first.
        return bit_logic(symbol, self, other)

    return forward, reflected


# A shift, likewise; a condition is not a number to shift, or to shift by.
def _shift(symbol: str, name: str) -> tuple[Any, Any]:
    values = _BIT_VALUES[symbol]

    def forward(self: _Choice, other: Any) -> Any:
        if self.vtype == "condition" and not chosen_number(other):
            not_a_number(self, name)
        return _choice_map(values, self, other)

    def reflected(self: _Choice, other: Any) -> Any:
        if self.vtype == "condition" and not chosen_number(other):
            not_a_number(self, name)
        return _choice_map(values, other, self)

    return forward, reflected


def _inverted(self: _Choice) -> Any:
    if self.vtype == "condition":
        not_a_number(self, "invert")
    return _choice_map(_BIT_VALUES["~"], self)


def _no_hash(self: _Choice) -> int:
    import sys

    # The tracer looks a called value up among the pulse functions.
    asked: Any = sys._getframe(1)
    if asked.f_code.co_name != "_dispatch_call" and asked.f_back is not None:
        asked = asked.f_back  # (through the stand-in for the hash)
    if asked.f_code.co_name == "_dispatch_call" and asked.f_locals.get("callable_val") is self:
        raise CompilationError(
            f"cannot call {self!r}: it is known only when the program runs, and it is a "
            "value, not a function; a kernel calls pulse ops, other kernels, Python "
            "functions and methods, and classical functions' .submit()",
            code="unsupported_construct",
        )
    raise CompilationError(
        f"{self!r} is known only when the program runs, so it has no hash: a set or a "
        "dict can neither hold it nor look it up; use a tuple or a list",
        code="runtime_value",
    )


def _no_text(self: _Choice, *spec: Any) -> str:
    raise CompilationError(
        f"{self!r} is known only when the program runs, so it has no text while the "
        "kernel traces: an f-string, `%s` or print() of it would show none of its "
        "values; str() or format() of it is the text of each value",
        code="runtime_value",
    )


def _plain(self: _Choice) -> str:
    if self.vtype == "condition":
        return f"a condition on measurement results kept at line {self.line}"
    return self.origin


# The values whose attributes and methods a choice has.
_PLAIN = (int, float, bool, complex, str, tuple)


class _NoAttributeError(CompilationError, AttributeError):
    """A value measurement results chose has no such attribute."""


def no_attribute(choice: _Choice, name: str) -> CompilationError:
    """The error for an attribute or method *name* that not every value
    *choice* takes has."""
    return CompilationError(
        f"{_plain(choice)} has no attribute {name!r}: it has the attributes and methods "
        "that each value it takes has",
        code="unknown_attribute",
    )


class _Method:
    """A method of the values a choice takes, called on each of them."""

    __slots__ = ("choice", "name")

    def __init__(self, choice: _Choice, name: str) -> None:
        self.choice, self.name = choice, name

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        name, keys = self.name, list(kwargs)

        def call(value: Any, *values: Any) -> Any:
            positional = values[: len(args)]
            return getattr(value, name)(
                *positional, **dict(zip(keys, values[len(args) :], strict=True))
            )

        return _choice_map(call, self.choice, *args, *kwargs.values())


# An attribute of a number the results chose is the attribute of each value
# it takes; a method, one that is called on each. The tracer's own names
# (all with a leading underscore) and the slots it fills later are not
# attributes of the values.
def _attribute(self: _Choice, name: str) -> Any:
    if name.startswith("_") or name in _Choice.__slots__ or self.vtype == "condition":
        raise AttributeError(name)
    if not all(leaf.__class__ in _PLAIN for leaf in _leaves(self)):
        raise AttributeError(name)
    try:
        found = _choice_map(lambda value: getattr(value, name), self)
    except AttributeError:
        raise _NoAttributeError(str(no_attribute(self, name)), code="unknown_attribute") from None
    if any(callable(leaf) for leaf in _leaves(found)):
        return _Method(self, name)
    return found


def _leaves(value: Any) -> Any:
    if value.__class__ is _Choice:
        yield from _leaves(value.then)
        yield from _leaves(value.other)
    else:
        yield value


def _item(self: _Choice, key: Any) -> Any:
    if self.vtype == "condition":
        not_a_number(self, "[]")
    return _choice_map(operator.getitem, self, key)


def add_operators() -> None:
    """Give choices what a trace with a choice needs of them: the bitwise
    operators and shifts; attributes, methods and items of their values; a
    text for messages that names no class of the tracer; and no hash and no
    text of their own, which Python would take for those of a value."""
    from . import _emitter

    cls: Any = _Choice
    cls.__and__, cls.__rand__ = _bitwise("&")
    cls.__or__, cls.__ror__ = _bitwise("|")
    cls.__xor__, cls.__rxor__ = _bitwise("^")
    cls.__lshift__, cls.__rlshift__ = _shift("<<", "lshift")
    cls.__rshift__, cls.__rrshift__ = _shift(">>", "rshift")
    cls.__invert__ = _inverted
    cls.__getattr__ = _attribute
    cls.__getitem__ = _item
    cls.__hash__ = _no_hash
    cls.__str__ = cls.__format__ = _no_text
    cls.__repr__ = _plain
    # What Python's own errors call it ("unsupported operand type(s) for @:
    # ... and 'int'"), in place of the tracer's name of the class.
    cls.__name__ = "value chosen by measurement results"
    _emitter._CHOICE_OPS["pow"] = power


def refused_call(fn: Any, args: Any) -> None:
    """Raise for a class called on a value measurement results chose that
    is not one of int, float, bool, complex and str, where the call would
    give an answer about the tracer's value and not about the values it
    takes: ``type()``."""
    if fn is type and len(args) == 1:
        raise CompilationError(
            f"cannot trace type() of {args[0]!r}: it is known only when the program runs, "
            "and it may be an int for one outcome and a float for another; use "
            "isinstance(), which is tested for each value",
            code="runtime_value",
        )


def number_method(fn: Any) -> bool:
    """Whether *fn* is a method of int, float or bool taken from the class
    (``int.__add__``), which applies to each value a choice takes."""
    return getattr(fn, "__objclass__", None) in (int, float, bool)


# One operation on choices is evaluated at most this many times: once for
# each combination of the values two choices of 64 values take.
MAX_EVALUATIONS = 64 * 64


def map_many(fn: Any, args: tuple[Any, ...], choices: list[_Choice], scope: tuple[int, ...]) -> Any:
    """``_choice_map`` of *fn* over *args* that hold the *choices*, more
    than one or one inside an operand; *scope* is the innermost of the
    regions they were made in.

    An operation is evaluated for each combination of the values its
    operands take: of two choices, 64 values with 64 at most. Where the
    choices are not the first operand, the last, or both, there may be more
    of them, or some held inside an operand: each is checked to be used
    where its if is, and the evaluations are counted."""
    if len(choices) > 1:
        # Each is used where its if is: in the innermost of their regions.
        for c in choices:
            if c.scope != scope[: len(c.scope)]:
                raise CompilationError(
                    f"{c.origin} is used outside the loop or branch that if is in; use it there",
                    code="runtime_value",
                )
    first = choices[0]
    run = fn
    if first is not args[0]:
        if first is not args[-1] or len(choices) > 1:
            run, scope = held(fn, args, first)
    elif len(choices) > 1 and (len(choices) > 2 or choices[1] is not args[-1]):
        run, scope = held(fn, args, first)
    try:
        return _map_choices(run, args, first, scope)
    except ArithmeticError as error:
        raise outcome_error(fn, args, error) from None


def held(fn: Any, args: tuple[Any, ...], like: _Choice) -> tuple[Any, tuple[int, ...]]:
    """For an operation *fn* on *args* that hold more choices than two, or
    hold some inside a tuple, a list or an expression: *fn* counting its
    evaluations (it raises past ``MAX_EVALUATIONS``), and the innermost of
    the regions the choices were made in, each of them checked to be
    usable there."""
    choices = [choice for value in args for choice in _choices_in(value)]
    scope = max((choice.scope for choice in choices), key=len)
    for choice in choices:
        check_scope(choice, scope)
    left = MAX_EVALUATIONS

    def evaluate(*values: Any) -> Any:
        nonlocal left
        left -= 1
        if left < 0:
            raise CompilationError(
                f"an operation on {like.origin} would be evaluated for more than "
                f"{MAX_EVALUATIONS} combinations of the values its operands take, one for "
                "each combination of measurement outcomes they depend on; use the values "
                "inside the arms of the ifs instead",
                code="limit_exceeded",
            )
        return fn(*values)

    return evaluate, scope


def check_scope(choice: _Choice, scope: tuple[int, ...]) -> None:
    """Raise unless *choice* was made in a region around the region *scope*
    names, or in that region."""
    if choice.scope != scope[: len(choice.scope)]:
        raise CompilationError(
            f"{choice.origin} is used outside the loop or branch that if is in; use it there",
            code="runtime_value",
        )


def outside(value: Any, scope: tuple[int, ...]) -> Any:
    """*value*, which both arms of an if in the region *scope* names leave:
    a choice made inside an arm (its results were measured before the if)
    as one made where the if is, so that it is used there."""
    if value.__class__ is _Choice and value.scope != scope and scope == value.scope[: len(scope)]:
        chosen = _Choice(value.cond, value.then, value.other, value.name, value.line, scope)
        chosen.vtype = value.vtype
        return chosen
    return value


def check_arm_values(a: Any, b: Any, scope: tuple[int, ...]) -> None:
    """Raise if a value an arm of an if leaves, the if being in the region
    *scope* names, is a choice made in a loop or branch that is neither
    around the if nor inside it."""
    for value in (a, b):
        if value.__class__ is _Choice:
            made = value.scope
            if made != scope[: len(made)] and scope != made[: len(scope)]:
                check_scope(value, scope)


def member(left: Any, right: Any, error: CompilationError) -> Any:
    """``left in right`` for a tuple, list or range *right* and a *left*
    that is not an answer, where comparing *left* with the items raised
    *error*. Where a choice is *left* or among the items: Python's ``in``
    for each value it takes. Else, as for an answer, an ``or`` of the
    comparisons with the items."""
    if _find_choice(left) is not None or (
        right.__class__ is not range and _find_choice(right) is not None
    ):
        return _choice_map(_member, left, right)
    if len(right) > _MAX_MEMBERS:
        raise CompilationError(
            f"cannot trace {left!r} in a {right.__class__.__name__} of {len(right)}: it is "
            "known only when the program runs, and `in` would compare it with each of more "
            f"than {_MAX_MEMBERS} items; compare it with <, <= and == instead",
            code="runtime_value",
        ) from error
    found: Any = False
    for item in right:
        if item is left:
            return True
        term = left == item
        if term.__class__ is bool:
            if term:
                return True
            continue
        found = term if found is False else UndecidableComparison(found, "or", term)
    return found


def _member(value: Any, items: Any) -> Any:
    try:
        return value in items
    except CompilationError as error:
        return contains(value, items, error)


def operand_error(
    error: TypeError, symbol: str, operands: tuple[Any, Any] | None
) -> CompilationError | None:
    """The error for an operator Python has no meaning of for a value that
    measurement results chose (*error*, with the *operands* of a binary
    one); None for any other operand."""
    if operands is None:
        if _Choice.__name__ not in str(error):
            return None
    elif _find_choice(operands[0]) is None and _find_choice(operands[1]) is None:
        return None
    return CompilationError(
        f"cannot trace `{symbol}` of a value that measurement results chose: it takes part "
        "in arithmetic, comparisons, bitwise operations, shifts and `in`",
        code="runtime_value",
    )


def outcome_error(fn: Any, args: tuple[Any, ...], error: Exception) -> Exception:
    """The error for *fn* of *args*, numbers that measurement results chose,
    which raised *error* (a division by zero, an overflow, a value out of a
    function's domain) for some outcomes: it names the first of them by the
    readouts, numbered as the program numbers them."""
    if isinstance(error, PulseError):
        return error
    tested: dict[int, Any] = {}

    def note(value: Any) -> None:
        for choice in _choices_in(value):
            tested[choice.cond.vid] = choice.cond
            note(choice.then)
            note(choice.other)

    for value in args:
        note(value)
    names = _readout_names(tested)

    def first(values: tuple[Any, ...], path: list[tuple[int, str]]) -> Any:
        choice = next((c for c in map(_find_choice, values) if c is not None), None)
        if choice is None:
            try:
                fn(*values)
            except (ArithmeticError, ValueError):
                return path
            return None
        cond = choice.cond
        for taken in (True, False):
            step = (cond.vid, names[cond.vid][taken])
            found = first(tuple(_in_arm(v, cond, taken) for v in values), [*path, step])
            if found is not None:
                return found
        return None

    path = first(args, []) or []
    where = f" where {' and '.join(text for _, text in sorted(path))}" if path else ""
    if "readout " in where:
        numbered = " (readouts are numbered from 0 in the order the kernel makes them)"
    elif where:
        numbered = " (the results and conditions it depends on, in program order)"
    else:
        numbered = ""
    # An OverflowError of the C library says (34, 'Numerical result out of range').
    what = error.args[-1] if error.args else type(error).__name__
    return CompilationError(
        f"{what} in a number that measurement results chose{where}{numbered}; the number "
        "is computed for every outcome, also for one that no if uses it for",
        code="python_error",
        fix="choose a value that has a result for that outcome, or compute it inside the "
        "arms of an if on the results",
    )


def _readout_names(tested: dict[int, Any]) -> dict[int, tuple[str, str]]:
    """For each result or condition in *tested*, what to call it where it
    does not hold and where it does: a readout by the number the program
    gives it; if one of them was made in a loop or branch, which has none,
    each by its place among those the number depends on."""
    import sys

    from ._emitter import PulseIREmitter

    numbers: dict[int, int] = {}
    frame: Any = sys._getframe(1)
    loop = PulseIREmitter._loop.__code__
    while frame is not None:
        if frame.f_code is loop:
            numbers = getattr(frame.f_locals["self"].b, "readouts", None) or {}
            break
        frame = frame.f_back
    results = [vid for vid in sorted(tested) if tested[vid].vtype == "measurement"]
    numbered = all(vid in numbers for vid in results)
    names = {}
    for place, vid in enumerate(sorted(tested), 1):
        if tested[vid].vtype != "measurement":
            names[vid] = (f"condition {place} does not hold", f"condition {place} holds")
        elif numbered:
            n = numbers[vid]
            names[vid] = (
                f"the result of readout {n} is not set",
                f"the result of readout {n} is set",
            )
        else:
            names[vid] = (f"result {place} is not set", f"result {place} is set")
    return names
