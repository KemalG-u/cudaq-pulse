# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What a function returns when the arms of a measurement-conditioned if
that end it return values of their own, loaded the first time such an arm
returns one.

Each arm's value is kept as the arm's value of one name, ``RETURNED``, a
keyword, which no name of Python's can be: the if chooses between the
values as it does for any name its arms set differently (``n = 0`` in one
arm and ``n = 1`` in the other give the number the measurement chose), and
the function returns what it chose, once, from its last instruction. The
kernel is traced as the one that sets a name in each arm and returns it
after the if.
"""

from __future__ import annotations

from typing import Any

from .._errors import _hide
from . import _bytecode_normalize as bc
from ._emitter import _Choice
from ._return_join import _BREAK, _LOOP, returns_apart, returns_of
from .ir_builder import CompilationError, IRValue

# pytest leaves this module's lines out of a PulseError's traceback.
__tracebackhide__ = _hide

RETURNED = "return"


class _Returned(str):
    """The name, once the function returns it, of a value the arms chose
    for ``RETURNED``: an error that quotes the name of a value (``repr``)
    says "what pick() returns", the call the author wrote."""

    __slots__ = ()

    def __repr__(self) -> str:
        return f"what {self} returns"


def arm_returned(emitter: Any, view: bc.DecodedCode, branch: int, value: Any) -> None:
    """Keep *value*, which an arm of the if at ``view.instrs[branch]``
    returned, as the arm's value of ``RETURNED``; or refuse the if when the
    arms can reach a return inside a for loop, or the return after a loop
    by a ``break``."""
    found = returns_of(getattr(view, "base", view)).forms(branch)
    if any(kind == _LOOP or kind == _BREAK for kind, _, _ in found):
        raise returns_apart(view, branch)
    emitter.locals[RETURNED] = value


def returned(
    emitter: Any,
    prog: bc.DecodedCode,
    branch: int,
    then_locals: dict[str, Any],
    else_locals: dict[str, Any],
    cond: Any,
) -> int:
    """Where the function goes on after the if at *branch*, on *cond*,
    whose arms end it and of which one returned a value: its last
    instruction, a return, with the value the arms chose on the stack."""
    if RETURNED not in emitter.locals:
        # One arm returned a value and the other none.
        raise returns_apart(prog, branch, none=True)
    value = emitter.locals.pop(RETURNED)
    called = f"{getattr(prog, 'base', prog).code.co_name}()"
    if value.__class__ is _Choice and value.name == RETURNED:
        # Errors name the value by the call that returns it.
        _name(value, _Returned(called))
    elif (
        value.__class__ is IRValue
        and value.vtype == "measurement"
        and not emitter._depth
        and _readouts(emitter, then_locals.get(RETURNED), else_locals.get(RETURNED))
    ):
        raise _two_measurements(emitter, prog, branch, called, then_locals, else_locals, cond)
    emitter.stack.append(value)
    return len(prog.instrs) - 1


def _name(choice: Any, called: _Returned) -> None:
    """Name *choice*, and the choices of inner ifs it holds, which the
    arms returned, by *called*."""
    choice.name = called
    for arm in (choice.then, choice.other):
        if arm.__class__ is _Choice and arm.name == RETURNED:
            _name(arm, called)


def _readouts(emitter: Any, a: Any, b: Any) -> bool:
    """Whether *a* and *b* are two measurements a kernel can return, made
    at its top level: which one the arms returned is then the reason the
    kernel cannot return it."""
    readouts = getattr(emitter.b, "readouts", None)
    return (
        readouts is not None
        and a is not b
        and all(v.__class__ is IRValue and v.vid in readouts for v in (a, b))
    )


def _two_measurements(
    emitter: Any,
    prog: bc.DecodedCode,
    branch: int,
    called: str,
    then_locals: dict[str, Any],
    else_locals: dict[str, Any],
    cond: Any,
) -> CompilationError:
    """The error for a kernel whose arms return two measurements made at
    its top level, one each."""
    names = {id(v): name for name, v in emitter.locals.items() if v.__class__ is IRValue}
    a, b = then_locals[RETURNED], else_locals[RETURNED]
    said = [names.get(id(v)) for v in (cond, a, b)]
    if None in said:
        fix = "return the measurements and choose after the call"
    else:
        listed = ", ".join(dict.fromkeys(n for n in said if n))
        fix = f"return the measurements and choose after the call: `return {listed}`"
    return CompilationError(
        f"{called} returns the measurement the measurement-conditioned if at line "
        f"{prog.location(branch)[1]} chose: one arm returns one measurement and the other "
        "another; a call returns a measurement as the outcome of one readout made at the "
        "kernel's top level, and which readout this is is known only when the program runs",
        code="runtime_value",
        fix=fix,
    )
