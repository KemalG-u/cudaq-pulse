# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Kernels whose trace reads the timestep or the sample rate of a runtime
qudit's line, on a control system whose controllers differ in them.

A kernel with runtime qudits is traced once and placed by each call. On
controllers with different timesteps or sample rates a trace may ask for
what only the placement gives: ``round_duration`` on a runtime qudit's line,
the timestep a ``float`` wait length on it is checked against, the rate
``custom()`` is sampled at for it. The trace is made for a call, whose
qudits are known: the answer is that of the line of the qudit the call
binds (``_slot_line``, from the call ``_build_placed`` records), as the
kernel written for that qudit gets it, and the kernel is traced once, with
its own Python run once. A trace that has
asked serves the calls whose runtime qudits' lines have the same timesteps
and rates: from the first question on, the kernel's dispatchers keep one
specialization per distinct tuple of them (``_ByLines``).

A kernel whose trace never asks keeps its one specialization for every
call, and its dispatcher. Nothing here is imported on a control system
whose controllers move in one timestep at one rate.
"""

from __future__ import annotations

import threading
import weakref

# A private name of the standard library, which ABCMeta.__new__ calls: it
# gives a class made without ABCMeta.__new__ the ABC state of its own that
# a class statement gives it. tests/test_threads.py checks that it is there
# and does that on each supported CPython; if it is gone or changes, make
# the class of an ABC kernel class with ABCMeta.__new__ in _asking_class.
from abc import _abc_init  # type: ignore[attr-defined]
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from . import _clocks
from ._clocks import ClockPlan
from ._device import Qudit
from ._errors import CompilationError, InvalidTypeError, _hide
from ._programs import _structure
from .compiler import _DEFAULT_MACHINE
from .kernel._kernel import Kernel, _dispatchers, _static_key
from .kernel._placing import _Placing, _tracing

# pytest leaves this module's lines out of a PulseError's traceback.
__tracebackhide__ = _hide

if TYPE_CHECKING:
    from ._device import QuantumSystem
    from .kernel._kernel import _Entry

# What a line has of its controller: its timestep in program cycles and its
# samples per program cycle, as ``_clocks.sample_rate`` gives them.
_Line = tuple[int, "tuple[int, int] | None"]
# By carrier, its drive line's and its readout line's; None for a line no
# controller plays.
_Table = dict[int, tuple["_Line | None", "_Line | None"]]


@dataclass(frozen=True)
class _MixedPlan(ClockPlan):
    """The clock plan of controllers that move in different timesteps: the
    timestep of a runtime qudit's line is that of the qudit a call binds."""

    def grid_of(self, role: str, qudit: int) -> int:
        # The owners are those of several controllers: never None here.
        owner = self.owners.get((role, qudit))  # type: ignore[union-attr]
        if owner is None:
            return self._unowned(role, qudit)
        return self.controllers[owner].grid

    def _unowned(self, role: str, qudit: int) -> int:
        if qudit < 0:
            line = _slot_line(role, qudit)
            if line is not None:
                return line[0]
        # A line no controller plays, or a trace that is not a call's:
        # where every controller's timesteps meet.
        return self.lcm


def mixed(plan: ClockPlan) -> ClockPlan:
    """*plan* of a control system of several controllers, as a ``_MixedPlan``
    when their timesteps differ."""
    if plan.owners is None or len({c.grid for c in plan.controllers}) < 2:
        return plan
    return _MixedPlan(
        plan.program_ghz,
        plan.controllers,
        plan.reference_clock_ghz,
        plan.owners,
        plan.readout_latency_cycles,
    )


def _table(target: QuantumSystem, machine: Any) -> _Table | None:
    """By carrier, the lines of *machine*'s control system at *target*'s
    clock; ``None`` where its controllers move in one timestep at one rate,
    and for a program checked as one controller."""
    system = machine._system
    if system is None or machine.controller is not None:
        return None
    # Kept with the system's clock plans, under a key no clock is.
    key = ("lines", target.clock_ghz)
    try:
        found: _Table | None = system._plans[key]
    except KeyError:
        plan = system._clock_plan(target.clock_ghz)
        rates = [_clocks.sample_rate(c, target.clock_ghz) for c in system.controllers]
        steps = [1] * len(rates) if plan is None else [c.grid for c in plan.controllers]
        found = None
        if len(set(steps)) > 1 or len(set(rates)) > 1:
            found = {}
            for (role, carrier), owner in system._line_owners.items():
                drive, readout = found.get(carrier, (None, None))
                line = (steps[owner], rates[owner])
                found[carrier] = (line, readout) if role == "drive" else (drive, line)
        system._plans[key] = found
    return found


def _machine(target: QuantumSystem, options: Any) -> Any:
    machine = options.machine
    if machine is _DEFAULT_MACHINE and target.control_system is not None:
        # Compiled for no control system: the one of the qudits.
        return target.control_system._machine
    return machine


def _slot_line(role: str, qudit: int) -> _Line | None:
    """The line of *role* of the runtime qudit a trace knows as *qudit*
    (slot k traces as the qudit of index -1 - k), for the call the trace is
    made for, which ``_build_placed`` records; ``None`` when the trace is
    not a call's, or no controller plays that line. The kernel's
    dispatchers keep one specialization per distinct lines of its runtime
    qudits from here on.
    """
    record = _tracing.placed
    slot = -1 - qudit
    while record is not None:
        kernel, values, target, options, outer = record
        handles: list[Any] = []
        for i in kernel._slotted:
            value = values[i]
            if value.__class__ is Qudit:
                handles.append(value)
            else:
                handles.extend(value)
        if slot >= len(handles):
            return None
        index = handles[slot].index
        if index < 0:
            # A kernel traced inside another's trace, on that one's runtime
            # qudit: the call is the outer kernel's.
            slot = -1 - index
            record = outer
            continue
        table = _table(target, _machine(target, options))
        if table is None:
            return None
        _by_lines(kernel)
        lines = table.get(index)
        return None if lines is None else lines[0 if role == "drive" else 1]
    return None


def slot_rate(fname: str, qudit: int) -> tuple[int, int] | None:
    """The sample rate of the line a drive or readout (*fname*) of a runtime
    qudit plays on, for the call the trace is made for."""
    line = _slot_line(fname, qudit)
    if line is None:
        raise CompilationError(
            f"{fname}(): plays samples on a runtime qudit's line, and the control "
            "system's controllers play different sample rates, so the rate they "
            "need depends on the qudit a call binds; play them on a static qudit's "
            "line, or give the controllers one sample rate",
            code="control_system",
        )
    return line[1]


_switching = threading.Lock()


def _by_lines(kernel: Kernel[Any]) -> None:
    """Make *kernel*'s dispatchers, and those made for it later, keep a
    specialization per distinct lines of its runtime qudits, and the kernel
    look for one before it traces (``_AskingKernel``)."""
    if kernel._dispatcher_type is _ByLines:
        return
    with _switching:
        if kernel._dispatcher_type is _ByLines:
            return
        keyed: weakref.WeakSet[Any] | None
        # The kernel's class first, then its dispatchers: one listed after
        # the kernel has looked through them is found when it makes its
        # first key (``_lengths_read``).
        if kernel.__class__ is not Kernel:
            keyed = _asking_class(kernel)
            if keyed is None:
                return
        else:
            keyed = weakref.WeakSet()
            kernel._keyed_by_lines = keyed
            kernel.__class__ = _AskingKernel
        while True:
            try:
                dispatchers = list(_dispatchers)
                break
            except RuntimeError:
                # Another thread made a dispatcher meanwhile.
                continue
        for dispatcher in dispatchers:
            held = dispatcher.kernel
            if dispatcher.__class__ is _Placing and (
                held is kernel or getattr(held, "_kernel", None) is kernel
            ):
                dispatcher.__class__ = _ByLines
                keyed.add(dispatcher)
        kernel._dispatcher_type = _ByLines


def _late(kernel: Kernel[Any]) -> None:
    """Give the class ``_ByLines`` to the ``_Placing`` dispatchers *kernel*
    has: those made by threads that read its dispatcher type before its
    first question and listed after the kernel had looked through the
    dispatchers there were."""
    while True:
        try:
            dispatchers = list(_dispatchers)
            break
        except RuntimeError:
            # Another thread made a dispatcher meanwhile.
            continue
    for dispatcher in dispatchers:
        held = dispatcher.kernel
        if dispatcher.__class__ is _Placing and (
            held is kernel or getattr(held, "_kernel", None) is kernel
        ):
            dispatcher.__class__ = _ByLines
            kernel._keyed_by_lines.add(dispatcher)  # type: ignore[union-attr]


def _lengths_read(kernel: Kernel[Any]) -> tuple[int, ...]:
    """``kernel._shaped`` of a kernel whose dispatchers keep a
    specialization per distinct lines of its runtime qudits (a property of
    its class from its first question on).

    Only the key of a dispatcher that does not keep one reads it
    (``_Placing._key``; ``_ByLines._key`` reads the kernel's own entry).
    Such a dispatcher was made while the kernel was first asked, from the
    dispatcher type the kernel had before, and listed after the kernel had
    looked through its dispatchers: nothing else tells the kernel of it.
    It makes a key before it does anything else, and this read gives it
    the class ``_ByLines``, so the key it stores a traced program under
    holds the lines, as every other dispatcher's does. A program with one
    thread never gets here.
    """
    _late(kernel)
    lengths: tuple[int, ...] = kernel.__dict__["_shaped"]
    return lengths


# What the class a kernel of a class of its own takes at its first
# question is made of (``_asking_class``); each is one name to look up.
_SHAPED = property(_lengths_read)
_new_class = type.__new__
_set_on_class = type.__setattr__
_IMMUTABLE = 1 << 8  # Py_TPFLAGS_IMMUTABLETYPE


# The first base of the class a kernel of a class of its own (a subclass of
# ``Kernel``, or a kernel with a ``loop_exit=``) takes at its first question:
# no subclass hook runs for that class, and called, it makes a kernel of the
# class it was made of. No docstring: the kernel's class's is the one found.
class _Made(Kernel):  # type: ignore[type-arg]
    __init_subclass__ = object.__init_subclass__

    def __new__(cls, *args: Any, **kwargs: Any) -> Any:
        return cls.__bases__[-1](*args, **kwargs)

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        # Construction hands back a kernel that has asked only when the
        # class's __new__ or metaclass keeps kernels (one per function, one
        # per class): it is made already, and its _shaped is read-only.
        # A new kernel is made, and initialized, by the class it was made of.
        pass


# What a class statement or typing keeps on a class, which the class made
# would otherwise find here before the kernel's class.
for _name in ("__parameters__", "__firstlineno__", "__static_attributes__"):
    if _name in vars(_Made):
        delattr(_Made, _name)


def _subclassed(cls: type, **kwargs: Any) -> None:
    # The subclass hook of the class made, which refuses a subclass: no
    # hook of the user's would run for one, and calling it would make a
    # kernel of the user's class, not of the subclass.
    made = next(base for base in cls.__bases__ if "_shaped" in vars(base))
    own = made.__bases__[-1]
    raise InvalidTypeError(
        f"cannot subclass the class a kernel of {own.__qualname__} takes once its trace "
        f"depends on the lines of its runtime qudits; subclass "
        f"{own.__module__}.{own.__qualname__}"
    )


def _asking_class(kernel: Kernel[Any]) -> weakref.WeakSet[Any] | None:
    """Give *kernel*, not a plain one, the class of its kind whose
    ``_shaped`` is ``_lengths_read``, and return the new set of its
    dispatchers that keep a specialization per lines; ``None`` if it has
    that class: it has asked before. The caller holds ``_switching``.

    The class is a subclass of the kernel's class, made once and kept on
    it as ``_pulse_asking``, so it lives as long as that class does. It is
    an instance of the metaclass of the kernel's class, made without
    running that metaclass or a subclass hook (``_Made``): what they set on
    the kernel's class it finds there, but for the caches and the registry
    of an ABC, which are its own. It is named as the kernel's class
    (module, qualified name, docstring and first line too), so the kernel's
    type prints and documents as that class."""
    own = kernel.__class__.__dict__
    if "_shaped" in own:
        return None
    asking = own.get("_pulse_asking")
    if asking is None:
        cls = kernel.__class__
        asking = _new_class(  # type: ignore[call-overload]
            cls.__class__,
            cls.__name__,
            (_Made, cls),
            {
                "_shaped": _SHAPED,
                "__init_subclass__": _subclassed,
                "__module__": cls.__module__,
                "__qualname__": cls.__qualname__,
                "__doc__": cls.__doc__,
                "__firstlineno__": own.get("__firstlineno__"),
            },
        )
        if "_abc_impl" in own:
            # An ABC: its caches and registry are the class's own, as a
            # class statement makes them, not the user's class's.
            _abc_init(asking)
        try:
            # Past a metaclass's own ``__setattr__``. A class that takes no
            # attribute has a class made for each of its kernels.
            _set_on_class(cls, "_pulse_asking", asking)
        except (AttributeError, TypeError):
            if cls.__flags__ & _IMMUTABLE:
                # Its kernels cannot change class: they keep it, as
                # before (a dispatcher another thread makes for one
                # while it is first asked is not found).
                keyed: weakref.WeakSet[Any] = weakref.WeakSet()
                kernel._keyed_by_lines = keyed
                return keyed
    keyed = weakref.WeakSet()
    kernel._keyed_by_lines = keyed
    kernel.__class__ = asking
    return keyed


class _AskingKernel(Kernel):  # type: ignore[type-arg]
    """A kernel whose trace has asked for the lines of its runtime qudits.

    A dispatcher looks a call up, and takes its lock and looks again before
    it traces, with the key it made first. A call that made its key before
    the kernel's first question made it without the lines of its qudits,
    and finds nothing under it when the lock is its own, though the call
    that held the lock meanwhile may have traced the very program. So the
    kernel looks once more, with the key the dispatcher makes now, before
    it traces: every program is traced once, whichever threads ask for it
    first.
    """

    @property
    def _shaped(self) -> tuple[int, ...]:  # type: ignore[override]
        return _lengths_read(self)

    def _specialize(self, values: tuple[Any, ...], target: Any, options: Any) -> _Entry:
        for dispatcher in tuple(self._keyed_by_lines):  # type: ignore[arg-type]
            # The dispatcher that asks holds its lock and passes its options.
            if dispatcher.options is options:
                entry: _Entry | None = dispatcher._entries.get(dispatcher._key(target, values))
                if entry is not None and entry.guard.check():
                    # Found, not compiled: the dispatcher counts what its
                    # lookup gets from here as a compile.
                    dispatcher.misses -= 1
                    return entry
        return Kernel._specialize(self, values, target, options)


class _ByLines(_Placing):
    """The dispatcher of a kernel with runtime qudits whose trace has asked
    for the timestep or the rate of their lines: its key holds what the
    lines of a call's runtime qudits have of them, so each distinct tuple
    has its own specialization, traced once, and the calls with the same
    tuple share it. On a control system whose controllers do not differ the
    key is ``_Placing``'s."""

    # By id of a quantum system, the system and what the lines of each
    # carrier have on it (``_table``); made by the first key.
    _tables: dict[int, tuple[Any, _Table | None]] | None

    def __init__(self, kernel: Any, options: Any, capacity: int | None) -> None:
        super().__init__(kernel, options, capacity)
        kernel._keyed_by_lines.add(self)

    def _key(self, target: QuantumSystem, values: tuple[Any, ...]) -> Any:
        # ``_Placing._key``, written out: this one reads the kernel's own
        # entry for its lengths (``_lengths_read``).
        kernel = self.kernel
        static = kernel._split[0]
        fingerprint = (
            (target._structure or _structure(target), target.control_system)
            if kernel._slotted
            else target._identity
        )
        lengths = [len(values[i]) for i in kernel.__dict__["_shaped"]]
        key = (fingerprint, static, *[_static_key(values[i]) for i in static], *lengths)
        try:
            held, table = self._tables[id(target)]  # type: ignore[index]
        except (TypeError, KeyError):
            held = None
        if held is not target:
            table = self._table(target)
        if table is None:
            return key
        lines = []
        for i in self.kernel._slotted:
            value = values[i]
            if value.__class__ is Qudit:
                lines.append(table.get(value.index))
            else:
                lines.extend([table.get(q.index) for q in value])
        return (*key, *lines)

    def _table(self, target: QuantumSystem) -> _Table | None:
        table = _table(target, _machine(target, self.options))
        tables = self._tables
        if tables is None:
            tables = self._tables = {}
        if len(tables) >= 64:
            tables.clear()
        tables[id(target)] = (target, table)
        return table
