# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Coupling lines: the outputs of a controller that play a baseband
waveform on a control of the quantum system.

A ``CouplingLine`` is named by the set of qudits it acts on: one qudit (its
own tuning), or several (the control of their coupling). It says how an
amplitude at the device follows from the volts the output plays, the most
volts it plays, and its delay. What the control does to its qudits (the
tuning curve, the idle point, the exchange) is the quantum system's: its
qudits' ``tuning`` and its couplings' ``control``.

A controller is given its coupling lines by
``controller.with_coupling_lines([...])``, which makes a controller of a
class made from its own (``with_lines``): a ``Controller`` that has none
is built, compared, printed and pickled by the code it always was. Only a
controller that is given coupling lines loads this."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, Any, ClassVar, NoReturn

from ._errors import InvalidTypeError, InvalidValueError, Problem, _hide, _Printable, _ranges

# pytest leaves this module's lines out of a PulseError's traceback.
__tracebackhide__ = _hide

if TYPE_CHECKING:
    from ._system import Controller, ControlSystem, _Reader
    from .quantum_systems.base import _Description

__all__ = ["CouplingLine"]


def _and(qudits: Sequence[int]) -> str:
    listed = list(map(str, qudits))
    return listed[0] if len(listed) == 1 else ", ".join(listed[:-1]) + " and " + listed[-1]


def _what(qudits: tuple[int, ...]) -> str:
    """What a line that acts on *qudits* reaches, in words."""
    if len(qudits) == 1:
        return f"qudit {qudits[0]}'s tuning"
    return f"the control of qudits {_and(qudits)}"


def _number(given: Any, what: str, nonzero: bool) -> float:
    """*given*, a finite number (other than 0, or above 0), as a float."""
    try:
        usable = (
            not isinstance(given, bool)
            and isinstance(given, (int, float))
            and math.isfinite(given)
            and (given != 0 if nonzero else given > 0)
        )
    except OverflowError:
        usable = False
    if not usable:
        raise InvalidValueError(f"{what}, or None; got {given!r}")
    return float(given)


# The limits a coupling line may state for itself, in place of its
# controller's (decision 343), in the order its repr and a system file list
# them: (name, least value). Each is an int, but the sample rate, a number.
_OWN_LIMITS: tuple[tuple[str, int], ...] = (
    ("sample_rate_ghz", 0),
    ("cycles_per_timestep", 1),
    ("min_idle_cycles", 0),
    ("min_pulse_cycles", 0),
    ("max_pulse_cycles", 1),
    ("waveform_memory_samples", 1),
)
_OWN_NAMES = tuple(name for name, _ in _OWN_LIMITS)


def _own_limit(given: Any, name: str, least: int, shown: str) -> int | float:
    """*given*, a limit *name* of the line *shown* states for itself."""
    if name == "sample_rate_ghz":
        return _number(
            given,
            f"{shown}.sample_rate_ghz is the rate its output plays samples "
            "at, in GHz, a finite number above 0",
            False,
        )
    if isinstance(given, float) and given.is_integer():
        given = int(given)
    if isinstance(given, bool) or not isinstance(given, int) or given < least:
        raise InvalidValueError(
            f"{shown}.{name} must be an int of at least {least}, or None; got {given!r}"
        )
    return given


class CouplingLine(_Printable):
    """A coupling line of a controller (``Controller.coupling_lines``): an
    output that plays a baseband waveform, with no tone, on a control of
    the quantum system.

    ``qudits`` are the qudits it acts on, by carrier index: one index, or
    any iterable of them, in any order. The set names the line:
    ``CouplingLine(0)`` is the line of qudit 0's own tuning
    (``PhysicalQudit.tuning``) and ``CouplingLine((1, 2))`` that of the
    control of the coupling of qudits 1 and 2 (``Coupling.control``); a
    kernel fetches them with ``get_coupling_line(q0)`` and
    ``get_coupling_line(q1, q2)``. A line has one handle, and a pulse on it
    acts on all its qudits at once.

    ``amplitude_per_volt`` converts what the output plays to what the
    device receives: the amplitude at the device, in the unit of the
    tuning or control the line reaches (flux quanta for a ``FluxTuning``), per volt
    at the output, linear through the idle point (amplitude 0).
    ``max_volts`` is the most the output plays, either way, and
    ``max_volts_per_ns`` the most its output changes in one ns, measured
    between the samples it plays, from idle and into idle at a pulse's ends
    included; a program compiled for the control system is checked against
    both through the conversion, so a line that states either states
    ``amplitude_per_volt`` too. ``delay_ns`` is its calibrated delay, as a
    drive line's. Each is ``None`` (0 for the delay) when not declared.

    A coupling line is held to its controller's timing and counting limits
    as a drive line is, but never to ``Controller.max_amplitude`` (an
    amplitude of a drive's envelope), ``Controller.max_slew_per_ns`` or the
    limits of a tone, and a pulse on it takes none of the drives a control
    system plays at once. Where its output differs from the controller's
    drive outputs, the line states its own ``sample_rate_ghz``,
    ``cycles_per_timestep``, ``min_idle_cycles`` (0 allowed: pulses back to
    back), ``min_pulse_cycles``, ``max_pulse_cycles`` and
    ``waveform_memory_samples`` (a memory of its own), in the controller's
    cycles, each in place of the controller's for that line. A line is
    read-only and compares by content.
    """

    __slots__ = ("_qudits", "_per_volt", "_max_volts", "_delay_ns", "_slew", "_own")
    _role: ClassVar[str] = "coupling"
    _qudits: tuple[int, ...]
    _per_volt: float | None
    _max_volts: float | None
    _delay_ns: float
    _slew: float | None
    # The limits it states for itself, by name (_OWN_LIMITS), None where not.
    _own: tuple[int | float | None, ...]

    def __init__(
        self,
        qudits: int | Iterable[int],
        *,
        amplitude_per_volt: float | None = None,
        max_volts: float | None = None,
        max_volts_per_ns: float | None = None,
        delay_ns: float = 0.0,
        sample_rate_ghz: float | None = None,
        cycles_per_timestep: int | None = None,
        min_idle_cycles: int | None = None,
        min_pulse_cycles: int | None = None,
        max_pulse_cycles: int | None = None,
        waveform_memory_samples: int | None = None,
    ) -> None:
        if isinstance(qudits, int) and not isinstance(qudits, bool):
            given: list[Any] = [qudits]
        elif isinstance(qudits, (str, bytes, Mapping, bool)) or not isinstance(qudits, Iterable):
            raise InvalidTypeError(
                "CouplingLine acts on a qudit or on several, by carrier index, as "
                f"CouplingLine(0) or CouplingLine((1, 2)); got {qudits!r}"
            )
        else:
            given = list(qudits)
        for qudit in given:
            if isinstance(qudit, bool) or not isinstance(qudit, int):
                raise InvalidTypeError(
                    f"CouplingLine acts on qudits by carrier index, got {qudit!r} in {given!r}"
                )
            if qudit < 0:
                raise InvalidValueError(f"CouplingLine has a negative carrier index {qudit}")
        if not given:
            raise InvalidValueError("CouplingLine acts on no qudit; give it at least one")
        if len(set(given)) != len(given):
            raise InvalidValueError(f"CouplingLine({given!r}) lists a qudit twice")
        acts_on = tuple(sorted(map(int, given)))
        shown = self._shown(acts_on)
        per_volt = amplitude_per_volt
        if per_volt is not None:
            per_volt = _number(
                per_volt,
                f"{shown}.amplitude_per_volt is the amplitude at the device per volt at the "
                "output, a finite number other than 0",
                True,
            )
        if max_volts is not None:
            max_volts = _number(
                max_volts,
                f"{shown}.max_volts is the most volts the output plays, a finite number above 0",
                False,
            )
        if max_volts_per_ns is not None:
            max_volts_per_ns = _number(
                max_volts_per_ns,
                f"{shown}.max_volts_per_ns is the most the output changes in one ns, in volts, "
                "a finite number above 0",
                False,
            )
        if per_volt is None:
            for name, value in (("max_volts", max_volts), ("max_volts_per_ns", max_volts_per_ns)):
                if value is not None:
                    raise InvalidValueError(
                        f"{shown} declares {name} but no amplitude_per_volt, so its pulses "
                        "cannot be checked against it; give amplitude_per_volt, the amplitude "
                        "at the device per volt at the output"
                    )
        if delay_ns.__class__ is not float or not 0.0 <= delay_ns < math.inf:
            from ._system import _delay_ns

            delay_ns = _delay_ns(delay_ns, f"{shown}.delay_ns")
        stated = (
            sample_rate_ghz,
            cycles_per_timestep,
            min_idle_cycles,
            min_pulse_cycles,
            max_pulse_cycles,
            waveform_memory_samples,
        )
        own: tuple[int | float | None, ...] = tuple(
            None if value is None else _own_limit(value, name, least, shown)
            for (name, least), value in zip(_OWN_LIMITS, stated, strict=True)
        )
        least, most = own[3], own[4]
        if least is not None and most is not None and most < least:
            raise InvalidValueError(
                f"{shown}.max_pulse_cycles must be at least its min_pulse_cycles ({least}), "
                f"got {most!r}"
            )
        set_ = object.__setattr__
        set_(self, "_qudits", acts_on)
        set_(self, "_per_volt", per_volt)
        set_(self, "_max_volts", max_volts)
        set_(self, "_delay_ns", delay_ns)
        set_(self, "_slew", max_volts_per_ns)
        set_(self, "_own", own)

    def __setattr__(self, name: str, value: Any) -> NoReturn:
        raise AttributeError(f"cannot assign to field {name!r}: a CouplingLine is read-only")

    def __delattr__(self, name: str) -> NoReturn:
        raise AttributeError(f"cannot delete field {name!r}: a CouplingLine is read-only")

    @property
    def qudits(self) -> tuple[int, ...]:
        """The qudits it acts on, by carrier index, ascending."""
        return self._qudits

    @property
    def amplitude_per_volt(self) -> float | None:
        """The amplitude at the device per volt at the output, or ``None``
        when not declared."""
        return self._per_volt

    @property
    def max_volts(self) -> float | None:
        """The most volts the output plays, either way, or ``None`` when
        not declared."""
        return self._max_volts

    @property
    def max_volts_per_ns(self) -> float | None:
        """The most the output changes in one ns, in volts, or ``None``
        when not declared."""
        return self._slew

    @property
    def delay_ns(self) -> float:
        """Its calibrated delay, in ns."""
        return self._delay_ns

    @property
    def sample_rate_ghz(self) -> float | None:
        """The rate its output plays samples at, in place of its
        controller's (``Controller.sample_rate_ghz``), or ``None``. A
        waveform driven on the line is sampled at it."""
        return self._own[0]

    @property
    def cycles_per_timestep(self) -> int | None:
        """Its timestep, in its controller's cycles, in place of the
        controller's (``Controller.cycles_per_timestep``), or ``None``."""
        return self._own[1]  # type: ignore[return-value]

    @property
    def min_idle_cycles(self) -> int | None:
        """The least idle time between two of its pulses, in place of the
        controller's (``Controller.min_idle_cycles``), or ``None``."""
        return self._own[2]  # type: ignore[return-value]

    @property
    def min_pulse_cycles(self) -> int | None:
        """Its shortest pulse, in place of the controller's
        (``Controller.min_pulse_cycles``), or ``None``."""
        return self._own[3]  # type: ignore[return-value]

    @property
    def max_pulse_cycles(self) -> int | None:
        """Its longest pulse, in place of the controller's
        (``Controller.max_pulse_cycles``), or ``None``."""
        return self._own[4]  # type: ignore[return-value]

    @property
    def waveform_memory_samples(self) -> int | None:
        """The samples of a waveform memory of its own, in place of the
        controller's (``Controller.waveform_memory_samples``), or ``None``."""
        return self._own[5]  # type: ignore[return-value]

    def __eq__(self, other: object) -> bool:
        if other.__class__ is not self.__class__:
            return NotImplemented
        assert isinstance(other, CouplingLine)
        return self._key() == other._key()

    def __hash__(self) -> int:
        return hash(self._key())

    def _key(self) -> tuple[Any, ...]:
        return (
            self._qudits,
            self._per_volt,
            self._max_volts,
            self._delay_ns,
            self._slew,
            *self._own,
        )

    @staticmethod
    def _shown(qudits: tuple[int, ...]) -> str:
        return f"CouplingLine({qudits[0] if len(qudits) == 1 else qudits!r})"

    def _stated(self) -> list[tuple[str, Any]]:
        """What it declares beside its qudits, by keyword, in order."""
        stated: list[tuple[str, Any]] = [
            ("amplitude_per_volt", self._per_volt),
            ("max_volts", self._max_volts),
            ("max_volts_per_ns", self._slew),
            ("delay_ns", self._delay_ns or None),
        ]
        stated.extend(zip(_OWN_NAMES, self._own, strict=True))
        return [(name, value) for name, value in stated if value is not None]

    def __repr__(self) -> str:
        shown = self._shown(self._qudits)[:-1]
        for name, value in self._stated():
            shown += f", {name}={value!r}"
        return shown + ")"

    def __reduce__(self) -> tuple[Any, ...]:
        return (_rebuilt, self._key())

    def _data(self) -> dict[str, Any]:
        """The line as a system file holds it: ``{"qudits": [1, 2]}`` with
        what else it declares, by keyword."""
        data: dict[str, Any] = {"qudits": list(self._qudits)}
        data.update(self._stated())
        return data


def _rebuilt(
    qudits: tuple[int, ...],
    per_volt: float | None,
    max_volts: float | None,
    delay_ns: float,
    slew: float | None = None,
    *own: Any,
) -> CouplingLine:
    return CouplingLine(
        qudits,
        amplitude_per_volt=per_volt,
        max_volts=max_volts,
        max_volts_per_ns=slew,
        delay_ns=delay_ns,
        **dict(zip(_OWN_NAMES, own, strict=False)),
    )


# The name of the Controller method that gives a controller its coupling
# lines (``_system.Controller`` defines it; messages and reprs name it from here).
METHOD = "with_coupling_lines"

# The class of a controller that has coupling lines, by the class it is made from.
_WITH_LINES: dict[type, type] = {}


def made_class(plain: Any) -> type:
    """The class of a controller of class *plain* that has coupling lines,
    made the first time it is asked for: *plain* with the field
    ``coupling_lines``."""
    import dataclasses

    made = _WITH_LINES.get(plain)
    if made is None:
        made = dataclasses.make_dataclass(
            plain.__name__,
            [
                (
                    "coupling_lines",
                    "tuple[CouplingLine, ...]",
                    dataclasses.field(default=(), kw_only=True),
                )
            ],
            bases=(plain,),
            frozen=plain.__dataclass_params__.frozen,
            repr=False,
            namespace={
                "_plain": plain,
                "__module__": plain.__module__,
                "__post_init__": _checked_lines,
                "__hash__": plain.__hash__,
                "__repr__": _shown,
                "__reduce__": _reduced,
                # _as_limits is the plain class's: it lists the plain class's
                # _exported fields, which hold no coupling line.
                "as_dict": _as_dict,
            },
        )
        made.__qualname__ = plain.__qualname__
        # Backends compare by name and backend_id, as the plain class's do.
        from ._system import _backend_eq

        made.__eq__ = _backend_eq(made.__eq__)  # type: ignore[method-assign, assignment, arg-type]
        made = _WITH_LINES.setdefault(plain, made)
    return made


def builtin_keywords(cls: Any, keywords: dict[str, Any]) -> dict[str, Any]:
    """The keywords of ``cls(...)`` that a built-in base's ``__new__`` is
    given (Controller.__new__, native): all but ``coupling_lines`` and the
    names of the class's ``__init__`` fields."""
    import dataclasses

    classvar = getattr(dataclasses, "_FIELD_CLASSVAR", None)
    fields = getattr(cls, "__dataclass_fields__", {})
    taken = {
        name
        for name, given in fields.items()
        if given.init and getattr(given, "_field_type", None) is not classvar
    }
    return {
        name: value
        for name, value in keywords.items()
        if name != "coupling_lines" and name not in taken
    }


def with_lines(controller: Any, lines: Any) -> Any:
    """``controller.with_coupling_lines(lines)``: *controller* with the
    coupling lines *lines* in place of any it has, of the class made from
    its own that holds them; the plain controller when *lines* is empty."""
    import dataclasses

    cls = controller.__class__
    plain = getattr(cls, "_plain", cls)
    values = {f.name: getattr(controller, f.name) for f in dataclasses.fields(plain) if f.init}
    made = made_class(plain)
    with_them = made(**values, coupling_lines=lines)
    return with_them if with_them.coupling_lines else plain(**values)


def _checked_lines(controller: Any) -> None:
    """The made class's ``__post_init__``: the controller's own, then its
    lines. Lines that come out empty (an empty iterator) make it a plain
    controller, as ``with_coupling_lines`` gives one."""
    plain = controller._plain
    plain.__post_init__(controller)
    keep_lines(controller)
    if not controller.coupling_lines:
        object.__setattr__(controller, "__class__", plain)
        object.__delattr__(controller, "coupling_lines")


def given_lines(controller: Any, lines: Any) -> None:
    """``Controller(..., coupling_lines=lines)`` once the controller is made
    without them (``Controller.__init__``, in the native module): checked as
    ``with_coupling_lines`` checks them; given some, the controller becomes
    one of the class made for its own, which holds them."""
    made: Any = made_class(controller.__class__)
    object.__setattr__(controller, "__class__", made)
    object.__setattr__(controller, "coupling_lines", lines)
    try:
        keep_lines(controller)
    except BaseException:
        object.__setattr__(controller, "__class__", made._plain)
        object.__delattr__(controller, "coupling_lines")
        raise
    if not controller.coupling_lines:
        object.__setattr__(controller, "__class__", made._plain)
        object.__delattr__(controller, "coupling_lines")


def _reduced(controller: Any) -> tuple[Any, ...]:
    """The made class's ``__reduce__``: the plain controller and its lines."""
    plain = controller._plain
    inputs = dict(plain.__reduce__(controller)[1][1])
    inputs.pop("coupling_lines", None)
    return (_rebuilt_with_lines, (inputs, plain, tuple(controller.coupling_lines)))


def _rebuilt_with_lines(inputs: dict[str, Any], plain: Any, lines: tuple[Any, ...]) -> Any:
    return with_lines(plain(**inputs), lines)


def _shown(controller: Any) -> str:
    """The made class's ``__repr__``: the controller's, given its coupling lines."""
    shown: str = controller._plain.__repr__(controller)
    return f"{shown}.{METHOD}({list(controller.coupling_lines)!r})"


def _as_dict(controller: Any) -> dict[str, Any]:
    """The made class's ``as_dict``: the controller's, and its coupling lines."""
    data: dict[str, Any] = controller._plain.as_dict(controller)
    data["coupling_lines"] = [line._data() for line in controller.coupling_lines]
    return data


class Declares(Problem):
    """What a system file declares that is read after the rest: a
    controller's coupling lines, a system's tunings, controls and charge
    couplings. The reader notes it among its problems, where the code
    that reads a file without any never looks; ``declared_in`` takes the
    notes out and reads them."""


def declares(path: str, value: Any) -> Declares:
    return Declares("is declared", path=path, value=value)


def keep_lines(controller: Controller) -> None:
    """Checks the coupling lines *controller* is given, as it is built, and
    keeps them as a tuple: each a ``CouplingLine``, no two acting on one set
    of qudits."""
    given: Any = controller.coupling_lines
    if isinstance(given, (str, bytes, CouplingLine, Mapping)) or not isinstance(given, Iterable):
        raise InvalidTypeError(
            f"Controller.coupling_lines is a collection of CouplingLine, got {given!r}"
        )
    kept = tuple(given)
    first: dict[tuple[int, ...], int] = {}
    for position, line in enumerate(kept):
        if not isinstance(line, CouplingLine):
            raise InvalidTypeError(
                "Controller.coupling_lines holds CouplingLines, as CouplingLine(0) for a qudit's "
                f"tuning or CouplingLine((0, 1)) for a pair's control, got {line!r}"
            )
        seen = first.setdefault(line.qudits, position)
        if seen != position:
            raise InvalidValueError(
                f"{_what(line.qudits)} is reached by two coupling lines, {kept[seen]!r} and "
                f"{line!r}; a control is reached by one coupling line"
            )
    # The lines of a controller are a set: kept in the order of their
    # qudits, so that controllers given the same lines in any order are equal.
    order = sorted(range(len(kept)), key=lambda position: kept[position].qudits)
    lines: tuple[CouplingLine, ...] = tuple(kept[position] for position in order)
    if order != list(range(len(kept))):
        # Where each was given, for a problem's path.
        lines = _Reordered(lines)
        lines.given = tuple(order)
    object.__setattr__(controller, "coupling_lines", lines)


class _Reordered(tuple[CouplingLine, ...]):
    """A controller's coupling lines that were given in another order: the
    tuple it keeps, with the position each line was given at (``given``),
    which a problem with a line names."""

    given: tuple[int, ...]


# What a system file's coupling line may give beside its qudits.
_KEYWORDS = ("amplitude_per_volt", "max_volts", "max_volts_per_ns", "delay_ns", *_OWN_NAMES)


def line_from(reader: _Reader, data: Any, path: str) -> CouplingLine | None:
    """A system file's coupling line at *path*; its problems go to *reader*."""
    entry = reader.mapping(data, path, ("qudits", *_KEYWORDS))
    if entry is None:
        return None
    qudits = entry.get("qudits")
    if not isinstance(qudits, list):
        reader.problem(
            f"{path}.qudits",
            "must be the list of the qudits the line acts on"
            if "qudits" in entry
            else "is missing",
            qudits if "qudits" in entry else Problem.UNSET,
            fix='give the carrier indices, as "qudits": [1, 2]',
        )
        return None
    options = {k: entry[k] for k in _KEYWORDS if k in entry}
    return reader.build(path, CouplingLine, qudits=qudits, **options)


def lines_from(reader: _Reader, data: Any, path: str) -> list[CouplingLine] | None:
    """A system file's controller's coupling lines at *path*, checked as a
    controller checks them, each problem at the line's own path."""
    if not isinstance(data, list):
        reader.problem(
            path,
            f"must be a list of coupling lines, got {type(data).__name__}",
            data,
            fix='give each line its qudits, as [{"qudits": [0]}, {"qudits": [1, 2]}]',
        )
        return None
    read = [line_from(reader, item, f"{path}[{i}]") for i, item in enumerate(data)]
    if None in read:
        return None
    first: dict[tuple[int, ...], int] = {}
    for position, line in enumerate(read):
        assert line is not None
        seen = first.setdefault(line.qudits, position)
        if seen != position:
            reader.problem(
                f"{path}[{position}]",
                f"{_what(line.qudits)} is reached by two coupling lines, this one and "
                f"{path}[{seen}]; a control is reached by one coupling line",
                data[position],
            )
            return None
    return [line for line in read if line is not None]


def reaching(system: ControlSystem, qudit: int) -> list[CouplingLine]:
    """The coupling lines of *system* that act on *qudit*, among others or alone."""
    return [
        line
        for controller in system.controllers
        if controller.coupling_lines
        for line in controller.coupling_lines
        if qudit in line.qudits
    ]


def wiring_problems(system: ControlSystem, target: _Description) -> list[Problem]:
    """The coupling lines of *system* that reach what *target*, the quantum
    system, does not have (a qudit it lacks, a qudit with no tuning, qudits
    with no control of their own), or what a line of another controller
    reaches. They are found when a control system meets its quantum
    system."""
    problems: list[Problem] = []
    first: dict[tuple[int, ...], str] = {}
    for index, controller in enumerate(system.controllers):
        given = getattr(controller.coupling_lines, "given", None)
        for position, line in enumerate(controller.coupling_lines):
            if given is not None:
                position = given[position]
            where = f"controllers[{index}].coupling_lines[{position}]"
            path = f"control_system.{where}"
            seen = first.setdefault(line.qudits, where)
            if seen != where:
                problems.append(
                    Problem(
                        f"{_what(line.qudits)} is also reached by {seen}",
                        path=path,
                        value=line,
                        fix="a control is reached by one coupling line",
                    )
                )
            problem = reach_problem(line.qudits, target, system)
            if problem is not None:
                problems.append(Problem(problem[0], path=path, value=line, fix=problem[1]))
    return problems


def reach_problem(
    reached: tuple[int, ...],
    target: _Description,
    system: ControlSystem | None = None,
) -> tuple[str, str] | None:
    """What is wrong with a line acting on *reached* in the quantum system
    *target*, with its fix; None when the system has the control of exactly
    those qudits: the tuning of one qudit, the control of a coupling."""
    known = target.qudits
    for qudit in reached:
        if qudit not in known:
            return (
                f"qudit {qudit} is not in the quantum system",
                f"it has qudits {_ranges(sorted(known))}",
            )
    if len(reached) == 1:
        (qudit,) = reached
        if known[qudit].tuning is None:
            return (
                f"qudit {qudit} has no tuning, so no coupling line reaches it",
                f"give it one: PhysicalQudit({qudit}, ..., tuning=...), as a FluxTuning, a "
                "Table or a function of the amplitude",
            )
        return None
    if len(reached) > 2:
        return (
            f"acts on qudits {_and(reached)}; a quantum system declares the control of one "
            "qudit (its tuning) or of the coupling of two in this release, so nothing says "
            "what a line of three or more does",
            "reach each qudit's tuning with a line of its own, as CouplingLine(0), or a "
            "pair's control, as CouplingLine((0, 1))",
        )
    a, b = reached
    coupling = next((c for c in target.couplings if set(c.qudits) == set(reached)), None)
    if coupling is None:
        return (
            f"qudits {a} and {b} are not coupled, so no coupling line reaches their control",
            "list the pair in the quantum system's couplings, with its control",
        )
    if coupling.control is not None:
        return None
    if (
        coupling.charge_coupling_hz is not None
        and known[a].tuning is not None
        and known[b].tuning is not None
    ):
        through = [
            repr(line)
            for q in reached
            for line in ([] if system is None else reaching(system, q))
            if line.qudits != reached
        ]
        if through:
            fix = f"the lines that reach its qudits are {', '.join(dict.fromkeys(through))}"
        else:
            fix = f"reach its qudits' tunings: CouplingLine({a}) or CouplingLine({b})"
        return (
            f"the coupling of qudits {a} and {b} has no control of its own: its exchange "
            "is made through its qudits' tunings (charge_coupling_hz)",
            fix,
        )
    return (
        f"the coupling of qudits {a} and {b} has no control: it is always on",
        f"give it what turns it on: Coupling(({a}, {b}), ..., control=...), as an "
        "ExchangeControl, a Table or a function of the amplitude",
    )
