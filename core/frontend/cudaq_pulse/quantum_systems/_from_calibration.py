# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The calibrations of the qudits and couplings a calibration changes when it
is applied to a quantum system (``Calibration._apply``), which say which
calibration made them: a qudit whose circuit it holds reads the tuning of
that circuit from it, and a calibrated pair of such qudits its charge
coupling, when first asked (``tuning._calibrated_tuning``,
``tuning._calibrated_charge_coupling``). The qudits and couplings
themselves keep their classes, so a system of them is built, checked and
compared by the code that builds one without; nothing here makes a tuning.

What a pickle and a system file hold of such calibrations is the circuit's
numbers (the fields of its FluxTuning) or the charge coupling, and the
calibration's fingerprint, never the calibration: a qudit, a coupling or
a system of them reads back equal, with the same fingerprint, in a process
that does not have the calibration.
Loading this module gives ``QuantumSystem.as_dict`` the step that writes
them (``"calibrated"``), so a process that never applies a calibration
writes a system as it did before.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

from .._device import QuantumSystem
from .._errors import _hide
from ._file_steps import add_step
from .base import _Calibrations

# pytest leaves this module's lines out of a PulseError's traceback.
__tracebackhide__ = _hide

# A circuit or a charge coupling not read from the calibration yet.
_UNREAD: Any = object()
# The fields of the FluxTuning of a circuit, in a pickle and a system file.
_TUNING_FIELDS = ("ec_hz", "ej_max_hz", "asymmetry", "idle_flux", "source")


def _source(name: str | None, label: str) -> str:
    """The ``source`` of the FluxTuning a calibration gives its qudit
    *label*, as ``tuning.calibrated_tuning`` writes it: the entries it is
    read from, of the shipped calibration *name* (None: a calibration known
    by its values)."""
    named = f"{name} calibration" if name is not None else "calibration"
    return f"{named}, qudits.{label}: ec, ej_max, asymmetry_d, sweet_spot_idle"


class _Content(tuple):  # type: ignore[type-arg]
    """The content of calibrations a calibration made (what a quantum
    system's fingerprint takes of them): a tuple, compared and written as
    one, and hashed as the content of the same calibrations unmarked, as
    the calibrations compare equal to them. A calibration that is not
    shipped adds its identity (its values) to it, so two quantum systems
    whose qudits are equal but come from calibrations of other circuits
    have other fingerprints; a shipped one adds nothing, so the shipped
    calibration applied to the shipped system gives its fingerprint. The
    calibrations themselves stay ``_Calibrations``, so a qudit or coupling
    of them is built, checked and compared by the code that builds one
    without.

    ``calibration`` is the calibration, while this process has it (None
    once read from a pickle or a system file); ``label`` the label the
    qudit had when it was marked (None for a coupling's); ``value``, once
    read, the fields of the FluxTuning of the qudit's circuit (None where
    the calibration holds none for the label) or the coupling's g_c."""

    calibration: Any
    label: str | None
    value: Any

    def __hash__(self) -> int:
        # The calibrations equal those of the same gates unmarked.
        return hash(self[:2])

    def __repr__(self) -> str:
        # What a quantum system's fingerprint writes of them (it writes its
        # content with repr): the content and what the mark gives, the
        # circuit's numbers or the g_c, so that systems whose qudits read
        # other circuits have other fingerprints, and so are unequal.
        given = ("circuit" if self.label is not None else "charge_coupling_hz", self.read())
        return repr((*self, given))

    def read(self) -> Any:
        """``value``, read from the calibration's data the first time (no
        tuning is made for it)."""
        value = self.value
        if value is _UNREAD:
            calibration, label = self.calibration, self.label
            if label is None:
                couplings = calibration._couplings()
                value = float(couplings[couplings["used"]]["value"])
            elif label in made_by(calibration)[0]:
                q = calibration._data["qudits"][label]
                value = (
                    q["ec"]["value"],
                    q["ej_max"]["value"],
                    q["asymmetry_d"]["value"],
                    calibration.idle_flux(label),
                    _source(calibration.name if calibration._shipped is not None else None, label),
                )
            else:
                value = None
            self.value = value
        return value

    def held(self) -> Any:
        """The tuning (of a qudit's calibrations) or the charge coupling (of
        a coupling's) the calibration gives."""
        value = self.read()
        if self.label is None or value is None:
            return value
        from .tuning import _circuit_tuning

        return _circuit_tuning(value)

    def reduced(self, calibrations: _Calibrations) -> tuple[Any, ...]:
        """How *calibrations*, whose content this is, pickle: their values,
        what the calibration added to the content, and the circuit's
        numbers or the charge coupling; not the calibration."""
        return (_rebuilt, (dict(calibrations), tuple(self[2:]), self.label, self.read()))


class _Kept(dict):  # type: ignore[type-arg]
    """What a calibration keeps of what it made: a coupling's calibrations
    by those they were made from (``marked``), and under ``None`` the last
    target it was applied to with what it gave. Pickled empty with the
    calibration."""

    __slots__ = ()

    def __reduce__(self) -> tuple[Any, ...]:
        return (_Kept, ())


def made_by(calibration: Any) -> tuple[frozenset[str], tuple[Any, ...], _Kept]:
    """The labels of the qudits whose circuit *calibration* holds, what it
    adds to the content of the calibrations it makes, and the calibrations
    of couplings it made (``marked``); read once."""
    found: tuple[frozenset[str], tuple[Any, ...], _Kept] | None = calibration.__dict__.get("_made")
    if found is None:
        found = (
            frozenset(calibration.flux_qudits),
            () if calibration._shipped is not None else (calibration._identity,),
            _Kept(),
        )
        calibration._made = found
    return found


def _marked_content(
    content: tuple[Any, ...],
    extra: tuple[Any, ...],
    calibration: Any,
    label: str | None,
    value: Any,
) -> _Content:
    made = _Content(content + extra)
    made.calibration = calibration
    made.label = label
    made.value = value
    return made


def mark(
    calibrations: _Calibrations, calibration: Any, extra: tuple[Any, ...], label: str | None = None
) -> _Calibrations:
    """*calibrations*, which the caller made, saying that *calibration*
    made them for the qudit labelled *label* (None: a coupling's), with
    *extra* (``made_by``) added to their content. Qudits given equal pulses
    share calibrations: a second qudit of another label gets a copy, so
    each qudit reads its own circuit, whatever label it is given later."""
    content = calibrations._content
    if content.__class__ is not tuple:
        if (
            content.__class__ is _Content
            and content.calibration is calibration
            and content.label == label
        ):
            return calibrations
        calibrations = _Calibrations(calibrations)
        content = calibrations._content
    calibrations._content = _marked_content(content, extra, calibration, label, _UNREAD)
    return calibrations


def marked(given: _Calibrations, calibration: Any, made: tuple[Any, Any, _Kept]) -> Any:
    """A copy of *given* (a coupling's calibrations) that says *calibration*
    made it, the same copy each time the calibration is applied to systems
    with equal calibrations, so that the checks of a system's couplings see
    the couplings they checked last."""
    kept = made[2]
    copy = kept.get(given)
    if copy is None:
        copy = kept[given] = mark(_Calibrations(given), calibration, made[1])
    return copy


def _rebuilt(
    values: dict[Any, Any], extra: tuple[Any, ...], label: str | None, value: Any
) -> _Calibrations:
    """Calibrations of *values* that a calibration made, as a pickle or a
    system file gives them: with what it added to the content and the
    circuit's numbers or charge coupling it gave (``_Content.reduced``)."""
    made = _Calibrations(values)
    made._content = _marked_content(made._content, extra, None, label, value)
    return made


# ── What a system file holds of them ───────────────────────────────────────

# The key of a system file that lists them, and the key of an entry that
# names the calibration that gave it, by its fingerprint (absent for a
# shipped calibration, which adds nothing to what it makes).
KEY = "calibrated"
_FINGERPRINT = "calibration_fingerprint"


def _named(entry: dict[str, Any], content: _Content) -> dict[str, Any]:
    for found in content[2:]:
        entry[_FINGERPRINT] = found[1]
    return entry


def calibrated_data(described: Any) -> list[dict[str, Any]]:
    """What a system file holds of the qudits and couplings of *described*
    whose calibrations a calibration made: per qudit the tuning it gives
    (a FluxTuning's fields; none where it holds no circuit for the qudit),
    per pair the charge coupling, each with the calibration's fingerprint."""
    entries: list[dict[str, Any]] = []
    for index in sorted(described.qudits):
        content = described.qudits[index]._calibrations._content
        if content.__class__ is _Content:
            entry = _named({"qudit": index}, content)
            circuit = content.read()
            if circuit is not None:
                entry["kind"] = "flux"
                entry.update(zip(_TUNING_FIELDS, circuit, strict=True))
            entries.append(entry)
    for coupling in described.couplings:
        content = coupling._calibrations._content
        if content.__class__ is _Content:
            entries.append(
                _named({"qudits": list(coupling.qudits)}, content)
                | {"charge_coupling_hz": content.read()}
            )
    return entries


def calibrated_from(reader: Any, entries: Any, described: Any) -> Any:
    """*described* with the calibrations a system file lists under
    ``"calibrated"`` (``calibrated_data``) given to its qudits and
    couplings; *reader* notes each problem at its entry."""
    if not isinstance(entries, list):
        reader.problem(KEY, f"must be a list, got {type(entries).__name__}", entries)
        return described
    qudits = dict(described.qudits)
    couplings = list(described.couplings)
    pairs = {tuple(sorted(c.qudits)): i for i, c in enumerate(couplings)}
    seen: set[Any] = set()
    for i, item in enumerate(entries):
        where = f"{KEY}[{i}]"
        pair = isinstance(item, Mapping) and "qudits" in item
        known = (
            ("qudits", _FINGERPRINT, "charge_coupling_hz")
            if pair
            else ("qudit", _FINGERPRINT, "kind", *_TUNING_FIELDS)
        )
        entry = reader.mapping(item, where, known)
        if entry is None:
            continue
        name = entry.get(_FINGERPRINT)
        if name is not None and name.__class__ is not str:
            reader.problem(f"{where}.{_FINGERPRINT}", "is the fingerprint of a calibration", name)
            continue
        extra = () if name is None else (("contents", name),)
        if pair:
            target = entry["qudits"]
            at = (
                pairs.get(tuple(sorted(target)))
                if isinstance(target, list)
                and len(target) == 2
                and all(q.__class__ is int for q in target)
                else None
            )
            if at is None:
                reader.problem(
                    f"{where}.qudits", "is the two qudits of a coupling of the system", target
                )
                continue
            charge = entry.get("charge_coupling_hz")
            if charge.__class__ not in (int, float) or not math.isfinite(charge) or not charge > 0:
                reader.problem(
                    f"{where}.charge_coupling_hz", "is a finite coupling above 0 Hz", charge
                )
                continue
            if ("pair", at) in seen:
                reader.problem(where, "is given twice", target)
                continue
            seen.add(("pair", at))
            coupling = couplings[at]
            made = _rebuilt(dict(coupling._calibrations), extra, None, float(charge))
            couplings[at] = reader.build(where, coupling.replace, calibrations=made) or coupling
            continue
        index = entry.get("qudit")
        if index.__class__ is not int or index not in qudits:
            reader.problem(f"{where}.qudit", "is the index of a qudit of the system", index)
            continue
        if ("qudit", index) in seen:
            reader.problem(where, "is given twice", index)
            continue
        seen.add(("qudit", index))
        circuit = None
        if "kind" in entry:
            circuit = _circuit(reader, entry, where)
            if circuit is None:
                continue
        elif not entry.keys().isdisjoint(_TUNING_FIELDS):
            # A circuit's fields without their kind: refused, never dropped.
            reader.problem(
                f"{where}.kind",
                "is missing: an entry that gives a circuit's fields names their kind",
                fix='add "kind": "flux"',
            )
            continue
        qudit = qudits[index]
        made = _rebuilt(dict(qudit._calibrations), extra, qudit.label, circuit)
        qudits[index] = reader.build(where, qudit.replace, calibrations=made) or qudit
    return described.replace(qudits=qudits, couplings=couplings)


def _finite(value: Any) -> bool:
    return value.__class__ in (int, float) and math.isfinite(value)


# What a FluxTuning checks of its fields (tuning.FluxTuning._problems),
# checked here so that reading a file does not load the tuning module.
_CIRCUIT_CHECKS = (
    ("ec_hz", lambda v: _finite(v) and v > 0, "a finite energy above 0 Hz"),
    ("ej_max_hz", lambda v: _finite(v) and v > 0, "a finite energy above 0 Hz"),
    ("asymmetry", lambda v: _finite(v) and 0 <= v <= 1, "a finite asymmetry in [0, 1]"),
    (
        "idle_flux",
        lambda v: _finite(v) and 0 <= v <= 0.5,
        "a flux between the sweet spots, 0 to 0.5 flux quanta",
    ),
    ("source", lambda v: v.__class__ is str, "a string"),
)


def _circuit(reader: Any, entry: Any, where: str) -> tuple[Any, ...] | None:
    """The FluxTuning fields of a qudit's entry, each checked at its path."""
    if entry["kind"] != "flux":
        reader.problem(f"{where}.kind", "is 'flux': a calibration gives a FluxTuning")
        return None
    found = []
    for name, ok, what in _CIRCUIT_CHECKS:
        value = entry.get(name, "" if name == "source" else None)
        if not ok(value):
            reader.problem(f"{where}.{name}", f"{value!r} is not {what}", value)
            return None
        found.append(float(value) if name != "source" else value)
    return tuple(found)


def _calibrated_step(quantum_system: QuantumSystem) -> dict[str, Any]:
    found = calibrated_data(quantum_system._base_target)
    return {KEY: found} if found else {}


# Calibrations a calibration made exist only once this module is loaded:
# loading it gives the writer of system files the step that writes them,
# so a process that never applies a calibration writes a system with the
# code it always did.
add_step(_calibrated_step)
