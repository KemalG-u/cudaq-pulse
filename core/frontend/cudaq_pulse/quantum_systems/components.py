# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The tunings, controls and charge couplings of a quantum system in its
system file.

A file lists them beside the qudits and couplings they belong to:
``"tunings"`` by qudit, ``"controls"`` and ``"interactions"`` (charge
couplings) by pair, each entry the ready-made callable's kind and fields
(``tuning.KINDS``). A function has no fields to write: ``as_dict()`` refuses
it, naming the field. The module loads when a system that has one is
written or a file that lists one is read.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from .._errors import Problem, QuantumSystemDefinitionError, _count, _hide
from .base import _Component
from .tuning import KINDS, _Controlled, _Tuned

# pytest leaves this module's lines out of a PulseError's traceback.
__tracebackhide__ = _hide

if TYPE_CHECKING:
    from .._device import QuantumSystem
    from .base import _Description

# The lists a system file holds, the key that names an entry's qudit or
# pair, and the kinds each takes.
_LISTS = {
    "tunings": ("qudit", ("flux", "table")),
    "controls": ("qudits", ("exchange", "table")),
    "interactions": ("qudits", ("charge",)),
}


def _refused(path: str, given: Any) -> Problem:
    name = getattr(given, "__qualname__", None) or type(given).__name__
    what = path.rpartition(".")[2]
    return Problem(
        f"is a function ({name}), which a system file cannot hold",
        path=path,
        value=given,
        fix=(
            "give a FluxTuning or a Table"
            if what == "tuning"
            else "give an ExchangeControl or a Table"
        )
        + f", or write the file without it ({what}=None) and give it again after reading",
    )


def components_data(described: _Description) -> dict[str, Any]:
    """What a system file holds of the tunings, controls and charge
    couplings of *described*; a ``QuantumSystemDefinitionError`` names each
    one that is not a ready-made callable (``tuning.KINDS``)."""
    data: dict[str, list[dict[str, Any]]] = {}
    problems: list[Problem] = []

    def entry(given: Any, key: str, at: Any, path: str) -> dict[str, Any] | None:
        kind = getattr(type(given), "_kind", None)
        if not isinstance(given, _Component) or KINDS.get(str(kind)) is not type(given):
            problems.append(_refused(path, given))
            return None
        fields = dict(zip(given._fields, given._values, strict=True))
        return {
            key: at,
            "kind": kind,
            **{k: list(v) if isinstance(v, tuple) else v for k, v in fields.items()},
        }

    for index in sorted(described.qudits):
        qudit = described.qudits[index]
        if isinstance(qudit, _Tuned):
            made = entry(qudit.tuning, "qudit", index, f"qudits[{index}].tuning")
            if made is not None:
                data.setdefault("tunings", []).append(made)
    for i, coupling in enumerate(described.couplings):
        if not isinstance(coupling, _Controlled):
            continue
        pair = list(coupling.qudits)
        if coupling.control is not None:
            made = entry(coupling.control, "qudits", pair, f"couplings[{i}].control")
            if made is not None:
                data.setdefault("controls", []).append(made)
        if coupling.charge_coupling_hz is not None:
            data.setdefault("interactions", []).append(
                {
                    "qudits": pair,
                    "kind": "charge",
                    "charge_coupling_hz": coupling.charge_coupling_hz,
                }
            )
    if problems:
        raise QuantumSystemDefinitionError(
            f"{_count(len(problems), 'problem')} in the quantum system {described.name!r}",
            problems=problems,
        )
    return data


def components_from(
    reader: Any, data: Mapping[str, Any]
) -> tuple[dict[str, dict[Any, Any]], dict[str, str]]:
    """The tunings (by qudit), controls and charge couplings (by pair, as the
    file gives it) a system file's *data* lists, read by *reader* (its
    problems are the reader's), and the path of each entry in the file by
    the path the qudit's or coupling's field has (``qudits[3].tuning``)."""
    made: dict[str, dict[Any, Any]] = {name: {} for name in _LISTS}
    places: dict[str, str] = {}
    for name, (key, kinds) in _LISTS.items():
        if name not in data:
            continue
        entries = data[name]
        if not isinstance(entries, list):
            reader.problem(name, f"must be a list, got {type(entries).__name__}", entries)
            continue
        for i, item in enumerate(entries):
            where = f"{name}[{i}]"
            kind = item.get("kind") if isinstance(item, Mapping) else None
            if kind not in kinds:
                if not isinstance(item, Mapping):
                    reader.problem(where, f"must be a mapping, got {type(item).__name__}", item)
                else:
                    reader.problem(
                        f"{where}.kind",
                        f"a system file holds {name} of kind {', '.join(map(repr, kinds))}",
                        item.get("kind", Problem.UNSET),
                    )
                continue
            fields: tuple[str, ...] = (
                ("charge_coupling_hz",) if kind == "charge" else KINDS[kind]._fields
            )
            entry = reader.mapping(item, where, (key, "kind", *fields))
            if entry is None:
                continue
            target = entry.get(key)
            if key == "qudit":
                fits = target.__class__ is int
            else:
                fits = (
                    isinstance(target, list)
                    and len(target) == 2
                    and all(q.__class__ is int for q in target)
                )
                if fits:
                    target = tuple(target)
            if not fits:
                reader.problem(
                    f"{where}.{key}",
                    "is the index of a qudit"
                    if key == "qudit"
                    else "is the two qudits of a coupling, as [1, 2]",
                    entry.get(key, Problem.UNSET),
                )
                continue
            seen = target if key == "qudit" else tuple(sorted(target))
            if seen in made[name]:
                reader.problem(where, "is given twice", entry.get(key))
                continue
            if kind == "charge":
                part = entry.get("charge_coupling_hz", Problem.UNSET)
                if part is Problem.UNSET:
                    reader.problem(f"{where}.charge_coupling_hz", "is missing")
                    continue
            else:
                given = {k: entry[k] for k in fields if k in entry}
                for k, v in given.items():
                    if isinstance(v, list):
                        given[k] = tuple(v)
                part = reader.build(where, KINDS[kind], **given)
                if part is None:
                    continue
            made[name][seen] = part
            places[name, seen] = where  # type: ignore[index]
    return made, places


def with_components(
    described: _Description,
    components: Mapping[str, Mapping[Any, Any]],
    places: Mapping[Any, str],
    problems: list[Problem],
) -> _Description | None:
    """*described* with the tunings, controls and charge couplings a system
    file lists (``components_from``) given to its qudits and couplings; None
    with *problems* noted, each at the file's entry."""
    tunings, controls, charges = (components.get(n) or {} for n in _LISTS)
    for name, given in (("tunings", tunings), ("controls", controls), ("interactions", charges)):
        for seen in given:
            missing = (
                seen not in described.qudits
                if name == "tunings"
                else not any(tuple(sorted(c.qudits)) == seen for c in described.couplings)
            )
            if missing:
                what = "a qudit" if name == "tunings" else "a pair of coupled qudits"
                problems.append(
                    Problem(
                        f"names {seen!r}, which is not {what} of the quantum system",
                        path=places[name, seen],
                        value=seen,
                    )
                )
    if problems:
        return None
    # Where a field's problem is in the file, by the field's path.
    at: dict[str, str] = {}
    qudits = dict(described.qudits)
    for index, tuning in tunings.items():
        where = at[f"qudits[{index}].tuning"] = places["tunings", index]
        try:
            qudits[index] = qudits[index].replace(tuning=tuning)
        except (TypeError, ValueError) as error:
            problems.extend(_at_entry(error, where))
    couplings = list(described.couplings)
    for i, coupling in enumerate(couplings):
        pair = tuple(sorted(coupling.qudits))
        changes: dict[str, Any] = {}
        if pair in controls:
            changes["control"] = controls[pair]
            at[f"couplings[{i}].control"] = places["controls", pair]
        if pair in charges:
            changes["charge_coupling_hz"] = charges[pair]
            at[f"couplings[{i}].charge_coupling_hz"] = places["interactions", pair]
        if changes:
            try:
                couplings[i] = coupling.replace(**changes)
            except (TypeError, ValueError) as error:
                where = (
                    at.get(f"couplings[{i}].control") or at[f"couplings[{i}].charge_coupling_hz"]
                )
                problems.extend(_at_entry(error, where))
    if problems:
        return None
    try:
        return described.replace(qudits=qudits, couplings=couplings)
    except QuantumSystemDefinitionError as error:
        for problem in error.problems:
            field = re.match(r"(?:qudits|couplings)\[\d+\]\.\w+", problem.path)
            entry = at.get(field[0]) if field else None
            problems.append(
                problem
                if entry is None
                else Problem(problem.message, path=entry, value=problem.value, fix=problem.fix)
            )
    except (TypeError, ValueError) as error:
        problems.append(Problem(str(error), path="tunings"))
    return None


def _at_entry(error: Exception, where: str) -> list[Problem]:
    """The problems of a tuning or a control that *error* lists (paths
    ``tuning.ec_hz``), at its entry *where* in the file (``tunings[0].ec_hz``)."""
    found = getattr(error, "problems", ())
    if not found:
        return [Problem(Exception.__str__(error), path=where)]
    return [
        Problem(
            p.message,
            path=where + p.path.partition(".")[1] + p.path.partition(".")[2],
            value=p.value,
            fix=p.fix,
        )
        for p in found
    ]


def declared_in(
    config: Mapping[str, Any],
    problems: list[Problem],
    target: _Description,
    build: Any,
    control: Any,
) -> QuantumSystem | None:
    """The quantum system of a system file whose reading left only notes of
    what it lists after the rest (``_coupling_lines.Declares``) among
    *problems*: its controllers' coupling lines, what a calibration gave its
    qudits and couplings, its tunings, controls and charge couplings, and
    its calibration definitions (``_calibration_definitions``).
    *target* is the description the file builds and *build* builds the
    system from a description and a control system.
    With a real problem among them, the notes are dropped and nothing is
    built."""
    from .._coupling_lines import Declares, lines_from, with_lines
    from .._system import _Reader

    notes = [p for p in problems if p.__class__ is Declares]
    problems[:] = [p for p in problems if p.__class__ is not Declares]
    if problems or not notes:
        return None
    reader = _Reader()
    controllers = None if control is None else list(control.controllers)
    for note in notes:
        if not note.path.endswith(".coupling_lines"):
            continue
        at = re.fullmatch(r"control_system\.controllers\[(\d+)\]\.coupling_lines", note.path)
        if controllers is None or at is None or int(at[1]) >= len(controllers):
            reader.problem(note.path, "is not a key here: a controller has coupling lines")
            continue
        lines = lines_from(reader, note.value, note.path)
        if lines is not None:
            reader.build(
                note.path,
                lambda i=int(at[1]), given=lines: controllers.__setitem__(
                    i, with_lines(controllers[i], given)
                ),
            )
    calibrated = config.get("calibrated")
    if calibrated is not None:
        # What a calibration gave the qudits and couplings, without it.
        from ._from_calibration import calibrated_from

        target = calibrated_from(reader, calibrated, target)
    components, places = components_from(reader, config)
    problems.extend(reader.problems)
    if problems:
        return None
    if any(components.values()):
        described = with_components(target, components, places, problems)
        if described is None:
            return None
        target = described
    try:
        if controllers is not None and controllers != list(control.controllers):
            control = _with_lines(control, controllers)
    except (TypeError, ValueError) as error:
        # What the control system finds wrong with its controllers as they
        # now are is a problem of the file's control system.
        found = getattr(error, "problems", None)
        if not found or any(p.__class__ is not Problem for p in found):
            found = [Problem(Exception.__str__(error))]
        problems.extend(
            Problem(
                p.message,
                path=p.path
                if p.path.startswith("control_system")
                else f"control_system.{p.path}".rstrip("."),
                value=p.value,
                fix=p.fix,
            )
            for p in found
        )
        return None
    try:
        made: QuantumSystem = build(target, control)
        if "calibrations" in config:
            # Its definitions, checked against the program clock it counts in.
            from .._calibration_definitions import attach, read

            definitions = read(
                config["calibrations"], made.clock_ghz, problems, config.get("format")
            )
            return None if definitions is None else attach(made, definitions)
        return made
    except QuantumSystemDefinitionError as error:
        found = error.problems
        if found and all(p.path.startswith("control_system.") for p in found):
            problems.extend(found)
            return None
        problems.append(Problem(f"does not fit the quantum system: {error}", path="calibration"))
    except (KeyError, ValueError) as error:
        problems.append(
            Problem(
                f"does not fit quantum system {target.name!r}: {Exception.__str__(error)}",
                path="calibration",
            )
        )
    return None


def _with_lines(control: Any, controllers: list[Any]) -> Any:
    """*control* with *controllers*, some of them now with coupling lines,
    in place of its own; its links name the new ones."""
    import dataclasses

    links = {
        label: link
        if link.controllers is None
        else dataclasses.replace(
            link, controllers=[controllers[control._index(c)] for c in link.controllers]
        )
        for label, link in control.links.items()
    }
    return dataclasses.replace(control, controllers=controllers, links=links)
