# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What a system file holds beyond what ``QuantumSystem.as_dict`` writes of
a system without tunings, controls, charge couplings or what a calibration
gave: steps that the modules that make those give the writer when they load
(``tuning``, ``_from_calibration``), so that a process that has none writes
a system with the code it always did.

What the steps find of a system is kept with it, as it is found the first
time it is written: a system is read-only, its description (``_base_target``)
is set when it is made and never changed, and the objects a step writes can
only exist once its module is loaded, so a step added later finds nothing of
a system made before. A system that holds none then costs each later
``as_dict()`` one look-up."""

from __future__ import annotations

from collections.abc import Callable
from json import dumps as _dumps
from json import loads as _loads
from typing import Any

from .._device import QuantumSystem
from .._errors import _hide

# pytest leaves this module's lines out of a PulseError's traceback.
__tracebackhide__ = _hide

# Each step: the keys a system file adds for a quantum system, {} for none.
_STEPS: list[Callable[[QuantumSystem], dict[str, Any]]] = []
# What as_dict writes without the steps.
_WRITTEN = QuantumSystem.as_dict


def _as_dict(quantum_system: QuantumSystem) -> dict[str, Any]:
    data: dict[str, Any] = _WRITTEN(quantum_system)
    found = quantum_system.__dict__.get("_file_steps")
    if found is None:
        added: dict[str, Any] = {}
        for step in _STEPS:
            added.update(step(quantum_system))
        # Kept as JSON text: each call reads a new copy from it, as what
        # as_dict returns is the caller's to change.
        found = quantum_system.__dict__["_file_steps"] = _dumps(added) if added else ""
    if found:
        data.update(_loads(found))
    return data


_as_dict.__doc__ = QuantumSystem.as_dict.__doc__
_as_dict.__qualname__ = QuantumSystem.as_dict.__qualname__
_as_dict.__module__ = QuantumSystem.as_dict.__module__


def add_step(step: Callable[[QuantumSystem], dict[str, Any]]) -> None:
    """Give the writer *step*; the first one installs the writer."""
    if not _STEPS:
        QuantumSystem.as_dict = _as_dict  # type: ignore[method-assign, assignment]
    _STEPS.append(step)
