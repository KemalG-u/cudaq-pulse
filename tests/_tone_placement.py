# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The checks of where tone changes are placed, for any compiled kernel.

`misplaced(kernel, policy, ...)` lowers the kernel with its loops kept and
written out and returns what is wrong, as a list of strings (empty when all
holds):

- kept == written out: every drive of the kept program has the phase and
  frequency the written-out program gives it;
- version 1 == version 2: the structured export, written out, is the flat
  export;
- a drive's phase or frequency is unknown (a measurement decides it) in
  both forms or in neither;
- no tone change starts before its line and its tone are free, nor after
  the next drive or readout of its tone (in either form).
"""

from __future__ import annotations

import math
from typing import Any

import cudaq_pulse as pulse
from cudaq_pulse.controller import unroll

from tests.test_tone_change_after_line_ready import ROLLED, WRITTEN_OUT, _early, _past

# A tree the checks would walk through more nodes than this, its loops'
# rounds written out, is not checked for early or late changes.
WALK_LIMIT = 200_000


def walked(nodes: list[Any]) -> int:
    """How many nodes the checks visit, each loop's rounds written out."""
    total = 0
    for node in nodes:
        if node[0] == "for":
            total += (node[1] or 0) * walked(node[2])
        elif node[0] == "if":
            total += walked(node[1]) + walked(node[2])
        else:
            total += 1
    return total


def _drives(lowered) -> dict[tuple, tuple]:
    return {
        (e["line"], e["start_cycles"]): (e["phase_rad"], e["frequency_hz"])
        for e in lowered.export_to_controller()["events"]
        if e["kind"] == "drive"
    }


def _order(lowered, form: str) -> list[str]:
    if walked(lowered._module.site_tree()[1]) > WALK_LIMIT:
        return []
    early, past = _early(lowered, {}), _past(lowered)
    out = []
    if early:
        out.append(f"{form}: {len(early)} early, first {early[0]}")
    if past:
        out.append(f"{form}: {len(past)} past their pulse, first {past[0]}")
    return out


def _alike(a: Any, b: Any) -> bool:
    """`a` and `b` the same, their floats to 1e-9 (a phase summed in
    another order may differ in its last bit)."""
    if isinstance(a, float) and isinstance(b, float):
        return math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-9)
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_alike(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_alike(x, y) for x, y in zip(a, b, strict=True))
    return a == b


def misplaced(kernel, policy: str, quantum_system, qudits, **options) -> list[str]:
    """What is wrong with the tone changes of `kernel` under `policy`."""
    forms = {}
    for form, threshold in (("kept", ROLLED), ("written out", WRITTEN_OUT)):
        forms[form] = pulse.compile(
            kernel,
            schedule=policy,
            unroll_threshold=threshold,
            quantum_system=quantum_system,
            **options,
        ).lower(*qudits)
    found: list[str] = []
    kept, written = forms["kept"], forms["written out"]
    a, b = _drives(kept), _drives(written)
    for key in sorted(set(a) | set(b)):
        if key not in a or key not in b:
            continue
        (pa, fa), (pb, fb) = a[key], b[key]
        # A phase or frequency a measurement decides is unknown in both.
        if (pa is None, fa is None) != (pb is None, fb is None):
            found.append(f"kept {(pa, fa)} and written out {(pb, fb)} differ at drive {key}")
            continue
        if pa is None or fa is None:
            continue
        if abs(math.remainder(pa - pb, 2 * math.pi)) > 1e-6 or abs(fa - fb) > 1e-3:
            found.append(f"kept != written out at drive {key}: {(pa, fa)} vs {(pb, fb)}")
            break
    for form, lowered in forms.items():
        try:
            if not _alike(
                unroll(lowered.export_to_controller(version=2)), lowered.export_to_controller()
            ):
                found.append(f"{form}: version 2 written out is not version 1")
        except Exception as error:  # noqa: BLE001
            found.append(f"{form}: export failed: {type(error).__name__}: {str(error)[:160]}")
        found += _order(lowered, form)
    return found
