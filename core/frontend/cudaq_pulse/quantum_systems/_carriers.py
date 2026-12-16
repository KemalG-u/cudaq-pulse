# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A qudit with a carrier per transition (``TransmonModel``): three or more
levels, and neither a frequency nor an anharmonicity given. Loaded only
where a qudit of more than two levels gives neither, so that a program
whose qudits give one or the other does not load it.

Each transition of such a qudit has a carrier of its own, which the system
does not state: a tone of transition (i, j) is at an offset from that
carrier and drives that transition alone, with matrix element 1, and every
level sits at 0 Hz rotating with its carriers.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

from .._errors import _hide

# pytest leaves this module's lines out of a PulseError's traceback.
__tracebackhide__ = _hide


class Carriers(dict[tuple[int, int], float]):
    """``transitions_hz`` of a qudit with a carrier per transition: every
    transition at 0 Hz from its own carrier. Its class says so to the
    tracer, which makes each transition's tone as that transition's: a
    class attribute a plain dict lacks, read with ``getattr``, so that a
    ladder's transitions cost no import and no call."""

    __slots__ = ()
    per_transition = True


def carrier_per_transition(model: Any, qudit: Any, levels: int) -> bool:
    """Whether *qudit*, with *levels* levels under *model*, has a carrier
    per transition."""
    from .models import TransmonModel

    return (
        levels > 2
        and qudit.anharmonicity_hz is None
        and qudit.frequency_hz is None
        and isinstance(model, TransmonModel)
    )


def transitions(
    model: Any, qudit: Any, levels: int, found: dict[tuple[int, int], float]
) -> dict[tuple[int, int], float]:
    """*found*, the transitions of *qudit* that *model* computes, as
    ``Carriers`` where the qudit has a carrier per transition."""
    return Carriers(found) if carrier_per_transition(model, qudit, levels) else found


def mark(
    model: Any, target: Any, q: int, levels: int, qudits: tuple[int, ...], alphas: list[float]
) -> None:
    """Where qudit *q* of *target*, simulated with *levels* levels, has a
    carrier per transition: refuse the terms that count a ladder, then mark
    it in *alphas* (the simulation's anharmonicities) by NaN."""
    if carrier_per_transition(model, target.qudits[q], levels):
        refuse_ladder_terms(target, q, levels, qudits)
        alphas[q] = math.nan


def refuse_ladder_terms(target: Any, q: int, levels: int, qudits: tuple[int, ...]) -> None:
    """Raise if qudit *q*, which has a carrier per transition at *levels*
    levels, is simulated with a term that counts its levels as a ladder's
    excitations: T1 (a ladder's lowering), dephasing (by its number
    operator) or a thermal population given as numbers, a ``residual_zz``
    entry (``V n_a n_b``) or a ``readout_crosstalk`` entry that shifts it
    (by its number operator). Nothing states which of its levels such a
    term moves; decay and dephasing stated per transition (mappings,
    ``_decay``) do."""
    from .._errors import UnsupportedError

    qudit = target.qudits[q]
    found = [
        f"{name}={value!r}"
        for name, value in (
            ("t1_us", qudit.t1_us),
            ("t2_star_us", qudit.t2_star_us),
            ("t2_echo_us", qudit.t2_echo_us),
            ("thermal_population", qudit.thermal_population),
        )
        # Decay stated per transition (a mapping) has its law (_decay).
        if value is not None and not isinstance(value, Mapping) and 0.0 < value < math.inf
    ]
    active = set(qudits)
    found += [
        f"residual_zz[{i}]"
        for i, term in enumerate(target.residual_zz)
        # An entry that names the levels it couples (levels=) is a product
        # of their projectors, which has a law here.
        if q in term.qudits and active.issuperset(term.qudits) and term.levels is None
    ]
    found += [
        f"readout_crosstalk[{i}]"
        for i, entry in enumerate(target.readout_crosstalk)
        if entry.qudit == q and entry.resonator_of in active
    ]
    if found:
        decay = (
            "; state its decay per transition instead, as t1_us={(1, 0): 50.0, (2, 1): "
            "100.0} (from, to) and t2_star_us={(0, 1): 30.0, (1, 2): 20.0} (lower, upper)"
            if any(name.startswith(("t1_us=", "t2_")) for name in found)
            else ""
        )
        raise UnsupportedError(
            f"qudit {q} has a carrier per transition (no frequency_hz and no "
            f"anharmonicity_hz, {levels} levels), and the simulator has "
            f"no law for {', '.join(found)} on such a qudit: each counts its levels as a "
            "ladder's excitations, which says nothing of which of its levels decays, "
            "dephases or shifts; simulate it without them, or with two levels" + decay
        )
