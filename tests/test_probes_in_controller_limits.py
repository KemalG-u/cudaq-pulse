# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A probe plays a pulse on its readout line, as a readout does.

The native controller check counts it among the pulses of a program; the
check's walk counts it alike, so that each limit refuses a program with a
probe as it refuses the same program with a readout in its place: the
pulse count, waveform memory, pulse lengths, issue and gap, sample rate,
update buses and calls out. Each case states one limit only the probe
exceeds, and the readout of the same pulse beside it.
"""

from __future__ import annotations

from typing import Any

import cudaq_pulse as pulse
import pytest
from cudaq_pulse import Controller, controller
from cudaq_pulse.controller import UpdateBus, check
from cudaq_pulse.quantum_systems import PhysicalQudit

QUDITS = {
    k: PhysicalQudit(k, 4.5e9 + 0.1e9 * k, 37.7, 9.2, anharmonicity_hz=-215e6) for k in range(3)
}
QPU = pulse.quantum_system(name="three", qudits=QUDITS)


@pulse.classical(max_latency_ns=1000)
def decode(bits: pulse.Bits) -> pulse.Bits:
    return [bits[0]]


def _kernel(kind: str, case: str) -> Any:
    """A drive of 100 cycles on qudit 1; on qudit 0's readout line, a
    readout or a probe of 100 cycles (*kind*), shaped for *case*: three in
    a row, each on a turned tone (``"bus"``) or two (``"gap"``); of samples
    (``"samples"``); after a call goes out (``"calls"``)."""

    @pulse.kernel
    def pulses(q0, q1, q2):
        r = get_readout_line(q0)
        drive(get_drive_line(q1), square(100, 0.05))
        if case == "calls":
            other = get_readout_line(q2)
            future = decode.submit([readout(other, square(100, 0.05))])
            sync(other, r)
        for k in range({"gap": 2, "bus": 3}.get(case, 1)):
            if case == "bus" and k:
                shift_phase(r.tone, 1.0)
            if case == "samples":
                wave = custom_samples([0.01] * 100)
            else:
                wave = square(100, 0.06 + 0.01 * k)
            if kind == "probe":
                acquire(
                    probe(r, wave),
                    10,
                    (square(30, 1.0), square(30, 0.0)),
                    ((0.0, 0.0, 0.002), (1.0, 0.0, 0.0)),
                )
            else:
                readout(r, wave)
        if case == "calls":
            future.result()

    return pulses


def _lowered(kind: str, case: str) -> Any:
    return pulse.compile(_kernel(kind, case), quantum_system=QPU, schedule="asap").lower(
        *QPU.qudits
    )


def _walked(monkeypatch: pytest.MonkeyPatch, lowered: Any, limits: Controller) -> list[str]:
    """What the check's walk lists, as when the native check finds a
    violation."""
    with monkeypatch.context() as patch:
        patch.setattr(controller, "_found_natively", lambda *args, **kwargs: True)
        return list(check(lowered, limits))


CASES = {
    "pulse count": (Controller(max_pulses=1), "plain", "2 drives and readouts"),
    "waveform memory": (
        Controller(waveform_memory_samples=150, waveform_memory="shared"),
        "samples",
        "its waveforms take 200 samples",
    ),
    "pulse length": (Controller(max_pulse_cycles=50), "plain", "line 0 (readout of qudit 0): the "),
    "issue and gap": (Controller(instruction_cycles=150), "gap", "line 0: "),
    "sample rate": (
        Controller(sample_rate_ghz=2 * QPU.clock_ghz),
        "samples",
        "line 0: the ",
    ),
    "update bus": (
        Controller(update_buses=[UpdateBus(readout_lines=[0], cycles_per_update=500)]),
        "bus",
        "update bus 0 (readout line of qudit 0): the ",
    ),
    "calls out": (Controller(blocks_on_calls=True), "calls", "line 0: the "),
}


# The native check counts the first two; only the walk the last.
AT_LEVEL_0 = ("pulse count", "waveform memory", "calls out")


@pytest.mark.parametrize(
    "name",
    [pytest.param(n, marks=pytest.mark.level0) if n in AT_LEVEL_0 else n for n in CASES],
)
def test_a_probe_counts_against_each_limit_as_a_readout_does(monkeypatch, name):
    limits, case, opening = CASES[name]
    found: dict[str, list[str]] = {}
    for kind in ("readout", "probe"):
        lowered = _lowered(kind, case)
        found[kind] = list(check(lowered, limits))
        # The walk lists what the native check finds.
        assert _walked(monkeypatch, lowered, limits) == found[kind]
        if controller._native_check(lowered, limits):
            assert found[kind]
    named = {kind: [v for v in found[kind] if v.startswith(opening)] for kind in found}
    assert named["readout"], found["readout"]
    assert len(named["probe"]) == len(named["readout"]), found
    if name not in ("pulse count", "waveform memory"):
        assert all("probe" in v and "readout at" not in v for v in named["probe"]), named


def _on_two(first: int) -> Any:
    """Qudit 0's readout line and qudit 1's drive line on a controller
    that plays at most *first* pulses; qudit 0's drive line and the rest
    on one that plays at most 1."""
    system = pulse.ControlSystem(
        controllers=[
            Controller(drive_lines=[1], readout_lines=[0], max_pulses=first),
            Controller(drive_lines=[0, 2], readout_lines=[1, 2], max_pulses=1),
        ]
    )
    return pulse.quantum_system(name="three", qudits=QUDITS, control_system=system)


@pytest.mark.level0
def test_a_probe_counts_on_its_own_controller_only():
    @pulse.kernel
    def split(q0, q1, q2):
        drive(get_drive_line(q0), square(100, 0.05))
        drive(get_drive_line(q1), square(100, 0.05))
        acquire(
            probe(get_readout_line(q0), square(100, 0.06)),
            10,
            (square(30, 1.0), square(30, 0.0)),
            ((0.0, 0.0, 0.002), (1.0, 0.0, 0.0)),
        )

    qpu = _on_two(2)
    pulse.compile(split, quantum_system=qpu).lower(*qpu.qudits)
    qpu = _on_two(1)
    with pytest.raises(controller.ControllerLimitError, match="2 drives and readouts"):
        pulse.compile(split, quantum_system=qpu).lower(*qpu.qudits)
