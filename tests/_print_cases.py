# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The objects whose prints are kept as golden text in tests/prints/.

``CASES`` maps a case name to a function that builds the object; each case
is printed with Unicode and ASCII characters at 80 and 120 columns
(``VARIANTS``). tests/test_print_goldens.py compares the prints with the
files and tools/print-goldens.py writes them again after a deliberate
change.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import cudaq_pulse as pulse
from cudaq_pulse.ops import (
    drag,
    drive,
    gaussian,
    get_drive_line,
    get_readout_line,
    readout,
    square,
    sync,
    wait,
)

GOLDENS = Path(__file__).resolve().parent / "prints"
VARIANTS = {
    "unicode-80": "unicode,80",
    "unicode-120": "unicode,120",
    "ascii-80": "ascii,80",
    "ascii-120": "ascii,120",
}


@pulse.kernel
def rabi_with_readout(qudit, duration, amplitude, readout_duration):
    drive_line = get_drive_line(qudit)
    readout_line = get_readout_line(qudit)
    drive(drive_line, square(duration, amplitude))
    sync(drive_line, readout_line)
    readout(readout_line, square(readout_duration, 0.05))


@pulse.kernel
def active_reset(qudit):
    drive_line = get_drive_line(qudit)
    readout_line = get_readout_line(qudit)
    flip = drive_line.get_calibration(pulse.gates.X)
    drive(drive_line, flip)
    sync(drive_line, readout_line)
    outcome = readout(readout_line, readout_line.get_calibration(pulse.gates.READOUT))
    sync(drive_line, readout_line)
    if outcome:
        drive(drive_line, flip)


@pulse.kernel
def repeated_measurement(qudit, rounds: int):
    drive_line = get_drive_line(qudit)
    readout_line = get_readout_line(qudit)
    x_half = drag(20 * pulse.ns, 0.25, 5.0, 0.5)
    for _ in range(rounds):
        drive(drive_line, x_half)
        sync(drive_line, readout_line)
        readout(readout_line, square(500 * pulse.ns, 0.05))
        sync(drive_line, readout_line)
        wait(drive_line, 1000 * pulse.ns)


@pulse.kernel
def rounds_of_all(qudits, rounds: int):
    lines = [get_drive_line(q) for q in qudits]
    reads = [get_readout_line(q) for q in qudits]
    for _ in range(rounds):
        for line in lines:
            drive(line, gaussian(40, 0.25, 10.0))
        sync(*lines, *reads)
        for r in reads:
            readout(r, square(400, 0.05))
        sync(*lines, *reads)


@pulse.kernel
def x_gate(qudit):
    line = get_drive_line(qudit)
    drive(line, line.get_calibration(pulse.gates.X))


def surface17() -> Any:
    return pulse.quantum_system("transmon_surface17")


def rabi() -> Any:
    qs = surface17()
    return rabi_with_readout.lower(qs.qudits[0], 50 * pulse.ns, 0.5, 500 * pulse.ns)


def reset() -> Any:
    return active_reset.lower(surface17().qudit("Z4"))


def rolled() -> Any:
    return repeated_measurement.lower(surface17().qudits[0], 100_000_000)


def hundred_qudits() -> Any:
    qs = pulse.systems.transmon_lattice(100, topology="grid")
    return rounds_of_all.lower(qs.qudits[:100], 100_000_000)


def control_system() -> Any:
    left = pulse.controller("reference.controller", drive_lines=[0, 1], readout_lines=[0, 1])
    right = pulse.controller("reference.controller", drive_lines=[2, 3], readout_lines=[2, 3])
    link = pulse.Link(fixed_ns=40.0, feedback_ns=20.0, controllers=[left, right])
    return pulse.ControlSystem(controllers=[left, right], links={"feedback": link})


def system_with_control() -> Any:
    return pulse.quantum_system(
        "transmon_surface17", layout=[0, 1, 2, 3], control_system=control_system()
    )


def simulation() -> Any:
    return pulse.simulate(reset(), readout="model", shots_count=400, seed=0)


def kernel_map() -> Any:
    return pulse.simulate_map(x_gate.lower(surface17().qudits[0]), levels=2)


CASES: dict[str, Callable[[], Any]] = {
    "program_rabi": rabi,
    "program_active_reset": reset,
    "program_rolled_1e8": rolled,
    "program_100_qudits_1e8": hundred_qudits,
    "detail_rabi": lambda: rabi().detail(),
    "system_surface17": surface17,
    "system_grid_100": lambda: pulse.systems.transmon_lattice(100, topology="grid"),
    "system_atoms_16": lambda: pulse.quantum_system("atom_array:16:grid"),
    "system_with_control": system_with_control,
    "control_system": control_system,
    "simulation_active_reset": simulation,
    "kernel_map_x": kernel_map,
    "drag_pulse": lambda: surface17().qudits[0].get_calibration(pulse.gates.X),
    "readout_pulse": lambda: surface17().qudits[0].get_calibration(pulse.gates.READOUT),
}


def golden(case: str, variant: str) -> Path:
    return GOLDENS / f"{case}.{variant}.out"


def printed(obj: Any, variant: str) -> str:
    return format(obj, VARIANTS[variant]) + "\n"
