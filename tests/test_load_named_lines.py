# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A program on a control system with named lines, saved as text and loaded
again with ``pulse.load``: each line it takes is the control system's, its
transition, Rabi scale and tone as the line states them, so the loaded
program is the compiled one."""

from __future__ import annotations

import cudaq_pulse as pulse
import numpy as np
import pytest
from cudaq_pulse.controller import DriveLine, ReadoutLine
from cudaq_pulse.quantum_systems import PhysicalQudit


def _system():
    return pulse.quantum_system(
        name="transmons",
        qudits={
            i: PhysicalQudit(i, 5.0e9 + 1.0e8 * i, 0.0, 0.0, anharmonicity_hz=-2.5e8)
            for i in range(2)
        },
        clock_ghz=1.0,
    )


def _box(*extra):
    return pulse.Controller(
        clock_ghz=1.0,
        drive_lines=[
            DriveLine(0),
            DriveLine(1),
            DriveLine(0, name="ef", transition=(1, 2), amplitude_scale_rad_per_ns=0.08),
            *extra,
        ],
        readout_lines=[0, 1],
    )


@pulse.kernel
def ge_then_ef(q):
    ge = get_drive_line(q)
    drive(ge, gaussian(40, 0.5, 10))
    ef = get_drive_line(q, line="ef")
    sync(ge, ef)
    drive(ef, square(40, 0.5))


@pulse.kernel
def both(a, b):
    drive(get_drive_line(b), gaussian(40, 0.5, 10))
    drive(get_drive_line(a, line="ef"), square(40, 0.5))


def _same(program, restored):
    assert restored.qudits == program.qudits
    assert restored.schedule == program.schedule
    assert restored.export_to_controller() == program.export_to_controller()
    assert np.allclose(
        pulse.simulate(restored).density_matrix,
        pulse.simulate(program).density_matrix,
        atol=1e-12,
    )


@pytest.mark.parametrize(("kernel", "count"), [(ge_then_ef, 1), (both, 2)])
def test_a_program_on_a_named_line_loads_as_it_was_compiled(kernel, count):
    system, box = _system(), _box()
    program = pulse.compile(kernel, quantum_system=system, control_system=box).lower(
        *system.qudits[:count]
    )
    restored = pulse.load(
        program.mlir(),
        entry="main",
        qudits=[system.qudits[k] for k in program.qudits],
        control_system=box,
    )
    _same(program, restored)


def test_a_named_line_loads_with_what_the_line_states_not_the_module():
    # The module written for another line ef, on the qudit's own transition
    # at another Rabi scale, loads with the line of this control system.
    system = _system()
    other = pulse.Controller(
        clock_ghz=1.0,
        drive_lines=[
            DriveLine(0),
            DriveLine(1),
            DriveLine(0, name="ef", amplitude_scale_rad_per_ns=0.02),
        ],
        readout_lines=[0, 1],
    )
    written = pulse.compile(ge_then_ef, quantum_system=system, control_system=other).lower(
        system.qudits[0]
    )
    box = _box()
    program = pulse.compile(ge_then_ef, quantum_system=system, control_system=box).lower(
        system.qudits[0]
    )
    restored = pulse.load(
        written.mlir(), entry="main", qudits=[system.qudits[0]], control_system=box
    )
    _same(program, restored)


def test_a_named_line_on_a_transition_its_qudit_does_not_have_is_refused():
    system = _system()
    box = _box()
    text = (
        pulse.compile(ge_then_ef, quantum_system=system, control_system=box)
        .lower(system.qudits[0])
        .mlir()
    )
    far = pulse.Controller(
        clock_ghz=1.0,
        drive_lines=[
            DriveLine(0),
            DriveLine(1),
            DriveLine(0, name="ef", transition=(5, 6), amplitude_scale_rad_per_ns=0.08),
        ],
        readout_lines=[0, 1],
    )
    with pytest.raises(pulse.CompilationError) as compiled:
        pulse.compile(ge_then_ef, quantum_system=system, control_system=far).lower(system.qudits[0])
    with pytest.raises(pulse.CompilationError) as loaded:
        pulse.load(text, entry="main", qudits=[system.qudits[0]], control_system=far)
    assert str(compiled.value).splitlines()[0] in str(loaded.value)


def _three():
    return pulse.quantum_system(
        name="transmons",
        qudits={
            i: PhysicalQudit(i, 5.0e9 + 1.0e8 * i, 0.0, 0.0, anharmonicity_hz=-2.5e8)
            for i in range(3)
        },
        clock_ghz=1.0,
    )


@pulse.kernel
def beam_then_ef(a, b):
    drive(get_drive_line(b, line="beam"), square(40, 0.2))
    ge = get_drive_line(a)
    drive(ge, gaussian(40, 0.5, 10))
    ef = get_drive_line(a, line="ef")
    sync(ge, ef)
    drive(ef, square(40, 0.5))


@pulse.kernel
def read_f(q):
    ge = get_drive_line(q)
    drive(ge, gaussian(40, 0.5, 10))
    f = get_readout_line(q, line="f")
    sync(ge, f)
    readout(f, square(80, 0.05))


@pytest.mark.parametrize(
    ("kernel", "count", "box"),
    [
        # A named broadcast line beside each qudit's own line and a named ef
        # line, taken from a qudit that is not its lowest.
        (
            beam_then_ef,
            2,
            pulse.Controller(
                clock_ghz=1.0,
                drive_lines=[
                    DriveLine([0, 1, 2], broadcast=True, frequency_hz=5.1e9, name="beam"),
                    DriveLine(0),
                    DriveLine(1),
                    DriveLine(2),
                    DriveLine(0, name="ef", transition=(1, 2), amplitude_scale_rad_per_ns=0.08),
                ],
                readout_lines=[0, 1, 2],
            ),
        ),
        # A named readout line that tells the qudit's second excited state.
        (
            read_f,
            1,
            pulse.Controller(
                clock_ghz=1.0,
                drive_lines=[0, 1, 2],
                readout_lines=[
                    ReadoutLine(0),
                    ReadoutLine(1),
                    ReadoutLine(2),
                    ReadoutLine(0, name="f", transition=(1, 2)),
                ],
            ),
        ),
    ],
)
def test_a_broadcast_or_readout_named_line_loads_as_it_was_compiled(kernel, count, box):
    system = _three()
    program = pulse.compile(kernel, quantum_system=system, control_system=box).lower(
        *system.qudits[:count]
    )
    # Twice: the second load reads the lines the first one listed.
    for _ in range(2):
        restored = pulse.load(
            program.mlir(),
            entry="main",
            qudits=[system.qudits[k] for k in program.qudits],
            control_system=box,
        )
        _same(program, restored)
