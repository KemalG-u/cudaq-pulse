# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck --strict-whitespace %s

# A loop of 40 rounds that calls a kernel on a named line (ef) and one that
# calls a kernel on a broadcast line (raman), kept and written out.
# Replaces, from tests/test_named_lines.py (its IR checks):
#   test_a_kept_loop_of_a_called_kernel_equals_its_rounds_written_out

import cudaq_pulse as pulse
from cudaq_pulse.controller import DriveLine
from cudaq_pulse.quantum_systems.base import DragPulse

EF = DriveLine(0, name="ef", transition=(1, 2), amplitude_scale_rad_per_ns=0.08)
X90 = DragPulse(duration_ns=40.0, sigma_ns=10.0, amplitude=0.2)


def _qutrit(*lines):
    control = pulse.ControlSystem(
        controllers=[pulse.Controller(drive_lines=list(lines), readout_lines=[0])]
    )
    return pulse.quantum_system("transmon_surface17", layout=[0], control_system=control)


def _beam(*lines):
    control = pulse.ControlSystem(
        controllers=[pulse.Controller(drive_lines=list(lines), readout_lines=[0, 1, 2])]
    )
    return pulse.quantum_system("transmon_surface17", layout=[0, 1, 2], control_system=control)


QPU = _qutrit(DriveLine(0, name="ge"), EF)
BEAM = _beam(
    DriveLine(
        [0, 1, 2],
        broadcast=True,
        frequency_hz=5.0e9,
        name="raman",
        calibrations={pulse.gates.X90: X90},
    )
)


@pulse.kernel
def global_y90():
    raman = get_drive_line(line="raman")
    drive(raman, raman.get_calibration(pulse.gates.Y90))


@pulse.kernel
def ef_pulse(amplitude: float):
    ef = get_drive_line(line="ef")
    drive(ef, square(16, amplitude))
    shift_phase(ef.tone, 0.25)


@pulse.kernel
def rolled(q):
    ge = get_drive_line(q, line="ge")
    ef = get_drive_line(q, line="ef")
    for _ in range(40):
        drive(ge, gaussian(8, 0.1, 2.0))
        sync(ge, ef)
        ef_pulse(0.2)
        sync(ef, ge)


@pulse.kernel
def beam_rolled(a):
    for _ in range(40):
        global_y90()


def case(name, text):
    print(f"// CASE: {name}")
    print(text)


q = QPU.qudits[0]
case("ef_kept", pulse.compile(rolled, quantum_system=QPU).lower(q).mlir())
case(
    "ef_written_out",
    pulse.compile(rolled, quantum_system=QPU, unroll_threshold=10_000).lower(q).mlir(),
)
a = BEAM.qudits[0]
case("beam_kept", pulse.compile(beam_rolled, quantum_system=BEAM).lower(a).mlir())
case(
    "beam_written_out",
    pulse.compile(beam_rolled, quantum_system=BEAM, unroll_threshold=10_000).lower(a).mlir(),
)

# CHECK-LABEL: // CASE: ef_kept{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: ef_written_out{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: beam_kept{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: beam_written_out{{$}}
# CHECK-NOT:   scf.for
