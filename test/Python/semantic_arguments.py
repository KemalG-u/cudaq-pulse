# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck --strict-whitespace %s

# The values of a range loop, a branch on a measurement, and arguments that
# specialize the kernel. Replaces, from tests/test_semantic_regressions.py:
#   test_range_start_stop_step_values_are_preserved
#   test_compile_keeps_a_measurement_dependent_branch
#   test_an_unannotated_parameter_specializes_the_kernel
#   test_a_float_that_sets_a_duration_is_specialized_on

import os
import sys
from pathlib import Path

import cudaq_pulse as pulse
from cudaq_pulse.quantum_systems._registry import ENV_VAR, register_quantum_system

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tests._handles import Q, ladder_target  # noqa: E402

# As tests/conftest.py does.
register_quantum_system("ladder", lambda arg: ladder_target(int(arg) if arg else 64))
os.environ[ENV_VAR] = "ladder:8192"
os.environ.setdefault("CUDAQ_PULSE_VERIFY", "1")


def case(name, text):
    print(f"// CASE: {name}")
    print(text)


@pulse.kernel
def range_kernel(q):
    d = get_drive_line(q)
    for index in range(2, 9, 3):
        shift_phase(d.tone, float(index))
    drive(d, square(8, 0.1))


@pulse.kernel
def branch_kernel(q):
    line = get_readout_line(q)
    result = readout(line, square(10, 0.2))
    if result:
        wait(line, 10)


@pulse.kernel
def unannotated(q, tau):
    line = get_drive_line(q)
    wait(line, tau)


@pulse.kernel
def float_duration(q, sigma: float, delay: int):
    line = get_drive_line(q)
    waveform = gaussian(int(4 * sigma), 0.2, sigma)
    drive(line, waveform)
    wait(line, delay * 2 + 1)


text = pulse.compile(range_kernel, passes=()).lower(Q[0]).mlir()
case("range_phases", text)
# CHECK-LABEL: // CASE: range_phases{{$}}
# CHECK-COUNT-3: pulse.shift_phase
# CHECK-NOT:   pulse.shift_phase
case("range_values", text)
# CHECK-LABEL: // CASE: range_values{{$}}
# CHECK-DAG:   2.000000e+00
# CHECK-DAG:   5.000000e+00
# CHECK-DAG:   8.000000e+00

case("measured_branch", branch_kernel.lower(Q[0]).mlir())
# CHECK-LABEL: // CASE: measured_branch{{$}}
# CHECK-DAG:   pulse.is_set
# CHECK-DAG:   scf.if

text = pulse.compile(unannotated).lower(Q[0], tau=17).mlir()
case("unannotated_not", text)
# CHECK-LABEL: // CASE: unannotated_not{{$}}
# CHECK-NOT:   %arg0
case("unannotated_wait", text)
# CHECK-LABEL: // CASE: unannotated_wait{{$}}
# CHECK:       duration_cycles = 17
# CHECK-NOT:   duration_cycles = 17

text = pulse.compile(float_duration, schedule="asap").lower(Q[0], sigma=5.0, delay=7).mlir()
case("float_duration", text)
# CHECK-LABEL: // CASE: float_duration{{$}}
# CHECK:       duration_cycles = 15
