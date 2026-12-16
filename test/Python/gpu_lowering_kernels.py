# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck --strict-whitespace %s

# The pulse MLIR the GPU tests' kernels lower to (compiled and lowered on
# the CPU; tests/runtime/_lowering.py's pulse_mlir). Replaces, from
# tests/runtime/test_t1_decay_gpu.py and test_frame_operations_gpu.py:
#   test_t1_mlir_structure
#   test_frame_operations_mlir_structure

import math
import sys
from pathlib import Path

import cudaq_pulse as pulse

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tests._handles import Q  # noqa: E402
from tests.runtime._lowering import pulse_mlir  # noqa: E402


@pulse.kernel
def t1_decay(q0):
    d0 = get_drive_line(q0)
    # A pi pulse to |1>, then a wait for the decay.
    pi_pulse = gaussian(40, 0.5, 10.0)
    drive(d0, pi_pulse)
    wait(d0, 1000)


print("// CASE: t1_decay")
print(pulse_mlir((t1_decay, Q[0]), clock_ghz=2.0, qudit_freq_hz={0: 5.0e9}))

# CHECK-LABEL: // CASE: t1_decay{{$}}
# CHECK-DAG:   pulse.gaussian
# CHECK-DAG:   pulse.wait
# CHECK-DAG:   arith.constant 1000 : i64


@pulse.kernel
def phased(q0):
    d0 = get_drive_line(q0)
    shift_phase(d0.tone, math.pi / 2)
    drive(d0, square(40, math.pi / 20.0))


# The pytest asked for pulse.shift_phase or "phase": "phase" holds either.
print("// CASE: phased")
print(pulse_mlir((phased, Q[0]), clock_ghz=2.0, qudit_freq_hz={0: 5.0e9}))

# CHECK-LABEL: // CASE: phased{{$}}
# CHECK:       phase
