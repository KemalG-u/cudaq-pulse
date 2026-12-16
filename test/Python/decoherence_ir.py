# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck %s

# A pi pulse then a wait, as the GPU decoherence tests run it, lowers to
# pulse MLIR with its square pulse and its wait (tracing only, no GPU).
# Replaces test_decoherence_mlir_structure
# (tests/runtime/test_decoherence_gpu.py).

import math

import cudaq_pulse as pulse
from cudaq_pulse.quantum_systems import PhysicalQudit

# tests/runtime/_lowering.py's frequency_target({0: 5.0e9}, 2.0).
target = pulse.quantum_system(
    name="frequencies",
    qudits={0: PhysicalQudit(0, 5.0e9, 50.0, 30.0, anharmonicity_hz=-300e6)},
    clock_ghz=2.0,
)
EVOLVE_PASSES = (
    "verify",
    "fold_constants",
    "remove_unused",
    "merge_waits",
    "simplify_control_flow",
    "fold_phases",
    "fuse_pulses",
)


@pulse.kernel
def pi_pulse_then_wait(q0):
    d0 = get_drive_line(q0)
    drive(d0, square(40, math.pi / 20.0))
    wait(d0, 1000)


print("// CASE: square")
text = pulse.compile(pi_pulse_then_wait, passes=EVOLVE_PASSES).lower(target.qudits[0]).mlir()
print(text)
print("// CASE: wait")
print(text)
print("// END")

# CHECK-LABEL: // CASE: square
# CHECK:       pulse.square
# CHECK-LABEL: // CASE: wait
# CHECK:       pulse.wait
# CHECK-LABEL: // END
