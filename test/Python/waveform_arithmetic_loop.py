# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck --strict-whitespace %s

# A loop of four sums of two gaussians, each followed by a wait: the loop is
# kept. Replaces, from tests/runtime/test_waveform_arithmetic.py:
#   test_retained_loop_of_sums_lowers_like_its_unrolling

import sys
from pathlib import Path

import cudaq_pulse as pulse

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tests._handles import Q  # noqa: E402


@pulse.kernel
def rolled(q0):
    d0 = get_drive_line(q0)
    for _ in range(4):
        drive(d0, wf_add(gaussian(40, 0.02, 10.0), gaussian(40, 0.03, 8.0)))
        wait(d0, 20)


print("// CASE: rolled")
print(rolled.lower(Q[0]).mlir())
# CHECK-LABEL: // CASE: rolled{{$}}
# CHECK:       scf.for
