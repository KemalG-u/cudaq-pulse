# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck --strict-whitespace %s

# A quadrature drive (a square pulse after a pi/2 phase shift) lowered as a
# GPU run lowers it; it compiles without a GPU. Replaces, from
# tests/runtime/test_iq_modulation_gpu.py:
#   test_iq_modulation_mlir_structure

import math
import os
import sys
from pathlib import Path

import cudaq_pulse as pulse

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tests._handles import Q  # noqa: E402
from tests.runtime._lowering import pulse_mlir  # noqa: E402

os.environ.setdefault("CUDAQ_PULSE_VERIFY", "1")


@pulse.kernel
def q_drive(q0):
    d0 = get_drive_line(q0)
    shift_phase(d0.tone, math.pi / 2)
    drive(d0, square(40, math.pi / 20.0))


print("// CASE: quadrature")
print(pulse_mlir((q_drive, Q[0]), clock_ghz=2.0, qudit_freq_hz={0: 5.0e9}))
# CHECK-LABEL: // CASE: quadrature{{$}}
# CHECK:       pulse.square
