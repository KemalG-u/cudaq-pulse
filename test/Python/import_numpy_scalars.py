# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck --strict-whitespace %s

# Drives on waveforms given numpy scalars and arrays. Replaces the IR checks
# of, from tests/test_import.py:
#   test_numpy_scalars_and_arrays_are_accepted_without_numpy_in_the_tracer

import sys
from pathlib import Path

import cudaq_pulse as pulse
import numpy as np
from cudaq_pulse.ops import custom_samples

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tests._handles import Q  # noqa: E402


@pulse.kernel
def k(q):
    d = get_drive_line(q)
    drive(d, square(np.int64(40), np.float64(0.1)))
    drive(d, square(40, np.complex128(0.1 + 0.2j)))
    drive(d, square(40, np.array([0.1, 0.2])))
    drive(d, gaussian(np.int32(40), np.float32(0.25), 10.0))
    drive(d, custom_samples(np.linspace(0.0, 0.1, 8)))


text = pulse.compile(k, passes=()).lower(Q[0]).mlir()
print("// CASE: numpy")
print(text)
print("// CASE: numpy_complex")
print(text)

# CHECK-LABEL: // CASE: numpy{{$}}
# CHECK-COUNT-5: = pulse.drive{{ }}
# CHECK-NOT:   = pulse.drive{{ }}

# CHECK-LABEL: // CASE: numpy_complex{{$}}
# CHECK:       2.000000e-01
