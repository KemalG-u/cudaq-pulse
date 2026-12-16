# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck --strict-whitespace %s

# The pulse MLIR a GPU run of a two-qudit kernel lowers (a drive, a sync and
# a drive), built on the CPU. Replaces, from
# tests/runtime/test_full_pipeline_gpu.py:
#   test_full_pipeline_mlir

import sys
from pathlib import Path

import cudaq_pulse as pulse

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tests._handles import Q  # noqa: E402
from tests.runtime._lowering import pulse_mlir  # noqa: E402


@pulse.kernel
def my_kernel(q0, q1):
    d0 = get_drive_line(q0)
    d1 = get_drive_line(q1)
    wf = gaussian(40, 0.3, 10.0)
    drive(d0, wf)
    sync(d0, d1)
    drive(d1, wf)


mlir = pulse_mlir((my_kernel, Q[0], Q[1]), clock_ghz=2.0, qudit_freq_hz={0: 5.0e9, 1: 5.1e9})
for name in ("module", "main", "alloc", "line", "return"):
    print(f"// CASE: {name}")
    print(mlir)
# CHECK-LABEL: // CASE: module{{$}}
# CHECK:       module @
# CHECK-LABEL: // CASE: main{{$}}
# CHECK:       func.func @main()
# CHECK-LABEL: // CASE: alloc{{$}}
# CHECK:       pulse.qudit_alloc
# CHECK-LABEL: // CASE: line{{$}}
# CHECK:       pulse.get_drive_line
# CHECK-LABEL: // CASE: return{{$}}
# CHECK:       return
