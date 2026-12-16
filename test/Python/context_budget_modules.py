# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck --strict-whitespace %s

# Modules built under a limit of two modules a context, most of them in a
# context since retired, stay usable. Replaces the IR check of, from
# tests/test_context_budget.py:
#   test_a_module_limit_retires_the_context

import os
import sys
from pathlib import Path

import cudaq_pulse as pulse

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tests._handles import Q  # noqa: E402

os.environ.pop("CUDAQ_PULSE_CONTEXT_MAX_WORDS", None)
os.environ["CUDAQ_PULSE_CONTEXT_MAX_MODULES"] = "2"


@pulse.kernel
def _pulse(q0):
    d0 = get_drive_line(q0)
    drive(d0, square(16, 0.1))


def _compile():
    # Every call builds a module: a cached specialization would not.
    _pulse.cache_clear()
    return _pulse.lower(Q[0])


_compile()
kept = [_compile() for _ in range(6)]
for i, compiled in enumerate(kept):
    print(f"// CASE: kept_{i}")
    print(compiled.mlir())

# CHECK-LABEL: // CASE: kept_0{{$}}
# CHECK:       pulse.drive

# CHECK-LABEL: // CASE: kept_1{{$}}
# CHECK:       pulse.drive

# CHECK-LABEL: // CASE: kept_2{{$}}
# CHECK:       pulse.drive

# CHECK-LABEL: // CASE: kept_3{{$}}
# CHECK:       pulse.drive

# CHECK-LABEL: // CASE: kept_4{{$}}
# CHECK:       pulse.drive

# CHECK-LABEL: // CASE: kept_5{{$}}
# CHECK:       pulse.drive
