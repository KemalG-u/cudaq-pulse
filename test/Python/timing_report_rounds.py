# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck --strict-whitespace %s

# Rounds of a loop whose wait is an answer, kept as a loop at threshold 0
# and written out at 1000. Replaces the IR check of, from
# tests/test_timing_report.py:
#   test_the_rounds_of_a_loop_are_one_break_with_their_trips

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tests.test_timing_report import _lowered, rounds  # noqa: E402

for name, threshold in (("rolled", 0), ("written_out", 1000)):
    print(f"// CASE: {name}")
    print(_lowered(rounds, 3, unroll_threshold=threshold).mlir())

# CHECK-LABEL: // CASE: rolled{{$}}
# CHECK:       scf.for

# CHECK-LABEL: // CASE: written_out{{$}}
# CHECK-NOT:   scf.for
