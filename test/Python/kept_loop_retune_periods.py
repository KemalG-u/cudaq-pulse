# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck --strict-whitespace %s

# The program of issue #1319, kept: a frequency change in a loop inside a
# kept loop, a readout line busy every 40 cycles beside the drive line that
# repeats every 24. The change repeats with its drive line, at one time in
# each round of the loop inside, and the loop stays kept. Under alap the
# first round's drive starts later than the tone came into the loop: that
# round is taken off, its changes made where the tone came in. The exports
# of these programs against the loop written out are compared in
# tests/test_kept_loop_retune_places.py.

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tests.test_kept_loop_retune_places import INNER, _lowered  # noqa: E402

for policy in ("asap", "alap"):
    print(f"// CASE: {policy}")
    for line in _lowered(INNER, 0, policy).mlir().splitlines():
        if "scf.for" in line or "pulse.shift_frequency" in line:
            print(line.strip())

# CHECK-LABEL: // CASE: asap{{$}}
# CHECK-NEXT:  scf.for
# CHECK-NEXT:  scf.for
# CHECK-NEXT:  pulse.shift_frequency {{.*}}period_cycles = array<i64: 24, 0>, start_cycles = 0 : i64}>
# CHECK-NOT:   pulse.shift_frequency
# CHECK-LABEL: // CASE: alap{{$}}
# CHECK-NEXT:  scf.for
# CHECK-NEXT:  pulse.shift_frequency {{.*}}period_cycles = array<i64: 0>, start_cycles = 0 : i64}>
# CHECK-NEXT:  scf.for
# CHECK-NEXT:  scf.for
# CHECK-NEXT:  pulse.shift_frequency {{.*}}period_cycles = array<i64: 24, 0>, start_cycles = 56 : i64}>
# CHECK-NOT:   pulse.shift_frequency
