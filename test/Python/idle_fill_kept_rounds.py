# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck --strict-whitespace %s

# An idle window in each of 1000 rounds of a loop, filled by a kernel that
# drives another qudit's drive line: the loop stays kept. Replaces, from
# tests/test_idle_fill_other_lines.py (its IR check):
#   test_a_window_in_a_kept_loop_is_filled_in_every_round_and_the_loop_stays_kept

import os
import sys
from pathlib import Path

import cudaq_pulse as pulse
from cudaq_pulse.quantum_systems._registry import ENV_VAR, register_quantum_system

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tests._handles import Q, ladder_target  # noqa: E402

# The process quantum system of the suite (tests/conftest.py).
register_quantum_system("ladder", lambda arg: ladder_target(int(arg) if arg else 64))
os.environ[ENV_VAR] = "ladder:8192"
os.environ.setdefault("CUDAQ_PULSE_VERIFY", "1")

NEXT = {Q[0]: Q[1], Q[1]: Q[1], Q[2]: Q[1]}


@pulse.kernel
def hold(q, window):
    drive(get_drive_line(q), square(100, 0.05))
    drive(get_drive_line(NEXT[q]), square(200, 0.2))


@pulse.kernel
def rounds(a, b, c, n: int):
    da = get_drive_line(a)
    db = get_drive_line(b)
    dc = get_drive_line(c)
    for _ in range(n):
        drive(da, square(40, 0.1))
        drive(db, square(40, 0.1))
        drive(dc, square(400, 0.1))
        sync(da, db, dc)


rule = pulse.IdleReplacement(hold, threshold=100, qudits=[Q[0]])
program = pulse.compile(rounds, schedule="asap").replace_idle(rule).lower(Q[0], Q[1], Q[2], 1000)
print("// CASE: rounds")
print(program.mlir())

# CHECK-LABEL: // CASE: rounds{{$}}
# CHECK:       scf.for
