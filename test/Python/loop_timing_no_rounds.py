# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck --strict-whitespace %s

# A loop of no rounds is no loop, even where every loop is kept. Replaces,
# from tests/test_loop_timing.py:
#   test_a_loop_of_no_rounds_holds_no_line

import os
import sys
from pathlib import Path

import cudaq_pulse as pulse
from cudaq_pulse.ops import drive, get_drive_line, square
from cudaq_pulse.quantum_systems._registry import ENV_VAR, register_quantum_system

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tests._handles import ladder_target  # noqa: E402

# As tests/conftest.py does.
register_quantum_system("ladder", lambda arg: ladder_target(int(arg) if arg else 64))
os.environ[ENV_VAR] = "ladder:8192"
os.environ.setdefault("CUDAQ_PULSE_VERIFY", "1")


def case(name, text):
    print(f"// CASE: {name}")
    print(text)


system = pulse.quantum_system("transmon_surface17")


@pulse.kernel(unroll_threshold=0)
def none(a):
    d = get_drive_line(a)
    for _ in range(0):
        pulse.round_period(72)
        drive(d, square(40, 0.25))
    drive(d, square(16, 0.1))


program = pulse.compile(none, quantum_system=system, schedule="asap").lower(system.qudits[0])
case("no_rounds", program.mlir())
# CHECK-LABEL: // CASE: no_rounds{{$}}
# CHECK-NOT:   scf.for
