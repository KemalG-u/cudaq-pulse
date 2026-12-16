# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck --strict-whitespace %s

# Loops and measurement branches the packed compile keeps: a DD loop of the
# kernel corpus (tests/kernel/ir_corpus.py) of 1, 8 and 512 rounds holds one
# drive, and a readout's branch one scf.if. Replaces, from
# tests/test_frontend_features.py, the module checks of:
#   test_compile_retains_loops_in_the_packed_program
#   test_compile_retains_a_measurement_branch

import os
import sys
from pathlib import Path

import cudaq_pulse as pulse
from cudaq_pulse.quantum_systems._registry import ENV_VAR, register_quantum_system

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tests._handles import Q, ladder_target  # noqa: E402
from tests.kernel.ir_corpus import dd_loop  # noqa: E402

# As the suite does, the process quantum system is the ladder of 8192 qudits.
register_quantum_system("ladder", lambda arg: ladder_target(int(arg) if arg else 64))
os.environ[ENV_VAR] = "ladder:8192"
os.environ.setdefault("CUDAQ_PULSE_VERIFY", "1")


def case(name, text):
    print(f"// CASE: {name}")
    print(text)


for n in (1, 8, 512):
    case(
        f"dd_loop_{n}", pulse.compile(dd_loop(n), passes=(), unroll_threshold=0).lower(Q[0]).mlir()
    )

# CHECK-LABEL: // CASE: dd_loop_1{{$}}
# CHECK:       = pulse.drive{{ }}
# CHECK-NOT:   = pulse.drive{{ }}
# CHECK-LABEL: // CASE: dd_loop_8{{$}}
# CHECK:       = pulse.drive{{ }}
# CHECK-NOT:   = pulse.drive{{ }}
# CHECK-LABEL: // CASE: dd_loop_512{{$}}
# CHECK:       = pulse.drive{{ }}
# CHECK-NOT:   = pulse.drive{{ }}


@pulse.kernel
def k(q0):
    r0 = get_readout_line(q0)
    bit = readout(r0, square(10, 0.2))
    if bit:
        wait(r0, 10)


case("measurement_branch", k.lower(Q[0]).mlir())

# CHECK-LABEL: // CASE: measurement_branch{{$}}
# CHECK:       scf.if
# CHECK-NOT:   scf.if
