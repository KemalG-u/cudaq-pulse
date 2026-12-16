# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck --strict-whitespace %s

# A call with a reaction time in each of 20 000 rounds of a loop stays a
# rolled loop. Replaces, from tests/test_timing_budgets.py (its IR check):
#   test_a_reaction_time_is_checked_once_per_call_not_once_per_iteration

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


def responder(reaction_deadline_ns: float, max_latency_ns: float = 400.0, name: str = "react"):
    @pulse.classical(
        max_latency_ns=max_latency_ns, reaction_deadline_ns=reaction_deadline_ns, name=name
    )
    def respond(m: pulse.Bits) -> pulse.Bits:
        return [m[0]]

    return respond


def reacting(respond, rounds: int = 1):
    @pulse.kernel(unroll_threshold=0)
    def run(q):
        d = get_drive_line(q)
        r = get_readout_line(q)
        for _ in range(rounds):
            m = readout(r, square(100, 0.05))
            if respond.submit([m]).result()[0]:
                drive(d, gaussian(40, 0.1, 10.0))

    return run


print("// CASE: rolled")
print(reacting(responder(2000.0), rounds=20_000).lower(Q[0]).mlir())

# CHECK-LABEL: // CASE: rolled{{$}}
# CHECK:       scf.for
