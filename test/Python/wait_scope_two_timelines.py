# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck --strict-whitespace %s

# Requests of two timelines over one link, in a loop of 200 rounds with a
# run-time wait: the loop is kept. Replaces, from
# tests/classical/test_wait_scope.py:
#   test_requests_of_two_timelines_over_one_link_stay_in_their_loop

import os
import sys
from pathlib import Path

import cudaq_pulse as pulse
from cudaq_pulse.classical import Link
from cudaq_pulse.quantum_systems._registry import ENV_VAR, register_quantum_system

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tests._handles import Q, ladder_target  # noqa: E402

# As tests/conftest.py does.
register_quantum_system("ladder", lambda arg: ladder_target(int(arg) if arg else 64))
os.environ[ENV_VAR] = "ladder:8192"
os.environ.setdefault("CUDAQ_PULSE_VERIFY", "1")

RO, BOUNDS = 200, (16, 4000)


def case(name, text):
    print(f"// CASE: {name}")
    print(text)


def _length(mode):
    def length(bits: pulse.Bits) -> float:
        return 100.0 + 50.0 * bits[0]

    return pulse.classical(length, name=f"length_{mode}", max_latency_ns=50, latency_mode=mode)


LENGTH = {"bounded": _length("bounded"), "blocking": _length("blocking")}


def _seen(bits: pulse.Bits) -> pulse.Bits:
    return [bits[0]]


SEEN = pulse.classical(_seen, name="seen", max_latency_ns=40, link=1)

system = pulse.ControlSystem(
    controllers=[pulse.Controller()],
    links={"host": Link(), "decoder": Link(slots=100_000)},
)


@pulse.kernel
def two(q, p, t, rounds: int):
    d = get_drive_line(q)
    s = get_readout_line(p)
    w = get_readout_line(t)
    m = readout(s, square(RO, 0.05))
    other = readout(w, square(RO - 20, 0.05))
    tau = LENGTH["bounded"].submit([m]).result()
    for _ in range(rounds):
        SEEN.submit([m]).result()
        wait(d, tau, bounds=BOUNDS)
        drive(d, square(40, 0.1))
        SEEN.submit([other]).result()
        wait(d, tau, bounds=BOUNDS)
        drive(d, square(40, 0.1))


rolled = pulse.compile(two, schedule="asap", unroll_threshold=0, control_system=system).lower(
    Q[0], Q[1], Q[2], 200
)
case("rolled", rolled.mlir())
# CHECK-LABEL: // CASE: rolled{{$}}
# CHECK:       scf.for
# CHECK-NOT:   scf.for
