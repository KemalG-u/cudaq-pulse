# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck --strict-whitespace %s

# Programs whose timing cannot move (a fixed wait and a bounded float wait;
# an answer used as an amplitude) carry no break site. Replaces, from
# tests/test_timing_break_errors.py:
#   test_a_program_whose_timing_cannot_move_carries_no_number

import os
import sys
from pathlib import Path

import cudaq_pulse as pulse
from cudaq_pulse import ControlSystem
from cudaq_pulse.quantum_systems._registry import ENV_VAR, register_quantum_system

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tests._handles import Q, ladder_target  # noqa: E402

# As tests/conftest.py does.
register_quantum_system("ladder", lambda arg: ladder_target(int(arg) if arg else 64))
os.environ[ENV_VAR] = "ladder:8192"
os.environ.setdefault("CUDAQ_PULSE_VERIFY", "1")

LINKS = {"fb": pulse.Link(fixed_ns=4, feedback_ns=8)}
SYSTEM = ControlSystem(links=LINKS)


def case(name, text):
    print(f"// CASE: {name}")
    print(text)


@pulse.classical(link="fb", max_latency_ns=200)
def next_wait(bits: pulse.Bits) -> float:
    return 40.0 if bits[0] else 80.0


def _lowered(kernel, *values, system=SYSTEM, **options):
    return pulse.compile(kernel, control_system=system, **options).lower(Q[0], Q[1], *values)


@pulse.kernel
def fixed_and_bound_waits(a, b, tau: float):
    da = get_drive_line(a)
    db = get_drive_line(b)
    wait(da, 100 * pulse.ns)
    wait(db, tau * pulse.ns, bounds=(10 * pulse.ns, 300 * pulse.ns))
    sync(da, db)
    drive(db, square(40 * pulse.ns, 0.2))


@pulse.kernel
def bounded_answer(a, b):
    db = get_drive_line(b)
    rb = get_readout_line(b)
    m = readout(rb, square(400 * pulse.ns, 0.05))
    amplitude = next_wait.submit([m]).result()
    sync(db, rb)
    drive(db, square(40 * pulse.ns, amplitude / 1000))


case("fixed_and_bound_waits", _lowered(fixed_and_bound_waits, 100.0).mlir())
# CHECK-LABEL: // CASE: fixed_and_bound_waits{{$}}
# CHECK-NOT:   pulse.break_site
case("bounded_answer", _lowered(bounded_answer).mlir())
# CHECK-LABEL: // CASE: bounded_answer{{$}}
# CHECK-NOT:   pulse.break_site
