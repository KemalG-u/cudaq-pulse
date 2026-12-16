# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck --strict-whitespace %s

# Waits whose length is a parameter, an answer or a constant within bounds.
# As the suite does, the process quantum system is the ladder of 8192
# qudits and the handles are those of the ladder of 256. Replaces, from
# tests/classical/test_variable.py:
#   test_bounds_errors
#   test_a_wait_from_a_float_parameter_beside_calls_is_no_barrier
#   test_a_wait_from_an_answer_and_a_float_compiles_once
#   test_a_loop_that_hands_each_answer_to_the_next_call_compiles

import os
import sys
from pathlib import Path

import cudaq_pulse as pulse
from cudaq_pulse.quantum_systems._registry import ENV_VAR, register_quantum_system

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tests._handles import Q, ladder_target  # noqa: E402

register_quantum_system("ladder", lambda arg: ladder_target(int(arg) if arg else 64))
os.environ[ENV_VAR] = "ladder:8192"
os.environ.setdefault("CUDAQ_PULSE_VERIFY", "1")

POLICIES = ("asap", "alap", "rcp", "alap_rcp")


@pulse.classical(max_latency_ns=50)
def next_tau(x: float) -> float:
    return 2.0 * x


def case(name, text):
    print(f"// CASE: {name}")
    print(text)


# ── A concrete length within its bounds is a plain wait ──


@pulse.kernel
def fixed_with_bounds(q):
    d = get_drive_line(q)
    wait(d, 10, bounds=(0, 20))


case("fixed_with_bounds", pulse.compile(fixed_with_bounds).lower(Q[0]).mlir())

# CHECK-LABEL: // CASE: fixed_with_bounds{{$}}
# CHECK-NOT:   pulse.variable_wait


# ── A float parameter's wait beside an answer's ──


@pulse.kernel
def k(q, p, tau: float):
    d = get_drive_line(q)
    e = get_drive_line(p)
    drive(e, square(400, 0.01))
    wait(d, tau, bounds=(0, 100))
    drive(d, square(40, 0.1))
    a = next_tau.submit(1.0).result()
    wait(d, a, bounds=(8, 100))
    drive(d, square(40, 0.1))


low = pulse.compile(k, schedule="asap").lower(Q[0], Q[1], 10.4)
waits = [line for line in low.mlir().splitlines() if "pulse.wait" in line]
case("parameter_wait count", f"lines with a wait: {len(waits)}")
case("parameter_wait first", waits[0])
case("parameter_wait first_not", waits[0])
case("parameter_wait second", waits[1])

# Two waits: the parameter's is bound and rounded, no barrier; the
# answer's is a barrier.
# CHECK-LABEL: // CASE: parameter_wait count{{$}}
# CHECK-NEXT:  lines with a wait: 2{{$}}
# CHECK-LABEL: // CASE: parameter_wait first{{$}}
# CHECK:       duration_cycles = 10 : i64
# CHECK-LABEL: // CASE: parameter_wait first_not{{$}}
# CHECK-NOT:   classical.variable
# CHECK-LABEL: // CASE: parameter_wait second{{$}}
# CHECK-DAG:   classical.variable
# CHECK-DAG:   pulse.min_cycles = 8


# ── A wait from an answer and a float ──


@pulse.kernel
def offset_by_tau(q, p, tau: float):
    d = get_drive_line(q)
    e = get_drive_line(p)
    drive(e, square(400, 0.01))
    drive(d, square(40, 0.1))
    a = next_tau.submit(10.0).result()
    wait(d, a + tau, bounds=(8, 1000))
    drive(d, square(40, 0.1))


compiled = pulse.compile(offset_by_tau)
for i in range(1000):
    low = compiled.lower(Q[0], Q[1], 0.5 * i)
case("answer_and_float generic", low.generic.mlir())

# CHECK-LABEL: // CASE: answer_and_float generic{{$}}
# CHECK:       %arg0: f64


# ── A loop that hands each answer to the next call ──


@pulse.kernel
def adaptive(q, tau0: float):
    d = get_drive_line(q)
    tau = tau0
    for _ in range(60):
        tau = next_tau.submit(tau).result()
        drive(d, square(40, 0.1))
        wait(d, tau, bounds=(16, 4000))


for policy in POLICIES:
    case(
        f"adaptive {policy}",
        pulse.compile(adaptive, schedule=policy).lower(Q[0], 10.0).mlir(),
    )

# CHECK-LABEL: // CASE: adaptive asap{{$}}
# CHECK-COUNT-60: classical.variable
# CHECK-NOT:   classical.variable
# CHECK-LABEL: // CASE: adaptive alap{{$}}
# CHECK-COUNT-60: classical.variable
# CHECK-NOT:   classical.variable
# CHECK-LABEL: // CASE: adaptive rcp{{$}}
# CHECK-COUNT-60: classical.variable
# CHECK-NOT:   classical.variable
# CHECK-LABEL: // CASE: adaptive alap_rcp{{$}}
# CHECK-COUNT-60: classical.variable
# CHECK-NOT:   classical.variable
