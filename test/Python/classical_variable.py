# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck %s

# A wait whose length comes from a classical answer is a variable wait: with
# its bounds, the float answer rounded to the nearest cycle ((x + 0.5) cast
# to an integer); an integer answer with no bounds has a lowest length of 0
# and no highest. Replaces test_a_wait_from_an_answer_is_a_variable_wait and
# test_integer_answers_and_no_bounds (tests/classical/test_variable.py). As
# the suite does, the process quantum system is the ladder of 8192 qudits
# and the handles are those of the ladder of 256 (tests/conftest.py,
# tests/_handles.py).

import os

import cudaq_pulse as pulse
from cudaq_pulse.quantum_systems import PhysicalQudit
from cudaq_pulse.quantum_systems._registry import ENV_VAR, register_quantum_system


def ladder_target(n: int) -> pulse.QuantumSystem:
    return pulse.quantum_system(
        name=f"ladder:{n}",
        qudits={
            i: PhysicalQudit(i, 5.0e9 + 1.0e8 * i, 50.0, 30.0, anharmonicity_hz=-300e6)
            for i in range(n)
        },
    )


register_quantum_system("ladder", lambda arg: ladder_target(int(arg) if arg else 64))
os.environ[ENV_VAR] = "ladder:8192"
os.environ.setdefault("CUDAQ_PULSE_VERIFY", "1")
Q = ladder_target(256).qudits


@pulse.classical(max_latency_ns=50)
def next_tau(x: float) -> float:
    return 2.0 * x


@pulse.classical(max_latency_ns=50)
def tau_index(bits: pulse.Bits) -> int:
    return 10 * bits[0]


@pulse.kernel
def single(q, tau0: float):
    d = get_drive_line(q)
    tau = next_tau.submit(tau0).result()
    drive(d, square(40, 0.1))
    wait(d, tau, bounds=(16, 4000))
    drive(d, square(40, 0.1))


@pulse.kernel
def integer(q):
    d = get_drive_line(q)
    r = get_readout_line(q)
    n = tau_index.submit([readout(r, square(100, 0.05))]).result()
    wait(d, n)
    drive(d, square(40, 0.1))


text = pulse.compile(single).lower(Q[0], 10.0).mlir()
print("// CASE: float answer")
print(text)
print("// CASE: float answer rounded")
print(text)
print("// CASE: integer answer")
print(pulse.compile(integer).lower(Q[0]).mlir())
print("// END")

# CHECK-LABEL: // CASE: float answer
# CHECK:       pulse.wait {{.*}}classical.variable, {{.*}}pulse.max_cycles = 4000 : i64, pulse.min_cycles = 16 : i64, pulse.variable_wait
# CHECK-LABEL: // CASE: float answer rounded
# CHECK-DAG:   arith.addf
# CHECK-DAG:   arith.fptosi
# CHECK-LABEL: // CASE: integer answer
# CHECK-NOT:   pulse.max_cycles
# CHECK:       classical.variable, {{.*}}pulse.min_cycles = 0 : i64, pulse.variable_wait
# CHECK-NOT:   pulse.max_cycles
# CHECK-LABEL: // END
