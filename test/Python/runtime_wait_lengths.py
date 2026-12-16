# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck --strict-whitespace %s

# Waits whose length a float argument sets: one module that rounds the
# length, a call that binds it, a rolled CPMG train. Replaces, from
# tests/kernel/test_runtime_wait.py:
#   test_a_cpmg_train_uses_one_half_length_around_a_rolled_loop
#   test_the_module_rounds_and_the_call_binds
#   test_a_bound_call_lowers_to_llvm_and_the_generic_module_does_not

import os
import sys
from pathlib import Path

import cudaq_pulse as pulse
from cudaq_pulse.quantum_systems._registry import ENV_VAR, register_quantum_system

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tests._handles import Q, ladder_target  # noqa: E402

# As tests/conftest.py does.
register_quantum_system("ladder", lambda arg: ladder_target(int(arg) if arg else 64))
os.environ[ENV_VAR] = "ladder:8192"
os.environ.setdefault("CUDAQ_PULSE_VERIFY", "1")


def case(name, text):
    print(f"// CASE: {name}")
    print(text)


def t1(q, tau: float):
    d = get_drive_line(q)
    r = get_readout_line(q)
    drive(d, square(40, 0.5))
    wait(d, tau)
    sync(d, r)
    readout(r, square(200, 0.05))


def cpmg(q, tau: float):
    d = get_drive_line(q)
    half = tau / 2
    drive(d, gaussian(40, 0.25, 10.0))
    wait(d, half)
    for _ in range(6):
        drive(d, gaussian(40, 0.5, 10.0))
        wait(d, tau)
    drive(d, gaussian(40, 0.5, 10.0))
    wait(d, half)
    drive(d, gaussian(40, 0.25, 10.0))


@pulse.kernel
def bound_call(q, tau: float):
    d = get_drive_line(q)
    drive(d, square(40, 0.5))
    wait(d, tau)
    drive(d, square(40, 0.5))


case("cpmg", pulse.compile(pulse.kernel(cpmg)).lower(Q[0], 80.0).generic.mlir())
# CHECK-LABEL: // CASE: cpmg{{$}}
# CHECK:       scf.for

lowered = pulse.compile(pulse.kernel(t1)).lower(Q[0], 7.4)
case("rounds_generic", lowered.generic.mlir())
# CHECK-LABEL: // CASE: rounds_generic{{$}}
# CHECK-DAG:   %arg0: f64
# CHECK-DAG:   arith.fptosi
# CHECK-DAG:   pulse.variable_wait
# CHECK-DAG:   pulse.min_cycles = 0
bound = lowered.mlir()
case("rounds_bound_not", bound)
# CHECK-LABEL: // CASE: rounds_bound_not{{$}}
# CHECK-NOT:   %arg0
case("rounds_bound", bound)
# CHECK-LABEL: // CASE: rounds_bound{{$}}
# CHECK:       duration_cycles = 7 : i64, start_cycles = 40 : i64}> {pulse.min_cycles = 0

case("bound_llvm", pulse.compile(bound_call).lower(Q[0], 120.0).mlir("llvm"))
# CHECK-LABEL: // CASE: bound_llvm{{$}}
# CHECK:       llvm.func
