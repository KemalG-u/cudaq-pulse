# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck --strict-whitespace %s

# Small kernels through the whole compile, and one lowered on to the LLVM
# dialect. Replaces, from tests/test_e2e.py:
#   test_single_qudit_full_pipeline
#   test_full_lowering_reaches_llvm_dialect
#   test_two_qudit_full_pipeline
#   test_loop_full_pipeline
#   test_scheduling_pipeline

import math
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


@pulse.kernel
def single(q):
    d = get_drive_line(q)
    shift_phase(d.tone, math.pi / 4)
    wf = gaussian(40, 0.3, 10.0)
    drive(d, wf)
    shift_phase(d.tone, math.pi / 4)
    wf2 = gaussian(40, 0.3, 10.0)
    drive(d, wf2)


@pulse.kernel
def to_llvm(q):
    drive_line = get_drive_line(q)
    drive(drive_line, gaussian(8, 0.2, 2.0))


@pulse.kernel
def two(q0, q1):
    d0 = get_drive_line(q0)
    d1 = get_drive_line(q1)
    wf = gaussian(40, 0.3, 10.0)
    drive(d0, wf)
    sync(d0, d1)
    drive(d1, wf)


@pulse.kernel
def looped(q):
    d = get_drive_line(q)
    for _ in range(5):
        wf = gaussian(40, 0.3, 10.0)
        drive(d, wf)
        wait(d, 20)


@pulse.kernel
def alap(q0, q1):
    d0 = get_drive_line(q0)
    d1 = get_drive_line(q1)
    wf = gaussian(40, 0.3, 10.0)
    drive(d0, wf)
    drive(d1, wf)


case("single_qudit", single.lower(Q[0]).mlir())
# CHECK-LABEL: // CASE: single_qudit{{$}}
# CHECK:       pulse.drive

ck = to_llvm.lower(Q[0])
llvm_ir = ck.mlir("llvm")
case("llvm", llvm_ir)
# CHECK-LABEL: // CASE: llvm{{$}}
# CHECK-DAG:   llvm.func @main
# CHECK-DAG:   llvm.call @cudm_init
# CHECK-DAG:   llvm.call @cudm_evolve
# CHECK-DAG:   llvm.call @cudm_state_capture
# No line indented four spaces holds an op of these dialects.
case("llvm_not", llvm_ir)
# CHECK-LABEL: // CASE: llvm_not{{$}}
# CHECK-NOT:   {{^}}    pulse.
# CHECK-NOT:   {{^}}    qop.
# CHECK-NOT:   {{^}}    cudm.
case("llvm_scheduled", ck.mlir())
# CHECK-LABEL: // CASE: llvm_scheduled{{$}}
# CHECK:       pulse.drive
case("llvm_scheduled_not", ck.mlir())
# CHECK-LABEL: // CASE: llvm_scheduled_not{{$}}
# CHECK-NOT:   llvm.call

case("two_qudit", two.lower(Q[0], Q[1]).mlir())
# CHECK-LABEL: // CASE: two_qudit{{$}}
# CHECK:       pulse.drive

case("loop", looped.lower(Q[0]).mlir())
# CHECK-LABEL: // CASE: loop{{$}}
# CHECK:       pulse.drive

case("scheduling", pulse.compile(alap, schedule="alap").lower(Q[0], Q[1]).mlir())
# CHECK-LABEL: // CASE: scheduling{{$}}
# CHECK:       pulse.drive
