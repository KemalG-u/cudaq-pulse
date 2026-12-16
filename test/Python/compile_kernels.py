# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck --strict-whitespace %s

# Kernels compiled with and without passes, on a target that lacks a qudit,
# with a phase bound or written, and called with 70,000 values. Replaces,
# from tests/test_compile.py:
#   test_compile_produces_mlir
#   test_compile_no_passes (its text check)
#   test_compile_single_qudit
#   test_a_module_records_0_hz_for_a_qudit_its_target_lacks
#   test_a_phase_from_a_float_stays_a_phase_change_once_bound (its text checks)
#   test_every_pass_runs_alone_and_in_any_order (its text check)
#   test_a_call_with_seventy_thousand_values_is_bound (its text check)
# As the suite does, the process quantum system is the ladder of 8192 qudits.

import os
import sys
from pathlib import Path

import cudaq_pulse as pulse
from cudaq_pulse.quantum_systems import PhysicalQudit
from cudaq_pulse.quantum_systems._registry import ENV_VAR, register_quantum_system

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tests._handles import Q, ladder_target  # noqa: E402

register_quantum_system("ladder", lambda arg: ladder_target(int(arg) if arg else 64))
os.environ[ENV_VAR] = "ladder:8192"
os.environ.setdefault("CUDAQ_PULSE_VERIFY", "1")


def case(name, text):
    print(f"// CASE: {name}")
    print(text)


@pulse.kernel
def _bell(q0, q1):
    d0 = get_drive_line(q0)
    d1 = get_drive_line(q1)
    wf = gaussian(40, 0.3, 10.0)
    drive(d0, wf)
    sync(d0, d1)
    drive(d1, wf)


case("bell", _bell.lower(Q[0], Q[1]).mlir())
# CHECK-LABEL: // CASE: bell{{$}}
# CHECK-DAG:   module @
# CHECK-DAG:   func.func @main()
# CHECK-DAG:   pulse.gaussian
# CHECK-DAG:   pulse.drive

case("bell_no_passes", pulse.compile(_bell, passes=()).lower(Q[0], Q[1]).mlir())
# CHECK-LABEL: // CASE: bell_no_passes{{$}}
# CHECK:       pulse.drive


@pulse.kernel
def k(q):
    d = get_drive_line(q)
    wf = gaussian(40, 0.3, 10.0)
    drive(d, wf)


case("single_qudit", k.lower(Q[0]).mlir())
# CHECK-LABEL: // CASE: single_qudit{{$}}
# CHECK:       pulse.drive


def _sparse_device():
    qudits = {
        i: PhysicalQudit(i, 5.0e9 + 1e8 * i, 50.0, 30.0, anharmonicity_hz=-300e6) for i in (0, 2)
    }
    return pulse.quantum_system(name="sparse", qudits=qudits)


@pulse.kernel
def _drive_one(q):
    drive(get_drive_line(q), square(40, 0.1))


dev = _sparse_device()
for attempt in range(2):
    case(f"sparse_{attempt}", _drive_one.lower(dev.qudits[1]).mlir())
# CHECK-LABEL: // CASE: sparse_0{{$}}
# CHECK:       pulse.quantum_system = #pulse.quantum_system<qudit_frequency_hz = [5.000000e+09, 0.000000e+00, 5.200000e+09]>
# CHECK-LABEL: // CASE: sparse_1{{$}}
# CHECK:       pulse.quantum_system = #pulse.quantum_system<qudit_frequency_hz = [5.000000e+09, 0.000000e+00, 5.200000e+09]>


@pulse.kernel
def _ramsey(q, phase: float):
    d = get_drive_line(q)
    drive(d, gaussian(40, 0.3, 10.0))
    shift_phase(d.tone, phase)
    drive(d, gaussian(40, 0.3, 10.0))


@pulse.kernel
def _ramsey_written(q):
    d = get_drive_line(q)
    drive(d, gaussian(40, 0.3, 10.0))
    shift_phase(d.tone, 0.25)
    drive(d, gaussian(40, 0.3, 10.0))


# A phase from a float stays a change of the tone's phase, bound to any value.
compiled = pulse.compile(_ramsey)
for phase, label in ((0.25, "quarter"), (0.0, "zero"), (-0.0, "negative_zero")):
    case(f"bound_{label}", compiled.lower(Q[0], phase).mlir())
# CHECK-LABEL: // CASE: bound_quarter{{$}}
# CHECK:       pulse.shift_phase
# CHECK-LABEL: // CASE: bound_zero{{$}}
# CHECK:       pulse.shift_phase
# CHECK-LABEL: // CASE: bound_negative_zero{{$}}
# CHECK:       pulse.shift_phase

# A phase written in the kernel folds into the drive.
written = pulse.compile(_ramsey_written).lower(Q[0])
case("written", written.mlir())
case("written_not", written.mlir())
# CHECK-LABEL: // CASE: written{{$}}
# CHECK:       frame_phase_offset = 2.500000e-01
# CHECK-LABEL: // CASE: written_not{{$}}
# CHECK-NOT:   pulse.shift_phase

# Every pass alone, and all of them in reverse order.
for passes in [(p,) for p in pulse.Pass] + [tuple(pulse.Pass)[::-1]]:
    label = passes[0].value if len(passes) == 1 else "all_reversed"
    case(f"pass_{label}", pulse.compile(_ramsey, passes=passes).lower(Q[0], 0.25).mlir())
# CHECK-LABEL: // CASE: pass_verify{{$}}
# CHECK:       pulse.drive
# CHECK-LABEL: // CASE: pass_fold_constants{{$}}
# CHECK:       pulse.drive
# CHECK-LABEL: // CASE: pass_remove_unused{{$}}
# CHECK:       pulse.drive
# CHECK-LABEL: // CASE: pass_merge_waits{{$}}
# CHECK:       pulse.drive
# CHECK-LABEL: // CASE: pass_simplify_control_flow{{$}}
# CHECK:       pulse.drive
# CHECK-LABEL: // CASE: pass_fold_phases{{$}}
# CHECK:       pulse.drive
# CHECK-LABEL: // CASE: pass_fuse_pulses{{$}}
# CHECK:       pulse.drive
# CHECK-LABEL: // CASE: pass_hoist_loop_invariants{{$}}
# CHECK:       pulse.drive
# CHECK-LABEL: // CASE: pass_all_reversed{{$}}
# CHECK:       pulse.drive


@pulse.kernel
def _stream(q0, amplitudes: list[float], count: int):
    d0 = get_drive_line(q0)
    for i in range(count):
        drive(d0, square(20, amplitudes[i]))


# 70,000 values bound: one drive each.
count = 70_000
call = pulse.compile(_stream).lower(Q[0], [float(i % 2) for i in range(count)], count)
case("seventy_thousand", call.mlir())
# CHECK-LABEL:          // CASE: seventy_thousand{{$}}
# CHECK-COUNT-70000:    pulse.drive{{ }}
# CHECK-NOT:            pulse.drive{{ }}
