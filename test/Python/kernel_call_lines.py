# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck --strict-whitespace %s

# Float arguments kept symbolic, kernels calling kernels in rolled loops and
# branches, and the drive lines they take. Replaces, from tests/test_kernel_call.py:
#   test_a_float_argument_used_as_a_frequency_stays_symbolic
#   test_a_float_only_used_as_a_value_stays_symbolic
#   test_a_kernel_called_in_a_range_loop_keeps_the_loop_rolled
#   test_nested_kernel_calls_and_tone_state_carried_across_iterations
#   test_two_calls_that_acquire_the_same_drive_line_play_in_sequence
#   test_a_callee_shares_the_line_its_caller_holds
#   test_a_callee_acquiring_the_line_in_a_rolled_loop_is_hoisted
#   test_each_arm_of_a_branch_acquires_a_line_it_first_uses

import os
import sys
from pathlib import Path

import cudaq_pulse as pulse
from cudaq_pulse.quantum_systems import MicrowaveDrive, PhysicalQudit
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


def _device(n=4, **kwargs):
    return pulse.quantum_system(
        name="call-test",
        qudits={
            i: PhysicalQudit(
                i,
                5.0e9 + 1e8 * i,
                0.0,
                0.0,
                anharmonicity_hz=-300e6,
                drive=MicrowaveDrive(amplitude_scale_rad_per_ns=1.0),
            )
            for i in range(n)
        },
        **kwargs,
    )


@pulse.kernel
def rabi(q, amp: float, *, duration: int = 40):
    d = get_drive_line(q)
    drive(d, square(duration, amp))


@pulse.kernel
def detuned(q, frequency: float):
    d = get_drive_line(q)
    set_frequency(d.tone, frequency)
    drive(d, square(40, 0.02))


@pulse.kernel
def x90(q):
    d = get_drive_line(q)
    drive(d, square(16, 0.02))


# test_a_float_argument_used_as_a_frequency_stays_symbolic
q = _device().qudits[0]
ck = pulse.compile(detuned)
for i, offset in enumerate((0.0, 10e6, 40e6)):
    case(f"frequency_symbolic_{i}", ck.lower(q, 5.0e9 + offset).generic.mlir())
# CHECK-LABEL: // CASE: frequency_symbolic_0{{$}}
# CHECK:       %arg0: f64
# CHECK-LABEL: // CASE: frequency_symbolic_1{{$}}
# CHECK:       %arg0: f64
# CHECK-LABEL: // CASE: frequency_symbolic_2{{$}}
# CHECK:       %arg0: f64

# test_a_float_only_used_as_a_value_stays_symbolic
lowered = rabi.lower(_device().qudits[0], 0.3)
case("value_symbolic_generic", lowered.generic.mlir())
# CHECK-LABEL: // CASE: value_symbolic_generic{{$}}
# CHECK:       %arg0: f64
case("value_symbolic_bound", lowered.mlir())
# CHECK-LABEL: // CASE: value_symbolic_bound{{$}}
# CHECK:       3.000000e-01


# test_a_kernel_called_in_a_range_loop_keeps_the_loop_rolled
@pulse.kernel
def drive_step(d, t, amp: float):
    drive(d, square(8, amp), tone=t)


@pulse.kernel(unroll_threshold=0)
def train(q, n: int):
    d = get_drive_line(q)
    for _ in range(n):
        drive_step(d, d.tone, 0.01)


case("range_loop_rolled", train.lower(_device().qudits[0], 64).mlir())
# CHECK-LABEL: // CASE: range_loop_rolled{{$}}
# CHECK:       scf.for
# CHECK-NOT:   scf.for


# test_nested_kernel_calls_and_tone_state_carried_across_iterations
@pulse.kernel
def advance(d, t):
    shift_phase(t, 0.25)
    drive(d, square(8, 0.02), tone=t)


@pulse.kernel
def block(d):
    advance(d, d.tone)
    advance(d, d.tone)


@pulse.kernel
def carried(q, n: int):
    d = get_drive_line(q)
    for _ in range(n):
        block(d)


text = pulse.compile(carried, passes=(), unroll_threshold=0).lower(_device().qudits[0], 5).mlir()
case("nested_loops", text)
# CHECK-LABEL: // CASE: nested_loops{{$}}
# CHECK:       scf.for
# CHECK-NOT:   scf.for
case("nested_phases", text)
# CHECK-LABEL: // CASE: nested_phases{{$}}
# CHECK-COUNT-2: pulse.shift_phase
# CHECK-NOT:   pulse.shift_phase
# The first line that yields carries the tone.
case("nested_yield", text)
# CHECK-LABEL: // CASE: nested_yield{{$}}
# CHECK-NOT:   scf.yield
# CHECK:       {{^.*(scf\.yield.*!pulse\.tone|!pulse\.tone.*scf\.yield)}}


# test_two_calls_that_acquire_the_same_drive_line_play_in_sequence
@pulse.kernel
def twice(q):
    x90(q)
    x90(q)


case("two_calls_one_line", pulse.compile(twice, passes=()).lower(_device().qudits[0]).mlir())
# CHECK-LABEL: // CASE: two_calls_one_line{{$}}
# CHECK:       pulse.get_drive_line
# CHECK-NOT:   pulse.get_drive_line


# test_a_callee_shares_the_line_its_caller_holds
@pulse.kernel
def outer(q):
    d = get_drive_line(q)
    shift_phase(d.tone, 0.5)
    drive(d, square(8, 0.02))
    x90(q)
    drive(d, square(8, 0.02))


case("callee_shares_line", pulse.compile(outer, passes=()).lower(_device().qudits[0]).mlir())
# CHECK-LABEL: // CASE: callee_shares_line{{$}}
# CHECK:       pulse.shift_phase
# CHECK-NOT:   pulse.shift_phase


# test_a_callee_acquiring_the_line_in_a_rolled_loop_is_hoisted
@pulse.kernel(unroll_threshold=0)
def x90_train(q, n: int):
    for _ in range(n):
        x90(q)


text = x90_train.lower(_device().qudits[0], 64).mlir()
case("hoisted_loops", text)
# CHECK-LABEL: // CASE: hoisted_loops{{$}}
# CHECK:       scf.for
# CHECK-NOT:   scf.for
case("hoisted_lines", text)
# CHECK-LABEL: // CASE: hoisted_lines{{$}}
# CHECK:       pulse.get_drive_line
# CHECK-NOT:   pulse.get_drive_line
case("hoisted_order", text)
# CHECK-LABEL: // CASE: hoisted_order{{$}}
# CHECK-NOT:   scf.for
# CHECK:       pulse.get_drive_line
# CHECK:       scf.for


# test_each_arm_of_a_branch_acquires_a_line_it_first_uses
@pulse.kernel
def feedback(q0, q1):
    r = get_readout_line(q0)
    if readout(r, square(20, 0.05)):
        x90(q1)
    else:
        x90(q1)
        x90(q1)


h = _device().qudits
case("each_arm", pulse.compile(feedback, passes=()).lower(h[0], h[1]).mlir())
# CHECK-LABEL: // CASE: each_arm{{$}}
# CHECK-COUNT-2: pulse.get_drive_line
# CHECK-NOT:   pulse.get_drive_line
