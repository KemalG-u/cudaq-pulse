# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck --strict-whitespace %s

# Kernels of one or two drives, with float and int arguments kept symbolic
# or bound. Replaces, from tests/test_parametric.py:
#   TestDialectRoundtrip::test_gaussian_concrete_roundtrip
#   TestDialectRoundtrip::test_square_concrete_roundtrip
#   TestDialectRoundtrip::test_drag_concrete_roundtrip
#   TestDialectRoundtrip::test_cosine_concrete_roundtrip
#   TestDialectRoundtrip::test_tanh_ramp_concrete_roundtrip
#   TestDialectRoundtrip::test_gaussian_square_concrete_roundtrip
#   TestDialectRoundtrip::test_parametric_gaussian_has_block_arg
#   TestDialectRoundtrip::test_parametric_has_param_names_attr
#   TestDialectRoundtrip::test_concrete_no_block_args
#   TestDialectRoundtrip::test_scheduling_produces_timing_attrs
#   TestParametricCompilation::test_single_param_amplitude
#   TestParametricCompilation::test_multiple_params
#   TestParametricCompilation::test_mixed_concrete_and_param
#   TestParametricCompilation::test_all_concrete_backward_compat
#   TestParametricCompilation::test_phase_parameter
#   TestParametricCompilation::test_wait_parameter
#   TestParametricCompilation::test_param_used_in_multiple_ops
#   TestEvaluation::test_eval_produces_correct_amplitude
#   TestEvaluation::test_multi_param_eval
#   TestEvaluation::test_scheduling_correct_after_eval
#   TestE2ESweeps::test_amplitude_sweep
#   TestE2ESweeps::test_duration_sweep
#   TestE2ESweeps::test_qec_parameterized
#   TestConcreteKernels::test_existing_single_qudit
#   TestConcreteKernels::test_existing_two_qudit_sync
#   TestConcreteKernels::test_existing_echo_with_wait
#   TestExpressionsAcrossRegions::test_an_expression_used_in_a_rolled_loop_and_after_it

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
def gaussian_k(q):
    d = get_drive_line(q)
    wf = gaussian(40, 0.3, 10.0)
    drive(d, wf)


@pulse.kernel
def square_k(q):
    d = get_drive_line(q)
    wf = square(20, 0.1)
    drive(d, wf)


@pulse.kernel
def drag_k(q):
    d = get_drive_line(q)
    wf = drag(40, 0.3, 10.0, 0.5)
    drive(d, wf)


@pulse.kernel
def cosine_k(q):
    d = get_drive_line(q)
    wf = cosine(40, 0.5)
    drive(d, wf)


@pulse.kernel
def tanh_ramp_k(q):
    d = get_drive_line(q)
    wf = tanh_ramp(40, 0.5, 5.0)
    drive(d, wf)


@pulse.kernel
def gaussian_square_k(q):
    d = get_drive_line(q)
    wf = gaussian_square(100, 0.5, 10.0, 20)
    drive(d, wf)


@pulse.kernel
def amplitude_k(q, amplitude: float):
    d = get_drive_line(q)
    wf = gaussian(64, amplitude, 16.0)
    drive(d, wf)


@pulse.kernel
def amp_k(q, amp: float):
    d = get_drive_line(q)
    wf = gaussian(64, amp, 16.0)
    drive(d, wf)


@pulse.kernel
def amp_duration_k(q, amp: float, duration: int):
    d = get_drive_line(q)
    wf = gaussian(duration, amp, 16.0)
    drive(d, wf)


@pulse.kernel
def concrete_64_k(q):
    d = get_drive_line(q)
    wf = gaussian(64, 0.5, 16.0)
    drive(d, wf)


@pulse.kernel
def phase_k(q, phi: float):
    d = get_drive_line(q)
    shift_phase(d.tone, phi)
    wf = gaussian(40, 0.3, 10.0)
    drive(d, wf)


@pulse.kernel
def wait_k(q, delay: int):
    d = get_drive_line(q)
    wf = gaussian(40, 0.3, 10.0)
    drive(d, wf)
    wait(d, delay)


@pulse.kernel
def two_ops_k(q, amp: float):
    d = get_drive_line(q)
    wf1 = gaussian(40, amp, 10.0)
    drive(d, wf1)
    wf2 = gaussian(60, amp, 15.0)
    drive(d, wf2)


@pulse.kernel
def dur_k(q, dur: int):
    d = get_drive_line(q)
    wf = gaussian(dur, 0.5, 16.0)
    drive(d, wf)


@pulse.kernel
def qec_k(q0, q1, amp: float):
    d0 = get_drive_line(q0)
    d1 = get_drive_line(q1)
    wf0 = gaussian(40, amp, 10.0)
    drive(d0, wf0)
    sync(d0, d1)
    wf1 = gaussian(40, amp, 10.0)
    drive(d1, wf1)


@pulse.kernel
def two_qudit_sync_k(q0, q1):
    d0 = get_drive_line(q0)
    d1 = get_drive_line(q1)
    wf = gaussian(40, 0.3, 10.0)
    drive(d0, wf)
    sync(d0, d1)
    drive(d1, wf)


@pulse.kernel
def echo_k(q):
    d = get_drive_line(q)
    wf = gaussian(40, 0.3, 10.0)
    drive(d, wf)
    wait(d, 20)
    wf2 = gaussian(40, 0.3, 10.0)
    drive(d, wf2)


@pulse.kernel
def region_k(q, amp: float):
    d = get_drive_line(q)
    doubled = amp * 2
    for _ in range(4):
        drive(d, square(40, doubled))
    drive(d, square(40, doubled))


# TestDialectRoundtrip
case("gaussian_concrete", gaussian_k.lower(Q[0]).mlir())
# CHECK-LABEL: // CASE: gaussian_concrete{{$}}
# CHECK-DAG:   pulse.gaussian
# CHECK-DAG:   arith.constant 40 : i64
# CHECK-DAG:   {{arith\.constant[[:space:]]+3\.0+e-01[[:space:]]*:[[:space:]]*f64}}
# CHECK-DAG:   {{arith\.constant[[:space:]]+1\.0+e\+01[[:space:]]*:[[:space:]]*f64}}

case("square_concrete", square_k.lower(Q[0]).mlir())
# CHECK-LABEL: // CASE: square_concrete{{$}}
# CHECK-DAG:   pulse.square
# CHECK-DAG:   arith.constant 20 : i64

case("drag_concrete", drag_k.lower(Q[0]).mlir())
# CHECK-LABEL: // CASE: drag_concrete{{$}}
# CHECK-DAG:   pulse.drag
# CHECK-DAG:   arith.constant 40 : i64

case("cosine_concrete", cosine_k.lower(Q[0]).mlir())
# CHECK-LABEL: // CASE: cosine_concrete{{$}}
# CHECK:       pulse.cosine

case("tanh_ramp_concrete", tanh_ramp_k.lower(Q[0]).mlir())
# CHECK-LABEL: // CASE: tanh_ramp_concrete{{$}}
# CHECK:       pulse.tanh_ramp

case("gaussian_square_concrete", gaussian_square_k.lower(Q[0]).mlir())
# CHECK-LABEL: // CASE: gaussian_square_concrete{{$}}
# CHECK:       pulse.gaussian_square

block_arg = amplitude_k.lower(Q[0], 0.5).generic.mlir()
case("block_arg", block_arg)
# CHECK-LABEL: // CASE: block_arg{{$}}
# CHECK-DAG:   %arg0: f64
# CHECK-DAG:   pulse.gaussian
case("block_arg_used", block_arg)
# CHECK-LABEL: // CASE: block_arg_used{{$}}
# CHECK:       %arg0

case("param_names", amplitude_k.lower(Q[0], 0.5).generic.mlir())
# CHECK-LABEL: // CASE: param_names{{$}}
# CHECK:       pulse.param_names = ["amplitude"]

no_block_args = gaussian_k.lower(Q[0]).mlir()
case("no_block_args", no_block_args)
# CHECK-LABEL: // CASE: no_block_args{{$}}
# CHECK:       func.func @main()
case("no_block_args_not", no_block_args)
# CHECK-LABEL: // CASE: no_block_args_not{{$}}
# CHECK-NOT:   %arg

case("timing_attrs", gaussian_k.lower(Q[0]).mlir())
# CHECK-LABEL: // CASE: timing_attrs{{$}}
# CHECK-DAG:   start_cycles = 0
# CHECK-DAG:   duration_cycles = 40

# TestParametricCompilation
case("single_param_amplitude", amp_k.lower(Q[0], 0.5).generic.mlir())
# CHECK-LABEL: // CASE: single_param_amplitude{{$}}
# CHECK:       %arg0

multiple_params = amp_duration_k.lower(Q[0], 0.5, 64).generic.mlir()
case("multiple_params", multiple_params)
# CHECK-LABEL: // CASE: multiple_params{{$}}
# CHECK-DAG:   %arg0
# CHECK-DAG:   arith.constant 64 : i64
case("multiple_params_not", multiple_params)
# CHECK-LABEL: // CASE: multiple_params_not{{$}}
# CHECK-NOT:   %arg1

case("mixed_concrete_and_param", amp_k.lower(Q[0], 0.5).generic.mlir())
# CHECK-LABEL: // CASE: mixed_concrete_and_param{{$}}
# CHECK-DAG:   arith.constant 64 : i64
# CHECK-DAG:   %arg0

case("all_concrete", concrete_64_k.lower(Q[0]).mlir())
# CHECK-LABEL: // CASE: all_concrete{{$}}
# CHECK-DAG:   func.func @main()
# CHECK-DAG:   start_cycles

case("phase_parameter", phase_k.lower(Q[0], 0.5).generic.mlir())
# CHECK-LABEL: // CASE: phase_parameter{{$}}
# CHECK:       pulse.shift_phase

case("wait_parameter", pulse.compile(wait_k).lower(Q[0], 50).mlir())
# CHECK-LABEL: // CASE: wait_parameter{{$}}
# CHECK:       pulse.wait

multiple_ops = two_ops_k.lower(Q[0], 0.5).generic.mlir()
case("multiple_ops_gaussians", multiple_ops)
# CHECK-LABEL: // CASE: multiple_ops_gaussians{{$}}
# CHECK-COUNT-2: pulse.gaussian
# CHECK-NOT:   pulse.gaussian
case("multiple_ops_drives", multiple_ops)
# CHECK-LABEL: // CASE: multiple_ops_drives{{$}}
# CHECK-COUNT-2: = pulse.drive{{ }}
# CHECK-NOT:   = pulse.drive{{ }}

# TestEvaluation (its fixture: amp_k compiled)
parametric_amp = pulse.compile(amp_k)
case("correct_amplitude", parametric_amp.lower(Q[0], amp=0.5).mlir())
# CHECK-LABEL: // CASE: correct_amplitude{{$}}
# CHECK:       {{arith\.constant[[:space:]]+5\.0+e-01[[:space:]]*:[[:space:]]*f64}}

case("multi_param_eval", pulse.compile(amp_duration_k).lower(Q[0], amp=0.5, duration=80).mlir())
# CHECK-LABEL: // CASE: multi_param_eval{{$}}
# CHECK-DAG:   start_cycles
# CHECK-DAG:   duration_cycles = 80

case("scheduling_after_eval", parametric_amp.lower(Q[0], amp=0.5).mlir())
# CHECK-LABEL: // CASE: scheduling_after_eval{{$}}
# CHECK-DAG:   start_cycles = 0 : i64
# CHECK-DAG:   duration_cycles = 64 : i64

# TestE2ESweeps
amp_sweep = pulse.compile(amp_k)
for i, amp_val in enumerate([0.1 * i for i in range(1, 11)], 1):
    case(f"amplitude_sweep_{i}", amp_sweep.lower(Q[0], amp=amp_val).mlir())
# CHECK-LABEL: // CASE: amplitude_sweep_1{{$}}
# CHECK-DAG:   start_cycles
# CHECK-DAG:   duration_cycles = 64
# CHECK-LABEL: // CASE: amplitude_sweep_2{{$}}
# CHECK-DAG:   start_cycles
# CHECK-DAG:   duration_cycles = 64
# CHECK-LABEL: // CASE: amplitude_sweep_3{{$}}
# CHECK-DAG:   start_cycles
# CHECK-DAG:   duration_cycles = 64
# CHECK-LABEL: // CASE: amplitude_sweep_4{{$}}
# CHECK-DAG:   start_cycles
# CHECK-DAG:   duration_cycles = 64
# CHECK-LABEL: // CASE: amplitude_sweep_5{{$}}
# CHECK-DAG:   start_cycles
# CHECK-DAG:   duration_cycles = 64
# CHECK-LABEL: // CASE: amplitude_sweep_6{{$}}
# CHECK-DAG:   start_cycles
# CHECK-DAG:   duration_cycles = 64
# CHECK-LABEL: // CASE: amplitude_sweep_7{{$}}
# CHECK-DAG:   start_cycles
# CHECK-DAG:   duration_cycles = 64
# CHECK-LABEL: // CASE: amplitude_sweep_8{{$}}
# CHECK-DAG:   start_cycles
# CHECK-DAG:   duration_cycles = 64
# CHECK-LABEL: // CASE: amplitude_sweep_9{{$}}
# CHECK-DAG:   start_cycles
# CHECK-DAG:   duration_cycles = 64
# CHECK-LABEL: // CASE: amplitude_sweep_10{{$}}
# CHECK-DAG:   start_cycles
# CHECK-DAG:   duration_cycles = 64

dur_sweep = pulse.compile(dur_k)
for dur_val in [20, 40, 60, 80, 100, 200]:
    case(f"duration_sweep_{dur_val}", dur_sweep.lower(Q[0], dur=dur_val).mlir())
# CHECK-LABEL: // CASE: duration_sweep_20{{$}}
# CHECK:       duration_cycles = 20
# CHECK-LABEL: // CASE: duration_sweep_40{{$}}
# CHECK:       duration_cycles = 40
# CHECK-LABEL: // CASE: duration_sweep_60{{$}}
# CHECK:       duration_cycles = 60
# CHECK-LABEL: // CASE: duration_sweep_80{{$}}
# CHECK:       duration_cycles = 80
# CHECK-LABEL: // CASE: duration_sweep_100{{$}}
# CHECK:       duration_cycles = 100
# CHECK-LABEL: // CASE: duration_sweep_200{{$}}
# CHECK:       duration_cycles = 200

qec = pulse.compile(qec_k).lower(Q[0], Q[1], amp=0.25).mlir()
case("qec_parameterized", qec)
# CHECK-LABEL: // CASE: qec_parameterized{{$}}
# CHECK:       start_cycles
case("qec_parameterized_drives", qec)
# CHECK-LABEL: // CASE: qec_parameterized_drives{{$}}
# CHECK-COUNT-2: = pulse.drive{{ }}
# CHECK-NOT:   = pulse.drive{{ }}

# TestConcreteKernels
case("single_qudit", gaussian_k.lower(Q[0]).mlir())
# CHECK-LABEL: // CASE: single_qudit{{$}}
# CHECK-DAG:   func.func @main()
# CHECK-DAG:   start_cycles = 0
# CHECK-DAG:   duration_cycles = 40

two_qudit_sync = two_qudit_sync_k.lower(Q[0], Q[1]).mlir()
case("two_qudit_sync", two_qudit_sync)
# CHECK-LABEL: // CASE: two_qudit_sync{{$}}
# CHECK-DAG:   pulse.sync
# CHECK-DAG:   start_cycles
case("two_qudit_sync_drives", two_qudit_sync)
# CHECK-LABEL: // CASE: two_qudit_sync_drives{{$}}
# CHECK-COUNT-2: = pulse.drive{{ }}
# CHECK-NOT:   = pulse.drive{{ }}

case("echo_with_wait", echo_k.lower(Q[0]).mlir())
# CHECK-LABEL: // CASE: echo_with_wait{{$}}
# CHECK-DAG:   pulse.wait
# CHECK-DAG:   start_cycles

# TestExpressionsAcrossRegions
case(
    "expression_in_rolled_loop",
    pulse.compile(region_k, unroll_threshold=0).lower(Q[0], 0.1).generic.mlir(),
)
# CHECK-LABEL: // CASE: expression_in_rolled_loop{{$}}
# CHECK:       scf.for
