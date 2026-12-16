# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck --strict-whitespace %s

# Kernels lowered through the native bindings: the text each binding
# returns, and the constants the decoder writes. Replaces, from
# tests/test_native_bindings.py:
#   test_pulse_module_methods
#   test_pipeline_methods_return_results
#   test_compiled_module_is_named_after_the_kernel
#   test_the_event_count_refuses_the_readout_the_listed_events_refuse
#   test_a_waveforms_literals_become_constants_in_the_order_of_its_operands
#   test_a_loops_bounds_become_constants_in_the_order_of_its_operands

import sys
from pathlib import Path

import cudaq_pulse as pulse
from cudaq_pulse._native import _cudaq_pulse_native as native

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tests._handles import Q  # noqa: E402


def case(name, text):
    print(f"// CASE: {name}")
    print(text)


@pulse.kernel
def _x(q, amplitude: float):
    d = get_drive_line(q)
    drive(d, square(40, amplitude))


# test_pulse_module_methods
module = _x._dispatch.lookup((Q[0], 0.0)).lowered._module
module.run_passes(["pulse-verify"])
case("module_print", module.print())
concrete = module.specialize([0.1], [], "alap")
case("specialized", concrete.print())
concrete.schedule("asap")
case("scheduled", concrete.print())
case("full_lowering", concrete.run_full_lowering())
# CHECK-LABEL: // CASE: module_print{{$}}
# CHECK:       pulse.drive
# CHECK-LABEL: // CASE: specialized{{$}}
# CHECK-NOT:   %arg0
# CHECK-LABEL: // CASE: scheduled{{$}}
# CHECK:       start_cycles = 0
# CHECK-LABEL: // CASE: full_lowering{{$}}
# CHECK:       llvm.func

# test_pipeline_methods_return_results
text = _x.lower(Q[0], 0.1).mlir()
case("parsed", native.MLIRPipeline().parse_to_module(text).print())
# CHECK-LABEL: // CASE: parsed{{$}}
# CHECK:       pulse.drive

# test_compiled_module_is_named_after_the_kernel
case("named", _x.lower(Q[0], 0.1).mlir())
# CHECK-LABEL: // CASE: named{{$}}
# CHECK:       pulse.quantum_system = #pulse.quantum_system<qudit_frequency_hz = [5.000000e+09]>


# test_the_event_count_refuses_the_readout_the_listed_events_refuse
@pulse.kernel
def rounds(q):
    r = get_readout_line(q)
    for _ in range(3):
        readout(r, square(400, 0.05))


text = pulse.compile(rounds, unroll_threshold=0).lower(Q[0]).mlir()
case("rounds_iq", text)
case("rounds_loop", text)
# CHECK-LABEL: // CASE: rounds_iq{{$}}
# CHECK:       , iq <{
# CHECK-NOT:   , iq <{
# CHECK-LABEL: // CASE: rounds_loop{{$}}
# CHECK:       scf.for


# The IR as the decoder wrote it: with no passes, nothing has moved or
# merged a constant.
def decoded(kernel):
    return pulse.compile(kernel, passes=()).lower(Q[0]).mlir()


# test_a_waveforms_literals_become_constants_in_the_order_of_its_operands
@pulse.kernel
def six(q):
    d = get_drive_line(q)
    drive(d, gaussian(40, 0.11, 10.0))
    drive(d, square(8, [0.21, 0.22]))
    drive(d, drag(48, 0.31, 12.0, 0.33))
    drive(d, cosine(56, 0.41))
    drive(d, tanh_ramp(64, 0.51, 4.0))
    drive(d, gaussian_square(72, 0.61, 6.0, 32))


# The lines that end in a waveform, in order, by their op (the third word).
case("six_waveforms", decoded(six))
# CHECK-LABEL: // CASE: six_waveforms{{$}}
# CHECK-NOT:   {{ -> !pulse\.waveform$}}
# CHECK:       {{^ *[^ ]+ [^ ]+ pulse\.gaussian .* -> !pulse\.waveform$}}
# CHECK-NOT:   {{ -> !pulse\.waveform$}}
# CHECK:       {{^ *[^ ]+ [^ ]+ pulse\.square .* -> !pulse\.waveform$}}
# CHECK-NOT:   {{ -> !pulse\.waveform$}}
# CHECK:       {{^ *[^ ]+ [^ ]+ pulse\.drag .* -> !pulse\.waveform$}}
# CHECK-NOT:   {{ -> !pulse\.waveform$}}
# CHECK:       {{^ *[^ ]+ [^ ]+ pulse\.cosine .* -> !pulse\.waveform$}}
# CHECK-NOT:   {{ -> !pulse\.waveform$}}
# CHECK:       {{^ *[^ ]+ [^ ]+ pulse\.tanh_ramp .* -> !pulse\.waveform$}}
# CHECK-NOT:   {{ -> !pulse\.waveform$}}
# CHECK:       {{^ *[^ ]+ [^ ]+ pulse\.gaussian_square .* -> !pulse\.waveform$}}
# CHECK-NOT:   {{ -> !pulse\.waveform$}}


# test_a_loops_bounds_become_constants_in_the_order_of_its_operands
@pulse.kernel(unroll_threshold=0)
def train(q):
    d = get_drive_line(q)
    for _ in range(3):
        drive(d, square(8, 0.1))


text = decoded(train)
case("train_bounds", text)
case("train_loop", text)
# The lines that end in an index are these three, in this order.
# CHECK-LABEL: // CASE: train_bounds{{$}}
# CHECK-NOT:   {{ : index$}}
# CHECK:       {{^ *}}%c0 = arith.constant 0 : index{{$}}
# CHECK-NOT:   {{ : index$}}
# CHECK:       {{^ *}}%c3 = arith.constant 3 : index{{$}}
# CHECK-NOT:   {{ : index$}}
# CHECK:       {{^ *}}%c1 = arith.constant 1 : index{{$}}
# CHECK-NOT:   {{ : index$}}
# CHECK-LABEL: // CASE: train_loop{{$}}
# CHECK:       scf.for %arg0 = %c0 to %c3 step %c1{{ }}
# CHECK-NOT:   scf.for %arg0 = %c0 to %c3 step %c1{{ }}
