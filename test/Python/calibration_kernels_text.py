# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck --strict-whitespace %s

# Calibration definitions written as kernels: the Pulse MLIR text a system
# keeps for each. The kernels are those of the pytest. Replaces, from
# tests/test_calibration_kernels.py:
#   test_a_kernel_is_kept_as_the_text_of_its_definition
#   test_returned_measurements_are_the_results_in_the_order_returned
#   test_a_kernel_is_lowered_on_the_variant_and_its_control_system

import sys
from pathlib import Path

import cudaq_pulse as pulse
from cudaq_pulse import Controller, ControlSystem, Qudit

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tests.test_calibration_kernels import mz, x  # noqa: E402

plain = pulse.quantum_system("transmon_surface17")


def case(name, text):
    print(f"// CASE: {name}")
    print(text)


# A kernel is kept as the text of its definition.
made = plain.replace(mlir_definitions={"x": x, "mz": mz})
text = made.mlir_definitions["x"]
case("x_function", text)
case("x_timed", text)
case("x_names", text)
case("x_clock", text)
case("x_not", text)
case("mz_type", made.mlir_definitions["mz"])
case("mz_return", made.mlir_definitions["mz"])

# CHECK-LABEL: // CASE: x_function{{$}}
# CHECK:       func.func @x(%arg0: f64, %arg1: !pulse.qudit) attributes
# CHECK-LABEL: // CASE: x_timed{{$}}
# CHECK:       #pulse.schedule_state<timed>
# CHECK-LABEL: // CASE: x_names{{$}}
# CHECK:       pulse.param_names = ["amp"]
# CHECK-LABEL: // CASE: x_clock{{$}}
# CHECK:       pulse.control_system = #pulse.control_system<clock_period_fs = 500000>
# CHECK-LABEL: // CASE: x_not{{$}}
# CHECK-NOT:   pulse.slot
# CHECK-NOT:   pulse.qudit_count
# CHECK-NOT:   pulse.quantum_system
# CHECK-NOT:   @main
# CHECK-LABEL: // CASE: mz_type{{$}}
# CHECK:       -> !pulse.measurement
# CHECK-LABEL: // CASE: mz_return{{$}}
# CHECK:       return %result : !pulse.measurement


# Returned measurements are the results in the order returned.
@pulse.kernel
def both(amp: float, a: Qudit, b: Qudit):
    first = readout(get_readout_line(a), square(64, amp))
    second = readout(get_readout_line(b), square(32, amp))
    return second, first


text = plain.replace(mlir_definitions={"mz2": both}).mlir_definitions["mz2"]
case("both_type", text)
case("both_return", text)

# CHECK-LABEL: // CASE: both_type{{$}}
# CHECK:       -> (!pulse.measurement, !pulse.measurement)
# CHECK-LABEL: // CASE: both_return{{$}}
# CHECK:       return %result_4, %result : !pulse.measurement, !pulse.measurement


# A kernel is lowered on the variant and its control system: on a 1 GHz
# program clock, a gate of 20 ns is 20 cycles.
@pulse.kernel
def x_ns(amp: float, q: Qudit):
    drive(get_drive_line(q), square(20 * pulse.ns, amp))


slow = plain.replace(clock_ghz=1.0, mlir_definitions={"x": x_ns})
case("slow_cycles", slow.mlir_definitions["x"])
case("slow_clock", slow.mlir_definitions["x"])
case("plain_cycles", plain.replace(mlir_definitions={"x": x_ns}).mlir_definitions["x"])
# A control system with controllers: only its clock goes into the text.
system = ControlSystem(controllers=[Controller(clock_ghz=plain.clock_ghz)])
controlled = plain.replace(control_system=system, mlir_definitions={"x": x})
case("controlled", controlled.mlir_definitions["x"])

# CHECK-LABEL: // CASE: slow_cycles{{$}}
# CHECK:       duration_cycles = 20
# CHECK-LABEL: // CASE: slow_clock{{$}}
# CHECK:       clock_period_fs = 1000000
# CHECK-LABEL: // CASE: plain_cycles{{$}}
# CHECK:       duration_cycles = 40
# CHECK-LABEL: // CASE: controlled{{$}}
# CHECK-NOT:   controller
