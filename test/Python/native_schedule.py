# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck %s

# The native module the frontend schedules with: MLIR text parsed,
# scheduled under each policy and printed. A function that states a length
# and that no call runs is scheduled like any other.

from cudaq_pulse._native import _cudaq_pulse_native as native

TEXT = """
module {
  func.func @states_a_length(%q: !pulse.qudit) attributes {pulse.length_cycles = 40 : i64} {
    %d, %t = pulse.get_drive_line %q : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %n = arith.constant 40 : i64
    %amp = arith.constant 0.25 : f64
    %zero = arith.constant 0.0 : f64
    %w = pulse.square %n, %amp, %zero : i64, f64, f64 -> !pulse.waveform
    %d1, %t1 = pulse.drive %d, %w, %t : !pulse.drive_line, !pulse.waveform, !pulse.tone
        -> !pulse.drive_line, !pulse.tone
    return
  }
}
"""

for policy in ("asap", "alap"):
    print(f"// policy={policy}")
    module = native.MLIRPipeline().parse_to_module(TEXT)
    module.schedule(policy)
    print(module.print())

# CHECK-LABEL: // policy=asap
# CHECK:       func.func @states_a_length({{.*}}pulse.schedule_state = #pulse.schedule_state<timed>
# CHECK:       = pulse.drive {{.*}}<{duration_cycles = 40 : i64, start_cycles = 0 : i64}>
# CHECK-LABEL: // policy=alap
# CHECK:       func.func @states_a_length({{.*}}pulse.schedule_state = #pulse.schedule_state<timed>
# CHECK:       = pulse.drive {{.*}}<{duration_cycles = 40 : i64, start_cycles = 0 : i64}>
