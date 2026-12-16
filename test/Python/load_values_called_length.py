# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck --strict-whitespace %s

# A loaded shot that calls echo, a function with its own schedule whose wait
# a value (gap) sets, the shot placed and not, loaded with gap = 8 and
# amp = 0.1 on transmon_surface17. Replaces the text check of, from
# tests/test_load_values.py:
#   test_a_value_sets_a_length_in_a_called_function

import os

import cudaq_pulse as pulse

os.environ.setdefault("CUDAQ_PULSE_VERIFY", "1")

T = "!pulse.drive_line, !pulse.tone"
TIMED = "pulse.schedule_state = #pulse.schedule_state<timed>"
DRIVEN = "!pulse.drive_line, !pulse.waveform, !pulse.tone"
WAITED = "(!pulse.drive_line, !pulse.duration) -> !pulse.drive_line"


def _at(start, cycles):
    return f" <{{duration_cycles = {cycles} : i64, start_cycles = {start} : i64}}>"


def _calls_echo(placed):
    def at(start, cycles):
        return _at(start, cycles) if placed else ""

    timed = f" attributes {{{TIMED}}}" if placed else ""
    return f"""
module attributes {{pulse.param_names = ["gap", "amp"]}} {{
  func.func private @echo(%g: f64, %a: f64, %d: !pulse.drive_line, %t: !pulse.tone) -> ({T})
      attributes {{pulse.length_cycles = 40 : i64, {TIMED}}} {{
    %zero = arith.constant 0.0 : f64
    %n = arith.constant 16 : i64
    %w = pulse.square %n, %a, %zero : i64, f64, f64 -> !pulse.waveform
    %d1, %t1 = pulse.drive %d, %w, %t{_at(0, 16)} : {DRIVEN} -> {T}
    %cycles = arith.fptosi %g : f64 to i64
    %length = pulse.duration_from_int %cycles : (i64) -> !pulse.duration
    %d2 = pulse.wait %d1, %length{_at(16, 8)} : {WAITED}
    %d3, %t3 = pulse.drive %d2, %w, %t1{_at(24, 16)} : {DRIVEN} -> {T}
    return %d3, %t3 : {T}
  }}
  func.func @shot(%gap: f64, %amp: f64, %q: !pulse.qudit){timed} {{
    %d, %t = pulse.get_drive_line %q : (!pulse.qudit) -> ({T})
    %d1, %t1 = pulse.call @echo(%gap, %amp, %d, %t){at(0, 40)} : (f64, f64, {T}) -> ({T})
    return
  }}
}}
"""


system = pulse.quantum_system("transmon_surface17")
# The marks the loader puts on the values while it folds them are gone.
for placed, label in ((True, "placed"), (False, "unplaced")):
    more = {} if placed else {"schedule": "asap"}
    program = pulse.load(
        _calls_echo(placed),
        entry="shot",
        qudits=system.qudits[:1],
        values={"gap": 8.0, "amp": 0.1},
        **more,
    )
    print(f"// CASE: {label}")
    print(program.generic.mlir())
# CHECK-LABEL: // CASE: placed{{$}}
# CHECK-NOT:   pulse.value_of
# CHECK-LABEL: // CASE: unplaced{{$}}
# CHECK-NOT:   pulse.value_of
