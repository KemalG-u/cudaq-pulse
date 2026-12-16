# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s 2000 > %t.2000.mlir
# RUN: cudaq-pulse-opt --mlir-disable-threading --pulse-make-callees %t.2000.mlir | FileCheck --check-prefix=N2000 %s
# RUN: %python %s 32000 > %t.32000.mlir
# RUN: cudaq-pulse-opt --mlir-disable-threading --pulse-make-callees %t.32000.mlir | FileCheck --check-prefix=N32000 %s

# A module of many timed gate definitions, each made a callee. Replaces the
# IR check of test_callees_of_many_definitions_are_made_in_linear_time, from
# tests/test_perf_guard.py, which times the same modules.

import sys

_TIMED = "attributes {pulse.schedule_state = #pulse.schedule_state<timed>}"


def _definition(i: int, private: bool = False) -> str:
    """A gate of one drive of 40 + *i* cycles: each *i* its own function."""
    n = 40 + i
    return (
        f"func.func {'private ' if private else ''}@g{i}(%amp: f64, %q: !pulse.qudit) {_TIMED} {{\n"
        f"  %n = arith.constant {n} : i64\n"
        "  %zero = arith.constant 0.0 : f64\n"
        "  %d, %t = pulse.get_drive_line %q : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)\n"
        "  %w = pulse.square %n, %amp, %zero : i64, f64, f64 -> !pulse.waveform\n"
        "  %d1, %t1 = pulse.drive %d, %w, %t"
        f" <{{duration_cycles = {n} : i64, start_cycles = 0 : i64}}>"
        " : !pulse.drive_line, !pulse.waveform, !pulse.tone"
        " -> !pulse.drive_line, !pulse.tone\n"
        "  return\n}\n"
    )


n = int(sys.argv[1])
print("module {\n" + "".join(_definition(i, True) for i in range(n)) + "}")

# N2000-COUNT-4000: func.func private @g
# N2000-NOT: func.func private @g

# N32000-COUNT-64000: func.func private @g
# N32000-NOT: func.func private @g
