# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck --strict-whitespace %s

# A module of 13 functions (three times the pool's 4 threads, and one)
# scheduled on the shared pool, and programs built in contexts that retire
# after two modules. Replaces, from tests/test_compile_threads.py:
#   test_a_module_of_many_functions_schedules_each_of_them
#   test_replaced_contexts_run_on_the_same_pool

import os
import sys
from pathlib import Path

import cudaq_pulse as pulse
from cudaq_pulse._native._cudaq_pulse_native import MLIRPipeline
from cudaq_pulse.ops import expectation

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tests._handles import Q  # noqa: E402

MAX_THREADS = 4
MODULES = "CUDAQ_PULSE_CONTEXT_MAX_MODULES"


@pulse.kernel
def _pulse(q0):
    d0 = get_drive_line(q0)
    drive(d0, square(16, 0.1))


def _number(a):
    return a.conj().T @ a


@pulse.kernel
def _expected(q0):
    d0 = get_drive_line(q0)
    drive(d0, square(16, 0.1))
    return expectation(q0, _number)


def _compile():
    # Every call builds a module: a cached specialization would not.
    _pulse.cache_clear()
    return _pulse.lower(Q[0])


def _compile_expected():
    # A program that takes an expectation is built in the other shared
    # context, the one with the simulation dialect.
    _expected.cache_clear()
    return _expected.lower(Q[0])


def _functions(count: int) -> str:
    """A module of `count` functions of two drives each, unscheduled."""
    line = "!pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone"
    body = """func.func @f{i}() {{
  %q = pulse.qudit_alloc {{qudit = 0 : i64}} : !pulse.qudit
  %d0, %t0 = pulse.get_drive_line %q : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
  %c40 = arith.constant 40 : i64
  %c60 = arith.constant 60 : i64
  %amp = arith.constant 0.1 : f64
  %zero = arith.constant 0.0 : f64
  %x = pulse.square %c40, %amp, %zero : i64, f64, f64 -> !pulse.waveform
  %y = pulse.square %c60, %amp, %zero : i64, f64, f64 -> !pulse.waveform
  %d1, %t1 = pulse.drive %d0, %x, %t0 : {line}
  %d2, %t2 = pulse.drive %d1, %y, %t1 : {line}
  return
}}
"""
    return "".join(body.format(i=i, line=line) for i in range(count))


def _scheduled(count: int) -> str:
    module = MLIRPipeline().parse_to_module(_functions(count))
    module.schedule("asap")
    return module.print()


def case(name, text):
    print(f"// CASE: {name}")
    print(text)


# test_a_module_of_many_functions_schedules_each_of_them: each function's
# second drive starts after its first.
text = _scheduled(3 * MAX_THREADS + 1)
case("functions", text)
case("second_drives", text)
# CHECK-LABEL: // CASE: functions{{$}}
# CHECK-COUNT-13: func.func @f
# CHECK-NOT:   func.func @f
# CHECK-LABEL: // CASE: second_drives{{$}}
# CHECK-COUNT-13: start_cycles = 40 : i64
# CHECK-NOT:   start_cycles = 40 : i64

# test_replaced_contexts_run_on_the_same_pool: modules built in a retired
# context stay usable.
os.environ[MODULES] = "2"
_compile()
_compile_expected()
kept = []
for _ in range(6):
    kept.append(_compile())
for _ in range(6):
    kept.append(_compile_expected())
for index, compiled in enumerate(kept):
    case(f"kept_{index}", compiled.mlir())
# CHECK-LABEL: // CASE: kept_0{{$}}
# CHECK:       pulse.drive
# CHECK-LABEL: // CASE: kept_1{{$}}
# CHECK:       pulse.drive
# CHECK-LABEL: // CASE: kept_2{{$}}
# CHECK:       pulse.drive
# CHECK-LABEL: // CASE: kept_3{{$}}
# CHECK:       pulse.drive
# CHECK-LABEL: // CASE: kept_4{{$}}
# CHECK:       pulse.drive
# CHECK-LABEL: // CASE: kept_5{{$}}
# CHECK:       pulse.drive
# CHECK-LABEL: // CASE: kept_6{{$}}
# CHECK:       pulse.drive
# CHECK-LABEL: // CASE: kept_7{{$}}
# CHECK:       pulse.drive
# CHECK-LABEL: // CASE: kept_8{{$}}
# CHECK:       pulse.drive
# CHECK-LABEL: // CASE: kept_9{{$}}
# CHECK:       pulse.drive
# CHECK-LABEL: // CASE: kept_10{{$}}
# CHECK:       pulse.drive
# CHECK-LABEL: // CASE: kept_11{{$}}
# CHECK:       pulse.drive
