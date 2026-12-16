# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck --strict-whitespace %s

# Kernels that branch on conditions known only at run time: answers of
# classical calls, measurement results and float arguments. Replaces the IR
# checks of, from tests/kernel/test_runtime_conditions.py:
#   test_a_comparison_of_conditions_is_one_runtime_branch
#   test_bool_of_a_measurement_is_a_runtime_branch
#   test_a_chained_comparison_with_code_after_it_is_two_branches
#   test_float_arguments_in_compared_conditions_specialize
#   test_a_chosen_condition_is_one_compare_of_both_answers

import itertools
import math
import sys
import warnings
from pathlib import Path

import cudaq_pulse as pulse
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tests._handles import Q  # noqa: E402

PI_AMP = math.pi / 20  # square(40, PI_AMP) is a pi pulse at 2 GHz


def _answers(n=5, x=0.05, b=1):
    def get_n() -> int:
        return n

    def get_x() -> float:
        return x

    def get_b() -> bool:
        return bool(b)

    return {f.__name__: pulse.classical(f, max_latency_ns=0) for f in (get_n, get_x, get_b)}


def _kernel(condition, namespace=None, prelude="", after="    wait(d, 8)\n"):
    """A kernel that takes n (int), x (float) and b (bits) answers and drives
    a pi pulse when *condition* holds."""
    source = (
        "def body(q):\n"
        "    d = get_drive_line(q)\n"
        "    r = get_readout_line(q)\n"
        "    m = readout(r, square(100, 0.05))\n"
        "    n = get_n.submit().result()\n"
        "    x = get_x.submit().result()\n"
        "    b = get_b.submit().result()\n"
        "    sync(d, r)\n"
        f"{prelude}"
        f"    if {condition}:\n"
        "        drive(d, square(40, PI_AMP))\n"
        f"{after}"
    )
    scope = {**(namespace or _answers()), "PI_AMP": PI_AMP, "np": np}
    exec(compile(source, "<conditions>", "exec"), scope)  # noqa: S102 - one kernel per condition
    return pulse.kernel(scope["body"])


def _mlir(condition):
    return pulse.compile(_kernel(condition)).lower(Q[0]).mlir()


def _mlir_with(prelude, condition):
    return pulse.compile(_kernel(condition, prelude=prelude)).lower(Q[0]).mlir()


def case(name, text):
    print(f"// CASE: {name}")
    print(text)


# test_a_comparison_of_conditions_is_one_runtime_branch
COMPARISONS = [
    "(n > 3) == (x > 0.1)",
    "(n > 3) != (x > 0.1)",
    "(n > 3) ^ (x > 0.1)",
    "b == (x > 0.1)",
    "((n > 3) == (x > 0.1)) == (n < 7)",
    "(n > 3) == False",
    "(not b) == (x > 0.1)",
    "(n > 3) & (x > 0.1)",
    "(n > 3) | (x > 0.1)",
    "b & (n > 3)",
    "(n > 3) == True",
    "True == (n > 3)",
    "(n > 3) != False",
    "bool(n > 3)",
    "b == True",
    "True & (n > 3)",
    "(n > 3) | False",
    "(n > 3) == np.True_",
]
for i, condition in enumerate(COMPARISONS):
    case(f"comparison_{i:02d}", _mlir(condition))

# test_bool_of_a_measurement_is_a_runtime_branch
for name, condition in (("bool_m", "bool(m)"), ("bool_not_m", "bool(not m)")):
    text = _mlir(condition)
    case(f"{name}_ifs", text)
    case(f"{name}_is_set", text)

# test_a_chained_comparison_with_code_after_it_is_two_branches
case("chained", _mlir("1 < n < 7"))

# test_float_arguments_in_compared_conditions_specialize
warnings.simplefilter("ignore", RuntimeWarning)
FLOATS = [
    "(x > 0.1) == (y > 0.2)",
    "(x > 0.1) != (y > 0.2)",
    "(x > 0.1) ^ (y > 0.2)",
    "(x > 0.1) == True",
    "(x > 0.1) is True",
    "(x > 0.1) < (y > 0.2)",
    "(x > 0.1) & (y > 0.2)",
    "(x > 0.1) | (y > 0.2)",
    "x in (0.05, 0.2)",
    "x in {0.05, 0.2}",
    "y not in {0.5: 1}",
]
for i, condition in enumerate(FLOATS):
    scope = {}
    exec(  # noqa: S102 - one kernel per condition
        "def body(q, x: float, y: float):\n"
        "    d = get_drive_line(q)\n"
        f"    if {condition}:\n"
        "        drive(d, square(40, 0.2))\n"
        "    wait(d, 8)\n",
        scope,
    )
    kernel = pulse.compile(pulse.kernel(scope["body"]))
    for x, y in itertools.product((0.05, 0.5), (0.05, 0.5)):
        case(f"float_{i:02d}_{x}_{y}", kernel.lower(Q[0], x, y).mlir())

# test_a_chosen_condition_is_one_compare_of_both_answers
text = _mlir_with("    c = (n > 3) and (x > 0.1)\n", "c")
for name in ("ifs", "andi", "compares"):
    case(f"chosen_{name}", text)

# CHECK-LABEL: // CASE: comparison_00{{$}}
# CHECK: scf.if
# CHECK-NOT: scf.if

# CHECK-LABEL: // CASE: comparison_01{{$}}
# CHECK: scf.if
# CHECK-NOT: scf.if

# CHECK-LABEL: // CASE: comparison_02{{$}}
# CHECK: scf.if
# CHECK-NOT: scf.if

# CHECK-LABEL: // CASE: comparison_03{{$}}
# CHECK: scf.if
# CHECK-NOT: scf.if

# CHECK-LABEL: // CASE: comparison_04{{$}}
# CHECK: scf.if
# CHECK-NOT: scf.if

# CHECK-LABEL: // CASE: comparison_05{{$}}
# CHECK: scf.if
# CHECK-NOT: scf.if

# CHECK-LABEL: // CASE: comparison_06{{$}}
# CHECK: scf.if
# CHECK-NOT: scf.if

# CHECK-LABEL: // CASE: comparison_07{{$}}
# CHECK: scf.if
# CHECK-NOT: scf.if

# CHECK-LABEL: // CASE: comparison_08{{$}}
# CHECK: scf.if
# CHECK-NOT: scf.if

# CHECK-LABEL: // CASE: comparison_09{{$}}
# CHECK: scf.if
# CHECK-NOT: scf.if

# CHECK-LABEL: // CASE: comparison_10{{$}}
# CHECK: scf.if
# CHECK-NOT: scf.if

# CHECK-LABEL: // CASE: comparison_11{{$}}
# CHECK: scf.if
# CHECK-NOT: scf.if

# CHECK-LABEL: // CASE: comparison_12{{$}}
# CHECK: scf.if
# CHECK-NOT: scf.if

# CHECK-LABEL: // CASE: comparison_13{{$}}
# CHECK: scf.if
# CHECK-NOT: scf.if

# CHECK-LABEL: // CASE: comparison_14{{$}}
# CHECK: scf.if
# CHECK-NOT: scf.if

# CHECK-LABEL: // CASE: comparison_15{{$}}
# CHECK: scf.if
# CHECK-NOT: scf.if

# CHECK-LABEL: // CASE: comparison_16{{$}}
# CHECK: scf.if
# CHECK-NOT: scf.if

# CHECK-LABEL: // CASE: comparison_17{{$}}
# CHECK: scf.if
# CHECK-NOT: scf.if

# CHECK-LABEL: // CASE: bool_m_ifs{{$}}
# CHECK: scf.if
# CHECK-NOT: scf.if

# CHECK-LABEL: // CASE: bool_m_is_set{{$}}
# CHECK: pulse.is_set

# CHECK-LABEL: // CASE: bool_not_m_ifs{{$}}
# CHECK: scf.if
# CHECK-NOT: scf.if

# CHECK-LABEL: // CASE: bool_not_m_is_set{{$}}
# CHECK: pulse.is_set

# CHECK-LABEL: // CASE: chained{{$}}
# CHECK-COUNT-2: scf.if
# CHECK-NOT: scf.if

# CHECK-LABEL: // CASE: float_00_0.05_0.05{{$}}
# CHECK: {{pulse\.drive([^[:alnum:]_]|$)}}

# CHECK-LABEL: // CASE: float_00_0.05_0.5{{$}}
# CHECK-NOT: {{pulse\.drive([^[:alnum:]_]|$)}}

# CHECK-LABEL: // CASE: float_00_0.5_0.05{{$}}
# CHECK-NOT: {{pulse\.drive([^[:alnum:]_]|$)}}

# CHECK-LABEL: // CASE: float_00_0.5_0.5{{$}}
# CHECK: {{pulse\.drive([^[:alnum:]_]|$)}}

# CHECK-LABEL: // CASE: float_01_0.05_0.05{{$}}
# CHECK-NOT: {{pulse\.drive([^[:alnum:]_]|$)}}

# CHECK-LABEL: // CASE: float_01_0.05_0.5{{$}}
# CHECK: {{pulse\.drive([^[:alnum:]_]|$)}}

# CHECK-LABEL: // CASE: float_01_0.5_0.05{{$}}
# CHECK: {{pulse\.drive([^[:alnum:]_]|$)}}

# CHECK-LABEL: // CASE: float_01_0.5_0.5{{$}}
# CHECK-NOT: {{pulse\.drive([^[:alnum:]_]|$)}}

# CHECK-LABEL: // CASE: float_02_0.05_0.05{{$}}
# CHECK-NOT: {{pulse\.drive([^[:alnum:]_]|$)}}

# CHECK-LABEL: // CASE: float_02_0.05_0.5{{$}}
# CHECK: {{pulse\.drive([^[:alnum:]_]|$)}}

# CHECK-LABEL: // CASE: float_02_0.5_0.05{{$}}
# CHECK: {{pulse\.drive([^[:alnum:]_]|$)}}

# CHECK-LABEL: // CASE: float_02_0.5_0.5{{$}}
# CHECK-NOT: {{pulse\.drive([^[:alnum:]_]|$)}}

# CHECK-LABEL: // CASE: float_03_0.05_0.05{{$}}
# CHECK-NOT: {{pulse\.drive([^[:alnum:]_]|$)}}

# CHECK-LABEL: // CASE: float_03_0.05_0.5{{$}}
# CHECK-NOT: {{pulse\.drive([^[:alnum:]_]|$)}}

# CHECK-LABEL: // CASE: float_03_0.5_0.05{{$}}
# CHECK: {{pulse\.drive([^[:alnum:]_]|$)}}

# CHECK-LABEL: // CASE: float_03_0.5_0.5{{$}}
# CHECK: {{pulse\.drive([^[:alnum:]_]|$)}}

# CHECK-LABEL: // CASE: float_04_0.05_0.05{{$}}
# CHECK-NOT: {{pulse\.drive([^[:alnum:]_]|$)}}

# CHECK-LABEL: // CASE: float_04_0.05_0.5{{$}}
# CHECK-NOT: {{pulse\.drive([^[:alnum:]_]|$)}}

# CHECK-LABEL: // CASE: float_04_0.5_0.05{{$}}
# CHECK: {{pulse\.drive([^[:alnum:]_]|$)}}

# CHECK-LABEL: // CASE: float_04_0.5_0.5{{$}}
# CHECK: {{pulse\.drive([^[:alnum:]_]|$)}}

# CHECK-LABEL: // CASE: float_05_0.05_0.05{{$}}
# CHECK-NOT: {{pulse\.drive([^[:alnum:]_]|$)}}

# CHECK-LABEL: // CASE: float_05_0.05_0.5{{$}}
# CHECK: {{pulse\.drive([^[:alnum:]_]|$)}}

# CHECK-LABEL: // CASE: float_05_0.5_0.05{{$}}
# CHECK-NOT: {{pulse\.drive([^[:alnum:]_]|$)}}

# CHECK-LABEL: // CASE: float_05_0.5_0.5{{$}}
# CHECK-NOT: {{pulse\.drive([^[:alnum:]_]|$)}}

# CHECK-LABEL: // CASE: float_06_0.05_0.05{{$}}
# CHECK-NOT: {{pulse\.drive([^[:alnum:]_]|$)}}

# CHECK-LABEL: // CASE: float_06_0.05_0.5{{$}}
# CHECK-NOT: {{pulse\.drive([^[:alnum:]_]|$)}}

# CHECK-LABEL: // CASE: float_06_0.5_0.05{{$}}
# CHECK-NOT: {{pulse\.drive([^[:alnum:]_]|$)}}

# CHECK-LABEL: // CASE: float_06_0.5_0.5{{$}}
# CHECK: {{pulse\.drive([^[:alnum:]_]|$)}}

# CHECK-LABEL: // CASE: float_07_0.05_0.05{{$}}
# CHECK-NOT: {{pulse\.drive([^[:alnum:]_]|$)}}

# CHECK-LABEL: // CASE: float_07_0.05_0.5{{$}}
# CHECK: {{pulse\.drive([^[:alnum:]_]|$)}}

# CHECK-LABEL: // CASE: float_07_0.5_0.05{{$}}
# CHECK: {{pulse\.drive([^[:alnum:]_]|$)}}

# CHECK-LABEL: // CASE: float_07_0.5_0.5{{$}}
# CHECK: {{pulse\.drive([^[:alnum:]_]|$)}}

# CHECK-LABEL: // CASE: float_08_0.05_0.05{{$}}
# CHECK: {{pulse\.drive([^[:alnum:]_]|$)}}

# CHECK-LABEL: // CASE: float_08_0.05_0.5{{$}}
# CHECK: {{pulse\.drive([^[:alnum:]_]|$)}}

# CHECK-LABEL: // CASE: float_08_0.5_0.05{{$}}
# CHECK-NOT: {{pulse\.drive([^[:alnum:]_]|$)}}

# CHECK-LABEL: // CASE: float_08_0.5_0.5{{$}}
# CHECK-NOT: {{pulse\.drive([^[:alnum:]_]|$)}}

# CHECK-LABEL: // CASE: float_09_0.05_0.05{{$}}
# CHECK: {{pulse\.drive([^[:alnum:]_]|$)}}

# CHECK-LABEL: // CASE: float_09_0.05_0.5{{$}}
# CHECK: {{pulse\.drive([^[:alnum:]_]|$)}}

# CHECK-LABEL: // CASE: float_09_0.5_0.05{{$}}
# CHECK-NOT: {{pulse\.drive([^[:alnum:]_]|$)}}

# CHECK-LABEL: // CASE: float_09_0.5_0.5{{$}}
# CHECK-NOT: {{pulse\.drive([^[:alnum:]_]|$)}}

# CHECK-LABEL: // CASE: float_10_0.05_0.05{{$}}
# CHECK: {{pulse\.drive([^[:alnum:]_]|$)}}

# CHECK-LABEL: // CASE: float_10_0.05_0.5{{$}}
# CHECK-NOT: {{pulse\.drive([^[:alnum:]_]|$)}}

# CHECK-LABEL: // CASE: float_10_0.5_0.05{{$}}
# CHECK: {{pulse\.drive([^[:alnum:]_]|$)}}

# CHECK-LABEL: // CASE: float_10_0.5_0.5{{$}}
# CHECK-NOT: {{pulse\.drive([^[:alnum:]_]|$)}}

# CHECK-LABEL: // CASE: chosen_ifs{{$}}
# CHECK: scf.if
# CHECK-NOT: scf.if

# CHECK-LABEL: // CASE: chosen_andi{{$}}
# CHECK: arith.andi
# CHECK-NOT: arith.andi

# CHECK-LABEL: // CASE: chosen_compares{{$}}
# CHECK-COUNT-2: {{arith\.cmp[if] }}
# CHECK-NOT: {{arith\.cmp[if] }}
