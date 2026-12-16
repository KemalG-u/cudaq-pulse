# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck --strict-whitespace %s

# Conditions on measurement results kept in a value, and tests of numbers
# results chose: no select is left, and an if only where a result decides.
# Replaces the IR checks of, from tests/kernel/test_measurement_conditions.py:
#   test_a_kept_condition_compiles_as_the_condition_in_the_if
#   test_a_test_of_numbers_results_chose_compiles_as_the_condition_on_the_results
#   test_an_operation_is_evaluated_for_at_most_4096_combinations
#   test_a_number_from_before_a_loop_is_tested_in_the_loop_with_one_made_there
# A test of numbers whose condition is True or False has no if in either
# program; any other has one in the program of its condition.

import math

import cudaq_pulse as pulse
from cudaq_pulse.quantum_systems import PhysicalQudit

PI_AMP = math.pi / 20  # square(40, PI_AMP) is a pi pulse

_DEVICE = pulse.quantum_system(
    name="three",
    qudits={i: PhysicalQudit(i, 5e9 + 1e8 * i, 0.0, 0.0, anharmonicity_hz=-2e8) for i in range(3)},
)


@pulse.classical(max_latency_ns=0)
def get_n() -> int:
    return 5


def _kernel(body: str) -> pulse.Kernel:
    """Readouts s0 and s1 of qudits a and b, *body* (which may drive the
    flag f), then a readout of the flag."""
    source = (
        "def k(a, b, c):\n"
        "    f, rf = get_drive_line(c), get_readout_line(c)\n"
        "    s0 = readout(get_readout_line(a), square(100, 0.05))\n"
        "    s1 = readout(get_readout_line(b), square(100, 0.05))\n"
        f"{body}"
        "    sync(f, rf)\n"
        "    readout(rf, square(100, 0.05))\n"
    )
    scope = {"PI_AMP": PI_AMP, "get_n": get_n, "math": math}
    exec(compile(source, "<conditions>", "exec"), scope)  # noqa: S102 - one kernel per case
    return pulse.kernel(scope["k"])


def _lower(body: str) -> pulse.ScheduledKernel:
    return pulse.compile(_kernel(body), quantum_system=_DEVICE).lower(*_DEVICE.qudits[:3])


_FLAG = "        drive(f, square(40, PI_AMP))\n"

# Numbers the results choose: a bit worth 1 and a bit worth 2.
_REGISTER = "    lo = 1 if s0 else 0\n    hi = 2 if s1 else 0\n"


def _register(bits: int, first: int = 0) -> str:
    """Readouts m<first> onwards of qudit a, and their weighted sum."""
    made = "".join(
        f"    m{i} = readout(get_readout_line(a), square(100, 0.05))\n"
        f"    b{i} = {1 << (i - first)} if m{i} else 0\n"
        for i in range(first, first + bits)
    )
    return (
        made + f"    r{first} = " + " + ".join(f"b{i}" for i in range(first, first + bits)) + "\n"
    )


def case(name, text):
    print(f"// CASE: {name}")
    print(text)


# test_a_kept_condition_compiles_as_the_condition_in_the_if
FORMS = [
    "s0 and not s1",
    "s0 or s1",
    "not s0 or s1",
    "not (s0 and s1)",
    "s1 if s0 else not s1",
    "s1 and s0",
]
for i, condition in enumerate(FORMS):
    case(f"kept_{i}", _lower(f"    x = {condition}\n    if x:\n{_FLAG}").mlir())

# test_a_test_of_numbers_results_chose_compiles_as_the_condition_on_the_results
NUMERIC = [
    ("lo + hi == 2", "not s0 and s1"),
    ("lo + hi", "s0 or s1"),
    ("lo + hi != 3", "not (s0 and s1)"),
    ("lo * hi", "s0 and s1"),
    ("lo - hi < 0", "s1"),
    ("lo + hi >= 2", "s1"),
    ("(lo + hi) % 2 == 0", "not s0"),
    ("lo + hi < 4", "True"),
    ("lo + hi < 0", "False"),
    ("(lo + hi) & 2", "s1"),
    ("lo | hi", "s0 or s1"),
    ("(lo == 1) & (hi == 2)", "s0 and s1"),
    ("~(lo + hi) == -3", "not s0 and s1"),
    ("(lo + hi) >> 1", "s1"),
    ("1 << (lo + hi) == 4", "not s0 and s1"),
    ("lo + hi in (2, 5)", "not s0 and s1"),
    ("lo + hi not in range(3)", "s0 and s1"),
    ("lo + hi in {0, 1, 2, 3}", "True"),
    ("lo + hi in ()", "False"),
    ("2 ** (hi * 2097152 - 1) > 1", "s1"),
    ("1 << (hi * 2097151 + 1) > 2", "s1"),
    ("3 ** (hi * 1300000) > 1", "s1"),
    ("7 ** (hi * 2000) > 1", "s1"),
    ("(7 if s0 else 3) ** (hi * 1984 + 1) > 7", "s1"),
    ("2 ** (hi * 2000) > 1", "s1"),
    ("((lo == 1) if s1 else (hi == 0)) + 1 == 2", "not s1 or s0"),
]
for i, (test, condition) in enumerate(NUMERIC):
    numeric = _lower(f"{_REGISTER}    if {test}:\n{_FLAG}").mlir()
    direct = _lower(f"    if {condition}:\n{_FLAG}").mlir()
    case(f"numeric_{i:02d}_direct", direct)
    if condition in ("True", "False"):
        case(f"numeric_{i:02d}_ifs", numeric)
    case(f"numeric_{i:02d}", numeric)

# test_an_operation_is_evaluated_for_at_most_4096_combinations
two = _register(6) + _register(6, 6)
case("combinations", _lower(two + "    if min(r0, r6, -1) == -1:\n" + _FLAG).mlir())

# test_a_number_from_before_a_loop_is_tested_in_the_loop_with_one_made_there
body = (
    "    lo = 1 if s0 else 0\n"
    "    for _ in range(3):\n"
    "        hi = 2 if readout(get_readout_line(b), square(100, 0.05)) else 0\n"
    "        if hi + lo == 3:\n    " + _FLAG
)
for name, threshold in (("rolled", 0), ("written_out", 10**6)):
    low = pulse.compile(_kernel(body), quantum_system=_DEVICE, unroll_threshold=threshold)
    case(f"before_a_loop_{name}", low.lower(*_DEVICE.qudits[:3]).mlir())

# CHECK-LABEL: // CASE: kept_0{{$}}
# CHECK-NOT: arith.select
# CHECK-NOT: pulse.selected_values

# CHECK-LABEL: // CASE: kept_1{{$}}
# CHECK-NOT: arith.select
# CHECK-NOT: pulse.selected_values

# CHECK-LABEL: // CASE: kept_2{{$}}
# CHECK-NOT: arith.select
# CHECK-NOT: pulse.selected_values

# CHECK-LABEL: // CASE: kept_3{{$}}
# CHECK-NOT: arith.select
# CHECK-NOT: pulse.selected_values

# CHECK-LABEL: // CASE: kept_4{{$}}
# CHECK-NOT: arith.select
# CHECK-NOT: pulse.selected_values

# CHECK-LABEL: // CASE: kept_5{{$}}
# CHECK-NOT: arith.select
# CHECK-NOT: pulse.selected_values

# CHECK-LABEL: // CASE: numeric_00_direct{{$}}
# CHECK: scf.if

# CHECK-LABEL: // CASE: numeric_00{{$}}
# CHECK-NOT: arith.select
# CHECK-NOT: pulse.selected_values

# CHECK-LABEL: // CASE: numeric_01_direct{{$}}
# CHECK: scf.if

# CHECK-LABEL: // CASE: numeric_01{{$}}
# CHECK-NOT: arith.select
# CHECK-NOT: pulse.selected_values

# CHECK-LABEL: // CASE: numeric_02_direct{{$}}
# CHECK: scf.if

# CHECK-LABEL: // CASE: numeric_02{{$}}
# CHECK-NOT: arith.select
# CHECK-NOT: pulse.selected_values

# CHECK-LABEL: // CASE: numeric_03_direct{{$}}
# CHECK: scf.if

# CHECK-LABEL: // CASE: numeric_03{{$}}
# CHECK-NOT: arith.select
# CHECK-NOT: pulse.selected_values

# CHECK-LABEL: // CASE: numeric_04_direct{{$}}
# CHECK: scf.if

# CHECK-LABEL: // CASE: numeric_04{{$}}
# CHECK-NOT: arith.select
# CHECK-NOT: pulse.selected_values

# CHECK-LABEL: // CASE: numeric_05_direct{{$}}
# CHECK: scf.if

# CHECK-LABEL: // CASE: numeric_05{{$}}
# CHECK-NOT: arith.select
# CHECK-NOT: pulse.selected_values

# CHECK-LABEL: // CASE: numeric_06_direct{{$}}
# CHECK: scf.if

# CHECK-LABEL: // CASE: numeric_06{{$}}
# CHECK-NOT: arith.select
# CHECK-NOT: pulse.selected_values

# CHECK-LABEL: // CASE: numeric_07_direct{{$}}
# CHECK-NOT: scf.if

# CHECK-LABEL: // CASE: numeric_07_ifs{{$}}
# CHECK-NOT: scf.if

# CHECK-LABEL: // CASE: numeric_07{{$}}
# CHECK-NOT: arith.select
# CHECK-NOT: pulse.selected_values

# CHECK-LABEL: // CASE: numeric_08_direct{{$}}
# CHECK-NOT: scf.if

# CHECK-LABEL: // CASE: numeric_08_ifs{{$}}
# CHECK-NOT: scf.if

# CHECK-LABEL: // CASE: numeric_08{{$}}
# CHECK-NOT: arith.select
# CHECK-NOT: pulse.selected_values

# CHECK-LABEL: // CASE: numeric_09_direct{{$}}
# CHECK: scf.if

# CHECK-LABEL: // CASE: numeric_09{{$}}
# CHECK-NOT: arith.select
# CHECK-NOT: pulse.selected_values

# CHECK-LABEL: // CASE: numeric_10_direct{{$}}
# CHECK: scf.if

# CHECK-LABEL: // CASE: numeric_10{{$}}
# CHECK-NOT: arith.select
# CHECK-NOT: pulse.selected_values

# CHECK-LABEL: // CASE: numeric_11_direct{{$}}
# CHECK: scf.if

# CHECK-LABEL: // CASE: numeric_11{{$}}
# CHECK-NOT: arith.select
# CHECK-NOT: pulse.selected_values

# CHECK-LABEL: // CASE: numeric_12_direct{{$}}
# CHECK: scf.if

# CHECK-LABEL: // CASE: numeric_12{{$}}
# CHECK-NOT: arith.select
# CHECK-NOT: pulse.selected_values

# CHECK-LABEL: // CASE: numeric_13_direct{{$}}
# CHECK: scf.if

# CHECK-LABEL: // CASE: numeric_13{{$}}
# CHECK-NOT: arith.select
# CHECK-NOT: pulse.selected_values

# CHECK-LABEL: // CASE: numeric_14_direct{{$}}
# CHECK: scf.if

# CHECK-LABEL: // CASE: numeric_14{{$}}
# CHECK-NOT: arith.select
# CHECK-NOT: pulse.selected_values

# CHECK-LABEL: // CASE: numeric_15_direct{{$}}
# CHECK: scf.if

# CHECK-LABEL: // CASE: numeric_15{{$}}
# CHECK-NOT: arith.select
# CHECK-NOT: pulse.selected_values

# CHECK-LABEL: // CASE: numeric_16_direct{{$}}
# CHECK: scf.if

# CHECK-LABEL: // CASE: numeric_16{{$}}
# CHECK-NOT: arith.select
# CHECK-NOT: pulse.selected_values

# CHECK-LABEL: // CASE: numeric_17_direct{{$}}
# CHECK-NOT: scf.if

# CHECK-LABEL: // CASE: numeric_17_ifs{{$}}
# CHECK-NOT: scf.if

# CHECK-LABEL: // CASE: numeric_17{{$}}
# CHECK-NOT: arith.select
# CHECK-NOT: pulse.selected_values

# CHECK-LABEL: // CASE: numeric_18_direct{{$}}
# CHECK-NOT: scf.if

# CHECK-LABEL: // CASE: numeric_18_ifs{{$}}
# CHECK-NOT: scf.if

# CHECK-LABEL: // CASE: numeric_18{{$}}
# CHECK-NOT: arith.select
# CHECK-NOT: pulse.selected_values

# CHECK-LABEL: // CASE: numeric_19_direct{{$}}
# CHECK: scf.if

# CHECK-LABEL: // CASE: numeric_19{{$}}
# CHECK-NOT: arith.select
# CHECK-NOT: pulse.selected_values

# CHECK-LABEL: // CASE: numeric_20_direct{{$}}
# CHECK: scf.if

# CHECK-LABEL: // CASE: numeric_20{{$}}
# CHECK-NOT: arith.select
# CHECK-NOT: pulse.selected_values

# CHECK-LABEL: // CASE: numeric_21_direct{{$}}
# CHECK: scf.if

# CHECK-LABEL: // CASE: numeric_21{{$}}
# CHECK-NOT: arith.select
# CHECK-NOT: pulse.selected_values

# CHECK-LABEL: // CASE: numeric_22_direct{{$}}
# CHECK: scf.if

# CHECK-LABEL: // CASE: numeric_22{{$}}
# CHECK-NOT: arith.select
# CHECK-NOT: pulse.selected_values

# CHECK-LABEL: // CASE: numeric_23_direct{{$}}
# CHECK: scf.if

# CHECK-LABEL: // CASE: numeric_23{{$}}
# CHECK-NOT: arith.select
# CHECK-NOT: pulse.selected_values

# CHECK-LABEL: // CASE: numeric_24_direct{{$}}
# CHECK: scf.if

# CHECK-LABEL: // CASE: numeric_24{{$}}
# CHECK-NOT: arith.select
# CHECK-NOT: pulse.selected_values

# CHECK-LABEL: // CASE: numeric_25_direct{{$}}
# CHECK: scf.if

# CHECK-LABEL: // CASE: numeric_25{{$}}
# CHECK-NOT: arith.select
# CHECK-NOT: pulse.selected_values

# CHECK-LABEL: // CASE: combinations{{$}}
# CHECK-NOT: scf.if

# CHECK-LABEL: // CASE: before_a_loop_rolled{{$}}
# CHECK: scf.for

# CHECK-LABEL: // CASE: before_a_loop_written_out{{$}}
# CHECK-NOT: scf.for
