# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck --strict-whitespace %s

# Kernels that call classical functions: submit, result, links and answers
# as classical ops. Replaces, from tests/classical/test_frontend.py:
#   test_submit_and_result_become_classical_ops
#   test_answers_set_pulse_parameters
#   test_branch_on_a_comparison_of_an_integer_answer
#   test_branch_on_a_float_answer_and_its_negation
#   test_not_on_an_answer_bit
#   test_link_is_threaded_through_a_rolled_loop
#   test_link_is_threaded_through_branch_arms
#   test_two_links_get_two_link_values
#   test_result_twice_is_one_wait
#   test_timeout_at_the_call_gives_an_ok_bit
#   test_several_results_come_back_as_a_tuple

import math
import sys
from pathlib import Path

import cudaq_pulse as pulse
from cudaq_pulse import classical

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tests._handles import Q  # noqa: E402


@pulse.classical(max_latency_ns=500)
def echo(bits: pulse.Bits) -> pulse.Bits:
    return [bits[0]]


@pulse.classical(max_latency_ns=100, link=1)
def double(x: float) -> float:
    return 2 * x


@pulse.classical(max_latency_ns=200)
def choose(levels: list[int]) -> int:
    return levels[0]


@pulse.classical(name="slow", max_latency_ns=1, latency_mode="blocking")
def _slow() -> float:
    return 1.0


@classical.external(name="sink", max_latency_ns=1)
def _sink(x: float) -> None: ...


def _mlir(kernel, *args, **options):
    return pulse.compile(kernel, **options).lower(*args).mlir()


def case(name, text):
    print(f"// CASE: {name}")
    print(text)


@pulse.kernel
def _reset(q):
    d = get_drive_line(q)
    r = get_readout_line(q)
    m = readout(r, square(200, 0.05))
    fix = echo.submit([m]).result()
    if fix[0]:
        drive(d, square(40, math.pi / 20))


# test_submit_and_result_become_classical_ops
text = _mlir(_reset, Q[0])
for name in ("callable", "get_link", "submit", "wait", "if", "not"):
    case(f"reset_{name}", text)


# test_answers_set_pulse_parameters
@pulse.kernel
def k(q):
    d = get_drive_line(q)
    a = double.submit(0.25).result()
    shift_phase(d.tone, a)
    shift_frequency(d.tone, 1e6 * a)
    drive(d, gaussian(40, a * 0.5 + 0.1, 10.0))


text = _mlir(k, Q[0])
for name in ("shift_phase", "shift_frequency", "mulf", "addf"):
    case(f"parameters_{name}", text)

# test_branch_on_a_comparison_of_an_integer_answer
COMPARES = {"eq": "== 2", "ne": "!= 2", "lt": "< 2", "le": "<= 2", "gt": "> 2", "ge": ">= 2"}
for name, compare in COMPARES.items():
    namespace = {}
    exec(  # noqa: S102 - builds one kernel per comparison operator
        "def body(q):\n"
        "    d = get_drive_line(q)\n"
        "    r = get_readout_line(q)\n"
        "    m = readout(r, square(100, 0.05))\n"
        "    setting = choose.submit([m]).result()\n"
        f"    if setting {compare}:\n"
        "        drive(d, square(40, 0.1))\n",
        {"choose": choose},
        namespace,
    )
    case(f"compare_{name}", _mlir(pulse.kernel(namespace["body"]), Q[0]))


# test_branch_on_a_float_answer_and_its_negation
@pulse.kernel
def k(q):
    d = get_drive_line(q)
    x = double.submit(0.3).result()
    if x > 0.5:
        drive(d, square(40, 0.1))
    if not x:
        drive(d, square(40, 0.2))


case("float_answer", _mlir(k, Q[0]))


# test_not_on_an_answer_bit
@pulse.kernel
def k(q):
    d = get_drive_line(q)
    r = get_readout_line(q)
    m = readout(r, square(100, 0.05))
    fix = echo.submit([m]).result()
    if not fix[0]:
        drive(d, square(40, 0.1))


case("not_a_bit", _mlir(k, Q[0]))


# test_link_is_threaded_through_a_rolled_loop
@pulse.kernel
def k(q):
    d = get_drive_line(q)
    r = get_readout_line(q)
    for _ in range(50):
        m = readout(r, square(100, 0.05))
        if echo.submit([m]).result()[0]:
            drive(d, square(40, 0.1))


text = _mlir(k, Q[0], unroll_threshold=0)
case("rolled_loop", text)
case("rolled_loop_get_link", text)


# test_link_is_threaded_through_branch_arms
@pulse.kernel
def k(q):
    d = get_drive_line(q)
    r = get_readout_line(q)
    m = readout(r, square(100, 0.05))
    if m:
        double.submit(1.0)
    else:
        drive(d, square(40, 0.1))
    a = double.submit(2.0).result()
    drive(d, square(40, a))


text = _mlir(k, Q[0])
case("branch_arms", text)
case("branch_arms_get_link", text)


# test_two_links_get_two_link_values
@pulse.kernel
def k(q):
    d = get_drive_line(q)
    r = get_readout_line(q)
    m = readout(r, square(100, 0.05))
    a = echo.submit([m])
    b = double.submit(0.5)
    if a.result()[0]:
        drive(d, square(40, b.result()))


text = _mlir(k, Q[0])
case("two_links_0", text)
case("two_links_1", text)


# test_result_twice_is_one_wait
@pulse.kernel
def k(q):
    d = get_drive_line(q)
    a = double.submit(0.5)
    drive(d, square(40, a.result()))
    drive(d, square(40, a.result()))


case("one_wait", _mlir(k, Q[0]))


# test_timeout_at_the_call_gives_an_ok_bit
@pulse.kernel
def k(q):
    d = get_drive_line(q)
    ok, value = double.submit(0.5).result(timeout=50)
    if ok:
        drive(d, square(40, value))


case("timeout", _mlir(k, Q[0]))


# test_several_results_come_back_as_a_tuple
@pulse.classical(max_latency_ns=10)
def fit(p: list[complex]) -> tuple[float, list[float]]:
    return (0.0, [0.0, 0.0])


@pulse.kernel
def k(q):
    d = get_drive_line(q)
    r = get_readout_line(q)
    a = readout(r, square(100, 0.05))
    b = readout(r, square(100, 0.05))
    shift, (x, y) = fit.submit([a, b]).result()
    drive(d, square(40, shift + x + y))


case("tuple", _mlir(k, Q[0]))

# CHECK-LABEL: // CASE: reset_callable{{$}}
# CHECK:       {{classical.callable @echo__1 \{.*args = \["bits:1"\]}}

# CHECK-LABEL: // CASE: reset_get_link{{$}}
# CHECK:       classical.get_link {device = 0 : i64}

# CHECK-LABEL: // CASE: reset_submit{{$}}
# CHECK:       {{classical.submit %[^[:space:]]+, @echo__1\(%result\)}}

# CHECK-LABEL: // CASE: reset_wait{{$}}
# CHECK:       {{classical.wait %future, @echo__1 .*: i1}}

# CHECK-LABEL: // CASE: reset_if{{$}}
# CHECK:       {{scf.if %[0-9]+ -> }}

# CHECK-LABEL: // CASE: reset_not{{$}}
# CHECK-NOT:   pulse.is_set

# CHECK-LABEL: // CASE: parameters_shift_phase{{$}}
# CHECK:       pulse.shift_phase

# CHECK-LABEL: // CASE: parameters_shift_frequency{{$}}
# CHECK:       pulse.shift_frequency

# CHECK-LABEL: // CASE: parameters_mulf{{$}}
# CHECK:       arith.mulf

# CHECK-LABEL: // CASE: parameters_addf{{$}}
# CHECK:       arith.addf

# CHECK-LABEL: // CASE: compare_eq{{$}}
# CHECK:       arith.cmpi

# CHECK-LABEL: // CASE: compare_ne{{$}}
# CHECK:       arith.cmpi

# CHECK-LABEL: // CASE: compare_lt{{$}}
# CHECK:       arith.cmpi

# CHECK-LABEL: // CASE: compare_le{{$}}
# CHECK:       arith.cmpi

# CHECK-LABEL: // CASE: compare_gt{{$}}
# CHECK:       arith.cmpi

# CHECK-LABEL: // CASE: compare_ge{{$}}
# CHECK:       arith.cmpi

# CHECK-LABEL: // CASE: float_answer{{$}}
# CHECK-COUNT-2: arith.cmpf
# CHECK-NOT:   arith.cmpf

# CHECK-LABEL: // CASE: not_a_bit{{$}}
# CHECK:       scf.if

# CHECK-LABEL: // CASE: rolled_loop{{$}}
# CHECK:       {{scf.for .*iter_args\(.*\) -> \(.*!classical.link}}

# CHECK-LABEL: // CASE: rolled_loop_get_link{{$}}
# CHECK:       classical.get_link
# CHECK-NOT:   classical.get_link

# CHECK-LABEL: // CASE: branch_arms{{$}}
# CHECK:       {{scf.if .* -> \(.*!classical.link}}

# CHECK-LABEL: // CASE: branch_arms_get_link{{$}}
# CHECK:       classical.get_link
# CHECK-NOT:   classical.get_link

# CHECK-LABEL: // CASE: two_links_0{{$}}
# CHECK:       classical.get_link {device = 0 : i64}

# CHECK-LABEL: // CASE: two_links_1{{$}}
# CHECK:       classical.get_link {device = 1 : i64}

# CHECK-LABEL: // CASE: one_wait{{$}}
# CHECK:       classical.wait
# CHECK-NOT:   classical.wait

# CHECK-LABEL: // CASE: timeout{{$}}
# CHECK:       {{classical.wait .*timeout_ns = 5.0+e\+01.*: i1, f64}}

# CHECK-LABEL: // CASE: tuple{{$}}
# CHECK:       {{classical.wait .*: f64, f64, f64}}
