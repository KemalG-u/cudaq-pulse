# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck --strict-whitespace %s

# Python syntax inside kernels: the traced ops, one kind a line, or the
# durations and widths of their pulses. Replaces, from
# tests/kernel/test_python_syntax.py, the op checks of:
#   test_star_arguments_mix_with_positional_and_keyword_arguments
#   test_decorated_helpers_from_the_friction_log_are_inlined
#   test_lines_in_dicts_and_nested_lists_stay_current
#   test_a_rolled_loop_carries_a_line_read_from_a_list
#   test_pop_insert_extend_and_del_on_lists_of_lines_from_the_friction_log
#   test_a_comprehension_collects_measurements
#   test_nested_filtered_set_and_dict_comprehensions
#   test_comprehension_inside_a_rolled_loop_and_over_range
#   test_generator_expressions_emit_pulses_in_order_and_collect_readouts
#   test_slice_assignment

import functools
import os
import sys
from pathlib import Path

import cudaq_pulse as pulse
from cudaq_pulse.quantum_systems._registry import ENV_VAR, register_quantum_system

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tests._handles import Q, ladder_target  # noqa: E402
from tests._ir import python_ir  # noqa: E402

# As the suite does, the process quantum system is the ladder of 8192 qudits.
register_quantum_system("ladder", lambda arg: ladder_target(int(arg) if arg else 64))
os.environ[ENV_VAR] = "ladder:8192"
os.environ.setdefault("CUDAQ_PULSE_VERIFY", "1")


def kinds(kernel, *args):
    return "\n".join(op.kind for op in python_ir(kernel, *args).ops)


def attrs(kernel, kind, name, *args):
    ops = python_ir(kernel, *args).ops
    return repr([float(op.attrs[name]) for op in ops if op.kind == kind])


def case(name, text):
    print(f"// CASE: {name}")
    print(text)


def _passthrough(f):
    @functools.wraps(f)
    def wrapper(*args, **kwargs):
        return f(*args, **kwargs)

    return wrapper


@_passthrough
def _decorated_x(d, n):
    drive(d, square(n, 0.1))


@_passthrough
def _decorated_wave(n):
    return square(n, 0.2)


def star_arguments():
    def helper(d, t, n, amp=0.1):
        drive(d, square(n, amp), tone=t)

    @pulse.kernel
    def k(q):
        d = get_drive_line(q)
        args = (d, d.tone)
        opts = {"amp": 0.3}
        helper(*args, 16, **opts)
        helper(d, d.tone, *[8], **{"amp": 0.2})
        drive(d, gaussian(*(40, 0.1), **{"sigma": 10.0}))

    case("star_sigmas", attrs(k, "pulse.gaussian", "sigma", Q[0]))


# CHECK-LABEL: // CASE: star_sigmas{{$}}
# CHECK-NEXT:  {{^}}[10.0]{{$}}


def decorated_helpers():
    @pulse.kernel
    def k(q):
        d = get_drive_line(q)
        _decorated_x(d, 14)
        drive(d, _decorated_wave(10))

    case("decorated_squares", attrs(k, "pulse.square", "duration", Q[0]))


# CHECK-LABEL: // CASE: decorated_squares{{$}}
# CHECK-NEXT:  {{^}}[14.0, 10.0]{{$}}


def lines_in_dicts_and_nested_lists():
    @pulse.kernel
    def k(qudits):
        by_name = {}
        nested = []
        for i, q in enumerate(qudits):
            by_name[f"q{i}"] = get_drive_line(q)
            nested.append([get_drive_line(q)])
        for _ in range(3):
            d = by_name["q0"]
            drive(d, square(8, 0.1))
            drive(nested[1][0], square(8, 0.1))

    case("dicts_loops", kinds(k, Q[0:2]))


# CHECK-LABEL: // CASE: dicts_loops{{$}}
# CHECK:       {{^}}scf.for{{$}}
# CHECK-NOT:   {{^}}scf.for{{$}}


def rolled_loop_carries_a_line_from_a_list():
    @pulse.kernel
    def k(q):
        lines = [get_drive_line(q)]
        for _ in range(20):
            drive(lines[0], square(8, 0.1))
        drive(lines[0], square(8, 0.2))

    case("list_line_loops", kinds(k, Q[0]))


# CHECK-LABEL: // CASE: list_line_loops{{$}}
# CHECK:       {{^}}scf.for{{$}}
# CHECK-NOT:   {{^}}scf.for{{$}}


def pop_insert_extend_and_del():
    @pulse.kernel
    def reshaped(q0, q1, q2):
        ds, ts = [], []
        for q in (q0, q1):
            d = get_drive_line(q)
            t = d.tone
            ds.append(d)
            ts.append(t)
        d2 = get_drive_line(q2)
        ds.insert(0, d2)
        ts.insert(0, d2.tone)
        for d, t in zip(ds, ts, strict=True):
            drive(d, square(10, 0.1), tone=t)
        ds.extend([ds.pop(0)])
        ts.extend([ts.pop(0)])
        del ds[0]
        del ts[0]
        for d, t in zip(ds, ts, strict=True):
            drive(d, square(10, 0.1), tone=t)

    case("reshaped_drives", kinds(reshaped, Q[0], Q[1], Q[2]))


# CHECK-LABEL: // CASE: reshaped_drives{{$}}
# CHECK-COUNT-5: {{^}}pulse.drive{{$}}
# CHECK-NOT:   {{^}}pulse.drive{{$}}


def comprehension_collects_measurements():
    @pulse.kernel
    def rounds(q):
        r = get_readout_line(q)
        ms = [readout(r, square(100, 0.05)) for _ in range(12)]
        assert len(ms) == 12

    text = kinds(rounds, Q[0])
    case("comprehension_readouts", text)
    case("comprehension_no_loop", text)


# CHECK-LABEL: // CASE: comprehension_readouts{{$}}
# CHECK-COUNT-12: {{^}}pulse.readout{{$}}
# CHECK-NOT:   {{^}}pulse.readout{{$}}
# CHECK-LABEL: // CASE: comprehension_no_loop{{$}}
# CHECK-NOT:   {{^}}scf.for{{$}}


def nested_filtered_set_and_dict_comprehensions():
    @pulse.kernel
    def k(q):
        d = get_drive_line(q)
        grid = [[i * j for j in range(3)] for i in range(3)]
        flat = [x for row in grid for x in row if x % 2 == 0]
        unique = {x % 3 for x in flat}
        pairs = {k: v for k, v in zip("ab", (8, 16), strict=True)}
        literal = {8, 16}
        for n in sorted(unique | literal):
            drive(d, square(n + pairs["a"], 0.1))

    case("filtered_squares", attrs(k, "pulse.square", "duration", Q[0]))


# CHECK-LABEL: // CASE: filtered_squares{{$}}
# CHECK-NEXT:  {{^}}[8.0, 9.0, 10.0, 16.0, 24.0]{{$}}


def comprehension_inside_a_rolled_loop():
    @pulse.kernel
    def k(q):
        d = get_drive_line(q)
        for _ in range(20):
            ws = [8 for j in range(2)]
            drive(d, square(ws[0], 0.1))

    case("rolled_comprehension_loops", kinds(k, Q[0]))


# CHECK-LABEL: // CASE: rolled_comprehension_loops{{$}}
# CHECK:       {{^}}scf.for{{$}}
# CHECK-NOT:   {{^}}scf.for{{$}}


def generator_expressions():
    @pulse.kernel
    def rounds(q):
        d = get_drive_line(q)
        r = get_readout_line(q)
        ms = tuple(readout(r, square(100, 0.05)) for _ in range(3))
        assert len(ms) == 3
        for _ in range(20):
            drive(d, square(sum(8 for _ in range(2)), 0.1))

    text = kinds(rounds, Q[0])
    case("generator_readouts", text)
    case("generator_loops", text)


# CHECK-LABEL: // CASE: generator_readouts{{$}}
# CHECK-COUNT-3: {{^}}pulse.readout{{$}}
# CHECK-NOT:   {{^}}pulse.readout{{$}}
# CHECK-LABEL: // CASE: generator_loops{{$}}
# CHECK:       {{^}}scf.for{{$}}
# CHECK-NOT:   {{^}}scf.for{{$}}


def slice_assignment():
    @pulse.kernel
    def k(q):
        d = get_drive_line(q)
        xs = [8, 8, 8, 8]
        start = 1
        xs[start:3] = [16]
        xs[:1] = [24, 32]
        for n in xs:
            drive(d, square(n, 0.1))

    case("slice_squares", attrs(k, "pulse.square", "duration", Q[0]))


# CHECK-LABEL: // CASE: slice_squares{{$}}
# CHECK-NEXT:  {{^}}[24.0, 32.0, 16.0, 8.0]{{$}}


star_arguments()
decorated_helpers()
lines_in_dicts_and_nested_lists()
rolled_loop_carries_a_line_from_a_list()
pop_insert_extend_and_del()
comprehension_collects_measurements()
nested_filtered_set_and_dict_comprehensions()
comprehension_inside_a_rolled_loop()
generator_expressions()
slice_assignment()
