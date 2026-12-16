# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck --strict-whitespace %s

# Numbers chosen by an if on a measurement: the ops the frontend traces (one
# kind a line) and the lowered modules, with each op in the arms or with
# values taken at run time. As the suite does, the process quantum system is
# the ladder of 8192 qudits (tests/conftest.py). Replaces, from
# tests/kernel/test_measurement_choice.py:
#   test_the_op_given_a_choice_is_emitted_in_each_arm
#   test_elif_chains_and_nested_ifs_choose_like_the_op_in_the_arms
#   test_choices_on_two_measurements_combine
#   test_arithmetic_casts_and_pure_calls_apply_to_each_value
#   test_a_choice_as_a_condition_branches_on_its_measurement
#   test_a_kept_number_is_right_in_a_rolled_loop_too
#   test_a_choice_made_in_a_rolled_body_stays_rolled
#   test_a_choice_carried_by_a_loop_unrolls_it
#   test_without_a_target_that_takes_values_at_run_time_each_op_runs_in_the_arms
#   test_a_value_taken_at_run_time_is_selected_once_and_read_by_every_use
#   test_run_time_values_do_not_grow_with_the_uses
#   test_values_that_move_ops_in_time_always_run_in_the_arms
#   test_each_kind_is_lowered_as_the_target_takes_it

import math
import os
import sys
from pathlib import Path

import cudaq_pulse as pulse
import cudaq_pulse.compiler
import cudaq_pulse.ops
from cudaq_pulse.kernel.bytecode_bridge import compile_kernel_bytecode
from cudaq_pulse.quantum_systems import MicrowaveDrive, PhysicalQudit
from cudaq_pulse.quantum_systems._registry import ENV_VAR, register_quantum_system

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tests._handles import Q, ladder_target  # noqa: E402
from tests.runtime._lowering import EVOLVE_PASSES, _handles  # noqa: E402

register_quantum_system("ladder", lambda arg: ladder_target(int(arg) if arg else 64))
os.environ[ENV_VAR] = "ladder:8192"
os.environ.setdefault("CUDAQ_PULSE_VERIFY", "1")

_PI = math.pi / 20.0
_HALF_PI = math.pi / 40.0
_KINDS = ("amplitude", "phase", "frequency")
_UNFUSED = tuple(p for p in EVOLVE_PASSES if p != "fuse_pulses")


def _target(n=1, t1_us=0.0):
    return pulse.quantum_system(
        name="simulate-test",
        qudits={
            q: PhysicalQudit(
                index=q,
                frequency_hz=5.0e9 + 0.1e9 * q,
                anharmonicity_hz=-200.0e6,
                t1_us=t1_us,
                t2_star_us=0.0,
                drive=MicrowaveDrive(amplitude_scale_rad_per_ns=1.0),
            )
            for q in range(n)
        },
    )


def python_ir(kernel, *args):
    return compile_kernel_bytecode(kernel.__wrapped__, unroll_threshold=kernel.unroll_threshold)(
        *args
    )


def _lower(kernel, n=1, **kwargs):
    return pulse.compile(kernel, **kwargs).lower(*[Q[i] for i in range(n)])


_CAN_SELECT = pulse.compiler._can_select_at_runtime


def at_runtime(*kinds):
    """Lower with a target that takes *kinds* at run time (none: as built)."""
    if kinds:
        pulse.compiler._can_select_at_runtime = lambda target, kind: kind in kinds
    else:
        pulse.compiler._can_select_at_runtime = _CAN_SELECT


def _fresh(kernel, n=1, **options):
    kernel.cache_clear()
    dev = _target(n)
    lowered = pulse.compile(kernel, **options).lower(*_handles(dev, [Q[i] for i in range(n)]))
    kernel.cache_clear()
    return lowered


def _both(kernel, n=1, **kwargs):
    """``kernel`` lowered with each op in the arms, then with run-time values."""
    arms = _fresh(kernel, n, **kwargs)
    at_runtime(*_KINDS)
    kept = _fresh(kernel, n, **kwargs)
    at_runtime()
    return arms, kept


def case(name, text):
    print(f"// CASE: {name}")
    print(text)
    print(f"// END: {name}")


def kinds_case(name, kinds):
    case(name, "\n".join(kinds))


def _kinds(kernel, *args):
    return [op.kind for op in python_ir(kernel, *args).ops]


# ── The op given a choice runs in each arm ──


@pulse.kernel
def chosen(q):
    d = get_drive_line(q)
    r = get_readout_line(q)
    m = readout(r, square(100, 0.05))
    if m:
        amp = 0.3
    else:
        amp = 0.1
    drive(d, square(40, amp))
    wait(d, 10)


kinds_case("chosen", _kinds(chosen, Q[0]))

# From the first if to the end, exactly these kinds.
# CHECK-LABEL: // CASE: chosen{{$}}
# CHECK:       {{^}}scf.if{{$}}
# CHECK-NEXT:  {{^}}scf.yield{{$}}
# CHECK-NEXT:  {{^}}scf.else{{$}}
# CHECK-NEXT:  {{^}}scf.yield{{$}}
# CHECK-NEXT:  {{^}}scf.if_end{{$}}
# CHECK-NEXT:  {{^}}pulse.square{{$}}
# CHECK-NEXT:  {{^}}pulse.square{{$}}
# CHECK-NEXT:  {{^}}scf.if{{$}}
# CHECK-NEXT:  {{^}}pulse.drive{{$}}
# CHECK-NEXT:  {{^}}scf.yield{{$}}
# CHECK-NEXT:  {{^}}scf.else{{$}}
# CHECK-NEXT:  {{^}}pulse.drive{{$}}
# CHECK-NEXT:  {{^}}scf.yield{{$}}
# CHECK-NEXT:  {{^}}scf.if_end{{$}}
# CHECK-NEXT:  {{^}}pulse.wait{{$}}
# CHECK-NEXT:  // END: chosen{{$}}


# ── elif chains and nested ifs: two ifs choose, two hold the drive ──


@pulse.kernel
def elif_chain(q0, q1):
    d = get_drive_line(q0)
    r0 = get_readout_line(q0)
    r1 = get_readout_line(q1)
    a = readout(r0, square(100, 0.05))
    b = readout(r1, square(60, 0.05))
    if a:
        amp = 0.3
    elif b:
        amp = 0.2
    else:
        amp = 0.1
    drive(d, square(40, amp))


@pulse.kernel
def nested(q0, q1):
    d = get_drive_line(q0)
    r0 = get_readout_line(q0)
    r1 = get_readout_line(q1)
    a = readout(r0, square(100, 0.05))
    b = readout(r1, square(60, 0.05))
    if a:
        if b:
            amp = 0.4
        else:
            amp = 0.3
    else:
        amp = 0.1
    drive(d, square(40, amp))


for kernel in (elif_chain, nested):
    kinds = _kinds(kernel, Q[0], Q[1])
    kinds_case(f"{kernel.__name__} ifs", kinds)
    kinds_case(f"{kernel.__name__} drives", kinds)

# CHECK-LABEL: // CASE: elif_chain ifs{{$}}
# CHECK-COUNT-4: {{^}}scf.if{{$}}
# CHECK-NOT:   {{^}}scf.if{{$}}
# CHECK-LABEL: // CASE: elif_chain drives{{$}}
# CHECK-COUNT-3: {{^}}pulse.drive{{$}}
# CHECK-NOT:   {{^}}pulse.drive{{$}}
# CHECK-LABEL: // CASE: nested ifs{{$}}
# CHECK-COUNT-4: {{^}}scf.if{{$}}
# CHECK-NOT:   {{^}}scf.if{{$}}
# CHECK-LABEL: // CASE: nested drives{{$}}
# CHECK-COUNT-3: {{^}}pulse.drive{{$}}
# CHECK-NOT:   {{^}}pulse.drive{{$}}


# ── Choices on two measurements combine ──


@pulse.kernel
def two_choices(q0, q1):
    d = get_drive_line(q0)
    r0 = get_readout_line(q0)
    r1 = get_readout_line(q1)
    a = readout(r0, square(100, 0.05))
    b = readout(r1, square(60, 0.05))
    scale = 1.0
    if a:
        scale = 2.0
    amp = 0.1
    if b:
        amp = 0.2
    drive(d, square(40, amp * scale))


kinds_case("two choices", _kinds(two_choices, Q[0], Q[1]))

# CHECK-LABEL: // CASE: two choices{{$}}
# CHECK-COUNT-5: {{^}}scf.if{{$}}
# CHECK-NOT:   {{^}}scf.if{{$}}


# ── Arithmetic, casts and pure calls: the waits' durations, in order ──


def halve(x):
    return x / 2


@pulse.kernel
def arithmetic(q):
    d = get_drive_line(q)
    r = get_readout_line(q)
    m = readout(r, square(100, 0.05))
    if m:
        x = 0.6
    else:
        x = 0.2
    drive(d, square(40, -halve(x)))
    drive(d, square(40, min(x, 0.5)))
    drive(d, square(40, math.sin(x)))
    wait(d, int(x * 100))


case(
    "arithmetic waits",
    "\n".join(
        f"{op.kind} duration={op.attrs['duration']!r}"
        for op in python_ir(arithmetic, Q[0]).ops
        if op.kind == "pulse.wait"
    ),
)

# Equal as Python numbers: 60 or 60.0.
# CHECK-LABEL: // CASE: arithmetic waits{{$}}
# CHECK-NEXT:  {{^}}pulse.wait duration=60{{(\.0)?$}}
# CHECK-NEXT:  {{^}}pulse.wait duration=20{{(\.0)?$}}
# CHECK-NEXT:  // END: arithmetic waits{{$}}


# ── A choice as a condition branches on its measurement ──


@pulse.kernel
def as_condition(q):
    d = get_drive_line(q)
    r = get_readout_line(q)
    m = readout(r, square(100, 0.05))
    if m:
        amp = 0.3
    else:
        amp = 0.0
    if amp > 0.2:
        drive(d, square(40, 0.1))
    if not amp:
        wait(d, 30)
    if amp < 1.0:  # true in both arms: an if known while tracing
        wait(d, 5)


kinds = _kinds(as_condition, Q[0])
lines = []
# Each if's arms: the kinds after the if up to the one before its else, and
# after the else up to the one before its end.
for start in [i for i, kind in enumerate(kinds) if kind == "scf.if"]:
    middle = kinds.index("scf.else", start)
    end = kinds.index("scf.if_end", middle)
    lines.append(f"then: {' '.join(kinds[start + 1 : middle - 1])}")
    lines.append(f"else: {' '.join(kinds[middle + 1 : end - 1])}")
lines.append(f"last: {kinds[-1]}")
case("condition arms", "\n".join(lines))

# amp > 0.2 holds where m does, and `not amp` where m does not.
# CHECK-LABEL: // CASE: condition arms{{$}}
# CHECK-NEXT:  {{^}}then: {{$}}
# CHECK-NEXT:  {{^}}else: {{$}}
# CHECK-NEXT:  {{^}}then: pulse.square pulse.drive{{$}}
# CHECK-NEXT:  {{^}}else: {{$}}
# CHECK-NEXT:  {{^}}then: {{$}}
# CHECK-NEXT:  {{^}}else: pulse.wait{{$}}
# CHECK-NEXT:  {{^}}last: pulse.wait{{$}}
# CHECK-NEXT:  // END: condition arms{{$}}


# ── A kept number in a rolled loop ──

_KEPT_HEAD = (
    "def k(q, p, t):\n"
    "    f, rf = get_drive_line(t), get_readout_line(t)\n"
    "    s0 = readout(get_readout_line(q), square(100, 0.05))\n"
    "    s1 = readout(get_readout_line(p), square(100, 0.05))\n"
)
_KEPT_TAIL = "    sync(f, rf)\n    readout(rf, square(100, 0.05))\n"
_KEPT_BODY = (
    "    for _ in range(3):\n"
    "        m = readout(get_readout_line(q), square(100, 0.05))\n"
    "        a = 0.5 if m else 0\n"
    "        drive(f, square(40, a or 0.25))\n"
)


def _kept_kernel(body, **options):
    scope = {}
    exec(compile(_KEPT_HEAD + body + _KEPT_TAIL, "<kept>", "exec"), scope)  # noqa: S102
    return pulse.compile(pulse.kernel(scope["k"]), **options).lower(Q[0], Q[1], Q[2])


case("kept number rolled", _kept_kernel(_KEPT_BODY, unroll_threshold=0).mlir())
case("kept number written out", _kept_kernel(_KEPT_BODY, unroll_threshold=100).mlir())

# CHECK-LABEL: // CASE: kept number rolled{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: kept number written out{{$}}
# CHECK-NOT:   scf.for


# ── Rolled loops ──


@pulse.kernel
def chosen_in_loop(q):
    d = get_drive_line(q)
    r = get_readout_line(q)
    for _ in range(4):
        m = readout(r, square(100, 0.05))
        if m:
            amp = 0.3
        else:
            amp = 0.1
        drive(d, square(40, amp))


@pulse.kernel
def carried(q):
    d = get_drive_line(q)
    r = get_readout_line(q)
    amp = 0.0
    for _ in range(3):
        m = readout(r, square(100, 0.05))
        if m:
            amp = 0.3
        drive(d, square(40, amp))


case("chosen in a rolled body", _lower(chosen_in_loop, unroll_threshold=0).mlir())
case("carried by a loop", _lower(carried, unroll_threshold=0).mlir())

# CHECK-LABEL: // CASE: chosen in a rolled body{{$}}
# CHECK:       scf.for
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: carried by a loop{{$}}
# CHECK-NOT:   scf.for


# ── Values taken at run time ──


@pulse.kernel
def chosen_amplitudes(q0):
    d0 = get_drive_line(q0)
    r0 = get_readout_line(q0)
    drive(d0, square(40, _HALF_PI))
    sync(d0, r0)
    bit = readout(r0, square(200, 0.05))
    if bit:
        amp = _HALF_PI
    else:
        amp = 0.5 * _HALF_PI
    drive(d0, square(40, amp))
    wait(d0, 8)
    drive(d0, square(24, amp))
    drive(d0, square(16, amp))


# Without a target that takes values at run time, each op runs in the arms.
text = _fresh(chosen_amplitudes).mlir()
case("amplitudes in the arms select", text)
case("amplitudes in the arms ifs", text)

# CHECK-LABEL: // CASE: amplitudes in the arms select{{$}}
# CHECK-NOT:   arith.select
# CHECK-LABEL: // CASE: amplitudes in the arms ifs{{$}}
# CHECK-COUNT-3: scf.if
# CHECK-NOT:   scf.if

# With one: selected once and read by every use.
_, kept = _both(chosen_amplitudes, passes=_UNFUSED)
text = kept.mlir()
case("amplitudes at run time select", text)
case("amplitudes at run time ifs", text)

# CHECK-LABEL: // CASE: amplitudes at run time select{{$}}
# CHECK:       arith.select
# CHECK-NOT:   arith.select
# CHECK-LABEL: // CASE: amplitudes at run time ifs{{$}}
# CHECK-NOT:   scf.if

# Run-time values do not grow with the uses.
for uses in (1, 5, 20):
    namespace = {}
    body = "\n".join(f"    drive(d, square({40 + 8 * i}, amp))" for i in range(uses))
    exec(  # noqa: S102
        "def k(q):\n"
        "    d = get_drive_line(q)\n"
        "    r = get_readout_line(q)\n"
        "    if readout(r, square(100, 0.05)):\n"
        "        amp = 0.3\n"
        "    else:\n"
        "        amp = 0.1\n" + body + "\n",
        vars(pulse.ops),
        namespace,
    )
    arms, kept = _both(pulse.kernel(namespace["k"]), passes=_UNFUSED)
    case(f"uses={uses} arms", arms.mlir())
    case(f"uses={uses} kept", kept.mlir())

# CHECK-LABEL: // CASE: uses=1 arms{{$}}
# CHECK:       scf.if
# CHECK-NOT:   scf.if
# CHECK-LABEL: // CASE: uses=1 kept{{$}}
# CHECK-NOT:   scf.if
# CHECK-LABEL: // CASE: uses=5 arms{{$}}
# CHECK-COUNT-5: scf.if
# CHECK-NOT:   scf.if
# CHECK-LABEL: // CASE: uses=5 kept{{$}}
# CHECK-NOT:   scf.if
# CHECK-LABEL: // CASE: uses=20 arms{{$}}
# CHECK-COUNT-20: scf.if
# CHECK-NOT:   scf.if
# CHECK-LABEL: // CASE: uses=20 kept{{$}}
# CHECK-NOT:   scf.if


# Values that move ops in time always run in the arms.
@pulse.kernel
def chosen_duration(q):
    d = get_drive_line(q)
    r = get_readout_line(q)
    n = 40
    if readout(r, square(100, 0.05)):
        n = 80
    drive(d, square(n, 0.1))
    wait(d, n)


_, kept = _both(chosen_duration)
case("chosen duration kept", kept.mlir())

# CHECK-LABEL: // CASE: chosen duration kept{{$}}
# CHECK-NOT:   arith.select


# Each kind is lowered as the target takes it: the amplitude is selected
# once; the phase shift runs in the arms.
@pulse.kernel
def both_kinds(q0):
    d0 = get_drive_line(q0)
    r0 = get_readout_line(q0)
    if readout(r0, square(200, 0.05)):
        amp, ph = _PI, math.pi
    else:
        amp, ph = 0.0, 0.0
    shift_phase(d0.tone, ph)
    drive(d0, square(40, amp))


at_runtime("amplitude")
text = _fresh(both_kinds).mlir()
at_runtime()
case("both kinds select", text)
case("both kinds ifs", text)
case("both kinds shift", text)

# CHECK-LABEL: // CASE: both kinds select{{$}}
# CHECK:       arith.select
# CHECK-NOT:   arith.select
# CHECK-LABEL: // CASE: both kinds ifs{{$}}
# CHECK:       scf.if
# CHECK-NOT:   scf.if
# CHECK-LABEL: // CASE: both kinds shift{{$}}
# CHECK:       scf.if
# CHECK-NOT:   scf.if
# CHECK:       pulse.shift_phase
