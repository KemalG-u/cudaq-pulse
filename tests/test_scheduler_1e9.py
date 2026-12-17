# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Loops of 10**9 rounds schedule in bounded time and memory under every
policy, to a program whose size does not depend on the rounds.

Each shape below was walked round by round under some policy:

- `around_stated`: a loop that states no period around one that does, on
  two controllers whose grids differ. Under rcp and alap_rcp its lines move
  by periods of their own, and one of them, on a grid of 3 cycles, by 519,
  519 and 522 cycles a round: it repeats every three rounds. Loops whose
  lines move by periods of their own were not grouped under resources on
  several controllers, and the regroup that looks for such a repeat
  compared the rounds that did not repeat the one before only, so two of
  them stood for a run of three rounds. The loop was walked and written
  out, a quarter of a second per thousand rounds.
- `measured_if_in_stated`: a measured if in a loop that states its period,
  in a loop that states none. Under alap the drive line of the if falls
  behind the readout line every round; the branch joined the two lines in
  one group, which then moved by no one period.
- `held_drive`: a loop that states its period while a drive held before it
  takes a lane for its first 17 rounds. Under rcp its lanes were compared
  over 10 rounds only; past them, a loop of calls was walked to its end.

Scheduled skipping rounds, each gives the schedule walking every round
gives (CUDAQ_PULSE_TEST_WALK_LOOPS). The nests of tests/test_skip_walk_agree
that a loop around a loop that states its period makes are held to the
same bound under every policy.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from tests import _child

POLICIES = ("asap", "alap", "rcp", "alap_rcp")
_RCP = {"max_drives": 2, "max_readouts": 1, "switch_penalty": 2}
ROOT = Path(__file__).parent.parent

_HEADER = """!d = !pulse.drive_line
!r = !pulse.readout_line
!t = !pulse.tone
!w = !pulse.waveform
module attributes {{pulse.control_system = #pulse.control_system<clock_period_fs = 1000000,
    lines = [{lines}]{controllers}>}} {{
{definitions}  func.func @kernel() {{
    %q0 = pulse.qudit_alloc {{qudit = 0 : i64}} : !pulse.qudit
    %q1 = pulse.qudit_alloc {{qudit = 1 : i64}} : !pulse.qudit
    %q2 = pulse.qudit_alloc {{qudit = 2 : i64}} : !pulse.qudit
    %d0, %t0 = pulse.get_drive_line %q0 : (!pulse.qudit) -> (!d, !t)
    %d1, %t1 = pulse.get_drive_line %q1 : (!pulse.qudit) -> (!d, !t)
    %d2, %t2 = pulse.get_drive_line %q2 : (!pulse.qudit) -> (!d, !t)
    %r1, %s1 = pulse.get_readout_line %q1 : (!pulse.qudit) -> (!r, !t)
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c3 = arith.constant 3 : index
    %cn = arith.constant {rounds} : index
    %zero = arith.constant 0.0 : f64
    %amp = arith.constant 0.125 : f64
    %n12 = arith.constant 12 : i64
    %n16 = arith.constant 16 : i64
    %n24 = arith.constant 24 : i64
    %n40 = arith.constant 40 : i64
    %n100 = arith.constant 100 : i64
    %w12 = pulse.square %n12, %amp, %zero : i64, f64, f64 -> !w
    %w16 = pulse.square %n16, %amp, %zero : i64, f64, f64 -> !w
    %w24 = pulse.square %n24, %amp, %zero : i64, f64, f64 -> !w
    %w40 = pulse.square %n40, %amp, %zero : i64, f64, f64 -> !w
    %w100 = pulse.square %n100, %amp, %zero : i64, f64, f64 -> !w
{body}
    return
  }}
}}
"""


# A call target: a drive of 40 cycles between two phase shifts.
_DEFINITIONS = """  func.func private @h(%amplitude: f64, %l0: !d, %t0: !t) -> (!d, !t)
      attributes {pulse.length_cycles = 40 : i64,
                  pulse.schedule_state = #pulse.schedule_state<timed>} {
    %c = arith.constant 1.5707963267948966 : f64
    %t1 = pulse.shift_phase %t0, %c <{duration_cycles = 0 : i64, start_cycles = 0 : i64}>
        : !t, f64 -> !t
    %n = arith.constant 40 : i64
    %z = arith.constant 0.0 : f64
    %w = pulse.square %n, %amplitude, %z : i64, f64, f64 -> !w
    %l1, %t2 = pulse.drive %l0, %w, %t1 <{duration_cycles = 40 : i64, start_cycles = 0 : i64}>
        : !d, !w, !t -> !d, !t
    %t3 = pulse.shift_phase %t2, %c <{duration_cycles = 0 : i64, start_cycles = 40 : i64}>
        : !t, f64 -> !t
    return %l1, %t3 : !d, !t
  }
"""


def _lines(controllers: tuple[int, int, int]) -> str:
    drives = [
        f"#pulse.line<drive, qudits = [{q}], controller = {c}>" for q, c in enumerate(controllers)
    ]
    readout = f"#pulse.line<readout, qudits = [1], controller = {controllers[1]}>"
    return ", ".join([*drives, readout])


# A round of three rounds of a call on d1 and a drive on d2, a period of 240
# cycles apart, then a readout on r1; d1 and r1 on a controller of its own.
_AROUND_STATED = """\
    %o:6 = scf.for %i = %c0 to %cn step %c1 iter_args(%a = %d1, %ta = %t1,
        %b = %d2, %tb = %t2, %r = %r1, %s = %s1) -> (!d, !t, !d, !t, !r, !t) {
      %p:4 = scf.for %j = %c0 to %c3 step %c1
          iter_args(%a1 = %a, %ta1 = %ta, %b1 = %b, %tb1 = %tb) -> (!d, !t, !d, !t) {
        %x:2 = pulse.call @h(%amp, %a1, %ta1) : (f64, !d, !t) -> (!d, !t)
        %b2, %tb2 = pulse.drive %b1, %w16, %tb1 : !d, !w, !t -> !d, !t
        scf.yield %x#0, %x#1, %b2, %tb2 : !d, !t, !d, !t
      } {pulse.period_cycles = 240 : i64}
      %r2, %s2, %m = pulse.readout %r, %w100, %s, iq : !r, !w, !t -> !r, !t, !pulse.measurement
      scf.yield %p#0, %p#1, %p#2, %p#3, %r2, %s2 : !d, !t, !d, !t, !r, !t
    }"""

# Three rounds, 120 cycles apart, of a drive on d0, a drive on d1, a readout
# on r1 and, if it reads 1, a drive on d1.
_MEASURED_IF_IN_STATED = """\
    %o:6 = scf.for %i = %c0 to %cn step %c1 iter_args(%a = %d0, %ta = %t0,
        %b = %d1, %tb = %t1, %r = %r1, %s = %s1) -> (!d, !t, !d, !t, !r, !t) {
      %p:6 = scf.for %j = %c0 to %c3 step %c1 iter_args(%a1 = %a, %ta1 = %ta,
          %b1 = %b, %tb1 = %tb, %r2 = %r, %s2 = %s) -> (!d, !t, !d, !t, !r, !t) {
        %a2, %ta2 = pulse.drive %a1, %w40, %ta1 : !d, !w, !t -> !d, !t
        %b2, %tb2 = pulse.drive %b1, %w24, %tb1 : !d, !w, !t -> !d, !t
        %r3, %s3, %m = pulse.readout %r2, %w40, %s2, iq : !r, !w, !t -> !r, !t, !pulse.measurement
        %one = pulse.is_set %m : !pulse.measurement -> i1
        %e:2 = scf.if %one -> (!d, !t) {
          %b3, %tb3 = pulse.drive %b2, %w12, %tb2 : !d, !w, !t -> !d, !t
          scf.yield %b3, %tb3 : !d, !t
        } else {
          scf.yield %b2, %tb2 : !d, !t
        }
        scf.yield %a2, %ta2, %e#0, %e#1, %r3, %s3 : !d, !t, !d, !t, !r, !t
      } {pulse.period_cycles = 120 : i64}
      scf.yield %p#0, %p#1, %p#2, %p#3, %p#4, %p#5 : !d, !t, !d, !t, !r, !t
    }"""

# A drive on d0 held 2001 cycles, and a loop of a call on d2 and a drive on
# d1 every 120 cycles while it is held.
_HELD_DRIVE = """\
    %late = arith.constant 2001 : i64
    %length = pulse.duration_from_int %late : (i64) -> !pulse.duration
    %held = pulse.wait %d0, %length : (!d, !pulse.duration) -> !d
    %d0b, %t0b = pulse.drive %held, %w24, %t0 : !d, !w, !t -> !d, !t
    %o:4 = scf.for %i = %c0 to %cn step %c1
        iter_args(%a = %d2, %ta = %t2, %b = %d1, %tb = %t1) -> (!d, !t, !d, !t) {
      %x:2 = pulse.call @h(%amp, %a, %ta) : (f64, !d, !t) -> (!d, !t)
      %b2, %tb2 = pulse.drive %b, %w16, %tb : !d, !w, !t -> !d, !t
      scf.yield %x#0, %x#1, %b2, %tb2 : !d, !t, !d, !t
    } {pulse.period_cycles = 120 : i64}"""

_SHAPES = {
    "around_stated": (
        _AROUND_STATED,
        (0, 1, 0),
        ", controllers = [#pulse.controller<grid_cycles = 3, start_uncertainty_cycles = 3>, "
        "#pulse.controller<grid_cycles = 4, start_uncertainty_cycles = 2>]",
    ),
    "measured_if_in_stated": (_MEASURED_IF_IN_STATED, (0, 0, 0), ""),
    "held_drive": (
        _HELD_DRIVE,
        (0, 0, 0),
        ", controllers = [#pulse.controller<grid_cycles = 4, start_uncertainty_cycles = 2>]",
    ),
}


def shape(name: str, rounds: int) -> str:
    body, controllers, facts = _SHAPES[name]
    definitions = _DEFINITIONS if "pulse.call @h" in body else ""
    return _HEADER.format(
        lines=_lines(controllers),
        controllers=facts,
        definitions=definitions,
        rounds=rounds,
        body=body,
    )


def _limits(policy: str) -> dict:
    return _RCP if "rcp" in policy else {}


def schedule(text: str, policy: str) -> str:
    """`text` scheduled under `policy` and checked by pulse-verify, printed."""
    from cudaq_pulse._native import _cudaq_pulse_native as native

    module = native.MLIRPipeline().parse_to_module(text)
    module.schedule(policy, **_limits(policy))
    module.run_passes(["pulse-verify"])
    return module.print()


def events(text: str, policy: str) -> list:
    """The sorted events of `text` scheduled under `policy`."""
    from cudaq_pulse._native import _cudaq_pulse_native as native

    written = native.MLIRPipeline().parse_to_module(schedule(text, policy))
    written.run_passes(["pulse-expand-calls"])
    return sorted(list(event) for event in written.events())


def _run(code: str, env: dict | None = None, timeout: int = 600) -> str:
    path = os.pathsep.join(p for p in sys.path if p)
    run = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        cwd=ROOT,
        env=dict(os.environ, PYTHONPATH=path, **(env or {})),
        timeout=timeout,
    )
    assert run.returncode == 0, f"the child exited {run.returncode}: {run.stderr[-2000:]}"
    return run.stdout.splitlines()[-1]


def _walked(cases: list[tuple[str, int, str]]) -> list:
    """events() of each (shape, rounds, policy), in a process whose passes walk
    every round."""
    code = "import json\nfrom tests.test_scheduler_1e9 import events, shape\n"
    code += f"print(json.dumps([events(shape(n, k), p) for n, k, p in {cases!r}]))\n"
    return json.loads(_run(code, {"CUDAQ_PULSE_TEST_WALK_LOOPS": "1"}))


@pytest.mark.parametrize("name", sorted(_SHAPES))
def test_each_shape_schedules_alike_skipped_and_walked(name):
    cases = [(name, rounds, policy) for rounds in (4, 40) for policy in POLICIES]
    skipped = [events(shape(*case[:2]), case[2]) for case in cases]
    differ = [case for case, a, b in zip(cases, skipped, _walked(cases), strict=True) if a != b]
    assert not differ


@pytest.mark.parametrize("name", sorted(_SHAPES))
def test_each_shape_lowers_to_the_same_program_at_more_rounds(name):
    sizes = {
        policy: [
            schedule(shape(name, rounds), policy).count("start_cycles") for rounds in (97, 250)
        ]
        for policy in POLICIES
    }
    assert all(a == b for a, b in sizes.values()), sizes


def _bounded(spec: list, cpu_s: int = 60, rss_mb: int = 600) -> list[str]:
    """For each case of `spec` ("shape", name) or ("seed", n), under each policy:
    pulse-verify's verdict at 10**9 rounds, in a child stopped past `cpu_s`
    seconds of CPU or `rss_mb` MB."""
    code = _child.limits(cpu_s, rss_mb)
    code += "import json\nfrom tests.test_scheduler_1e9 import verdicts\n"
    code += f"print(json.dumps(verdicts({spec!r})))\n"
    return json.loads(_run(code, timeout=4 * cpu_s))


def verdicts(spec: list) -> list[str]:
    from tests.test_skip_walk_agree import program, verdict

    found = []
    for kind, arg, *only in spec:
        if kind == "shape":
            cases = [(shape(arg, 10**9), policy, _limits(policy)) for policy in POLICIES]
        else:
            # At scale, as tests/test_skip_walk_agree writes them: a measured
            # branch only in a loop not in a loop.
            text, limits = program(arg, 10**9, at_scale=True)
            cases = [(text, policy, lim) for policy, lim in limits]
        found += [
            f"{kind} {arg} {policy}: {verdict(text, policy, lim)}"
            for text, policy, lim in cases
            if not only or policy in only
        ]
    return found


def test_each_shape_schedules_10_9_rounds_in_bounded_time_and_memory():
    found = _bounded([["shape", name] for name in sorted(_SHAPES)])
    assert all(line.endswith(": accepted") for line in found), found


# Nests of tests/test_skip_walk_agree still walked at 10**9 rounds under
# the rcp policies: lanes on two controllers that repeat every two rounds
# backward (330), loops whose lines move by periods of their own while their
# lanes do not (347, 349), and 357.
_STILL_WALKED = {
    (330, "alap_rcp"),
    (347, "alap_rcp"),
    (349, "alap_rcp"),
    (357, "rcp"),
    (357, "alap_rcp"),
}


def test_nests_of_10_9_rounds_schedule_in_bounded_time_and_memory_under_every_policy():
    spec = [
        ["seed", seed, *[p for p in POLICIES if (seed, p) not in _STILL_WALKED]]
        for seed in range(320, 360)
    ]
    # A loop around one that states its period, its lanes held by a drive
    # before it: walked under rcp once its lines were grouped.
    spec.append(["seed", 84, "rcp"])
    found = _bounded(spec)
    refused = [line for line in found if not line.endswith(": accepted") and "loc(" not in line]
    assert not refused, refused


# Under rcp and alap_rcp a loop whose lines drift apart and then lock is
# written with its drifting rounds peeled off, as many as the drift takes,
# so its program depends on its trips (seed 27: 14 ops at 97 trips, 402 at
# 250 under alap_rcp). Without lanes the pass splits such a loop where the
# drift ends; under rcp it does not yet.
@pytest.mark.xfail(reason="a loop that drifts, then locks is peeled under rcp", strict=True)
@pytest.mark.parametrize(
    ("seed", "branched", "tested", "policy"),
    [
        (27, False, False, "alap_rcp"),
        (4627, True, False, "rcp"),
        (4627, True, False, "alap_rcp"),
        (949, False, True, "rcp"),
    ],
)
def test_a_random_loop_lowers_to_the_same_program_at_more_trips_under_rcp(
    seed, branched, tested, policy
):
    from tests.test_unsynced_lowering import _random_kernel, _size

    assert _size(_random_kernel(seed, 97, branched, tested), policy) == _size(
        _random_kernel(seed, 250, branched, tested), policy
    )
