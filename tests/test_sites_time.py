# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Sites over time (cudaq_pulse._sites_time): a scheduled program that
moves qudits runs its moves as written.

Two kinds of tests. The first give the scheduled program as
``PulseModule.site_tree`` gives it, with move nodes in it, and check each
rule on the times given. The second compile kernels: no move statement
exists yet, so a test statement stands in for it (as in test_sites.py),
calling ``_sites.moved`` and taking the move's time as a wait on a stand-in
line, which the schedule places as it will place a move; the wait is
numbered, and its node read back as the move node the move op will give.
"""

from __future__ import annotations

import math

import cudaq_pulse as pulse
import pytest
from cudaq_pulse import _idle_windows, _sites, _sites_time
from cudaq_pulse._errors import UnsupportedError
from cudaq_pulse._sites_time import ZoneLine, confirm
from cudaq_pulse.controller import DriveLine
from cudaq_pulse.kernel import _emitter
from cudaq_pulse.kernel.packed_ir_builder import _SITE
from cudaq_pulse.quantum_systems import PhysicalQudit

from tests import _seeds

# ── Scheduled programs given as trees ──────────────────────────────────────
#
# Lines: 0, 1, 2 the drive lines of qudits 0, 1, 2; 3 a move line "aod";
# 4 a zone line "rydberg" (candidates 0, 1, 2; zone "entangling" = sites
# 16..18); 5 the readout line of qudit 0; 6 a second move line "slm".
LINES = [
    ("drive", 0),
    ("drive", 1),
    ("drive", 2),
    ("move", 0, "aod"),
    ("drive", (0, 1, 2), "rydberg"),
    ("readout", 0),
    ("move", 1, "slm"),
    ("readout", (0, 1, 2), "camera"),
]
AOD, RYDBERG, READOUT, SLM, CAMERA = 3, 4, 5, 6, 7
ZONES = {
    RYDBERG: ZoneLine("entangling", range(16, 19), (0, 1, 2)),
    CAMERA: ZoneLine("entangling", range(16, 19), (0, 1, 2)),
}


def mv(start, duration, qudits, frm, to, line=AOD, shifts=()):
    return ("move", None, line, -1, start, duration, list(shifts), False, qudits, frm, to)


def op(kind, line, start, duration, shifts=(), tone=None, reach=None):
    node = (kind, None, line, line if tone is None else tone, start, duration, list(shifts), False)
    return node if reach is None else (*node, reach)


def dr(line, start, duration, **kw):
    return op("drive", line, start, duration, **kw)


def loop(rounds, *body):
    return ("for", rounds, list(body))


def branch(then, other=()):
    return ("if", list(then), list(other))


def refused(tree, **kw):
    kw.setdefault("zones", ZONES)
    with pytest.raises(pulse.CompilationError) as caught:
        confirm(LINES, list(tree), **kw)
    return str(caught.value)


def runs(tree, **kw):
    kw.setdefault("zones", ZONES)
    confirm(LINES, list(tree), **kw)


# Rule 1: nothing reaches a qudit in transit.


@pytest.mark.level0
def test_a_drive_that_reaches_a_qudit_in_transit_is_refused_with_the_sync_that_fixes_it():
    message = refused([mv(0, 330_000, (0, 1), (0, 1), (16, 17)), dr(0, 329_500, 1000)])
    assert message == (
        "qudits 0, 1 are carried 0 ns..330 us by 'aod', and the drive on the drive line of "
        "qudit 0 at 329.5 us reaches qudit 0 meanwhile; a line reaches no qudit in transit; "
        "sync the drive line of qudit 0 after 'aod'"
    )
    # Written before the move, the drive names the other order.
    message = refused([dr(0, 100, 1000), mv(0, 330_000, (0,), (0,), (16,))])
    assert message.endswith("sync 'aod' after the drive line of qudit 0")
    # After the move ends, or on a qudit not carried: runs.
    runs([mv(0, 330_000, (0, 1), (0, 1), (16, 17)), dr(0, 330_000, 1000), dr(2, 0, 1000)])


def test_waits_and_tone_changes_may_overlap_a_transit_and_a_line_may_reach_moving_qudits():
    runs(
        [
            mv(0, 1000, (0,), (0,), (16,)),
            op("wait", 0, 0, 500),
            op("shift_phase", -1, 200, 0, tone=0),
        ]
    )
    tree = [mv(0, 1000, (0,), (0,), (16,)), dr(0, 500, 100)]
    refused(tree)
    runs(tree, reaches_moving={0})


def test_a_readout_or_a_tone_from_another_line_reaches_the_qudit():
    message = refused([mv(0, 1000, (0,), (0,), (16,)), op("readout", READOUT, 900, 400)])
    assert "the readout on the readout line of qudit 0 at 900 ns reaches qudit 0" in message
    # Line 1 plays qudit 0's tone.
    message = refused([mv(0, 1000, (0,), (0,), (16,)), dr(1, 10, 20, tone=0)])
    assert "the drive on the drive line of qudit 1 at 10 ns reaches qudit 0" in message


# Rule 3: one qudit's moves in the order written.


@pytest.mark.level0
def test_a_qudits_moves_on_two_lines_run_in_the_order_written():
    tree = [mv(0, 1000, (0,), (0,), (16,)), mv(500, 1000, (0,), (16,), (3,), line=SLM)]
    assert refused(tree) == (
        "qudit 0 is moved by 'slm' from 500 ns, before its move by 'aod', written before it, "
        "ends (1 us); a qudit's moves run in the order written; sync 'slm' after 'aod'"
    )
    # Run the other way round, without overlapping: still refused.
    tree = [mv(2000, 1000, (0,), (0,), (16,)), mv(0, 1000, (0,), (16,), (3,), line=SLM)]
    assert "qudit 0 is moved by 'slm' from 0 ns" in refused(tree)
    runs([mv(0, 1000, (0,), (0,), (16,)), mv(1000, 1000, (0,), (16,), (3,), line=SLM)])


# Rule 2: a site holds one qudit at a time.


@pytest.mark.level0
def test_an_arrival_ends_no_sooner_than_the_departure_of_the_qudit_there_before():
    # Qudit 0 leaves site 0 over 0..2 us on slm; qudit 1 arrives there on
    # aod over 0..1 us.
    tree = [mv(0, 2000, (0,), (0,), (16,), line=SLM), mv(0, 1000, (1,), (1,), (0,))]
    assert refused(tree) == (
        "qudit 1 arrives at site 0 at 1 us, before qudit 0 has left it (2 us); a site holds "
        "one qudit; sync 'aod' after 'slm'"
    )
    # Arriving as it is left (both end together) is fine.
    runs([mv(0, 2000, (0,), (0,), (16,), line=SLM), mv(500, 1500, (1,), (1,), (0,))])
    # One move that exchanges two qudits needs no order of its own.
    runs([mv(0, 2000, (0, 1), (0, 1), (1, 0))])


# Rule 4: a zone drive reaches what it reached as written.


@pytest.mark.level0
def test_a_zone_drive_runs_on_the_side_of_each_move_into_or_out_of_its_zone_it_is_written_on():
    into = mv(0, 1000, (0, 1), (0, 1), (16, 17))
    tree = [into, dr(RYDBERG, 900, 200, reach=((0, 1),))]
    assert refused(tree) == (
        "the drive on 'rydberg' at 900 ns..1.1 us reaches the qudits in zone 'entangling' as "
        "written, but the move of qudit 0 from site 0 to site 16 by 'aod', written before it, "
        "runs 0 ns..1 us; sync 'rydberg' after 'aod'"
    )
    runs([into, dr(RYDBERG, 1000, 200, reach=((0, 1),))])
    # A move out of the zone written after the drive but run before it,
    # without overlapping it: the drive would not reach qudit 0.
    tree = [
        into,
        dr(RYDBERG, 5000, 200, reach=((0, 1),)),
        mv(2000, 1000, (0,), (16,), (0,), line=SLM),
    ]
    message = refused(tree)
    assert "move of qudit 0 from site 16 to site 0 by 'slm', written after it, runs 2 us..3 us" in (
        message
    )
    assert message.endswith("sync 'slm' after 'rydberg'")
    # A move that neither enters nor leaves the zone needs no order.
    runs([into, dr(RYDBERG, 1000, 200, reach=((0, 1),)), mv(0, 3000, (2,), (2,), (5,), line=SLM)])
    # A zone drive is held to rule 4, not to rule 1: its reach is the one
    # recorded, per path.
    runs([into, dr(RYDBERG, 1000, 200, reach=((0, 1),))])


def test_a_zone_drive_does_not_overlap_a_move_from_a_zone_site_back_to_it():
    into = mv(0, 10, (0,), (0,), (16,))
    tree = [into, dr(RYDBERG, 20, 30, reach=((0,),)), mv(30, 10, (0,), (16,), (16,))]
    assert refused(tree) == (
        "qudit 0 is carried 30 ns..40 ns by 'aod', and the drive on 'rydberg' at 20 ns reaches "
        "qudit 0 meanwhile; a line reaches no qudit in transit; sync 'aod' after 'rydberg'"
    )
    runs([into, dr(RYDBERG, 20, 10, reach=((0,),)), mv(30, 10, (0,), (16,), (16,))])
    # Outside the drive's reach, such a move is no concern of it.
    runs([into, dr(RYDBERG, 20, 30, reach=((0,),)), mv(30, 10, (1,), (1,), (1,))])


def test_a_zone_readout_reaches_what_it_reached_as_written():
    # Written while the zone is empty, run after qudit 0 enters it.
    tree = [op("readout", CAMERA, 100, 10, reach=((),)), mv(0, 10, (0,), (0,), (16,))]
    assert refused(tree) == (
        "the readout on 'camera' at 100 ns..110 ns reaches the qudits in zone 'entangling' as "
        "written, but the move of qudit 0 from site 0 to site 16 by 'aod', written after it, "
        "runs 0 ns..10 ns; sync 'aod' after 'camera'"
    )
    runs([op("readout", CAMERA, 0, 10, reach=((),)), mv(10, 10, (0,), (0,), (16,))])


def test_a_move_whose_time_the_schedule_does_not_give_is_refused_by_name():
    unknown = ("move", None, AOD, -1, 0, 10, [None], False, (0,), (0,), (16,))
    with pytest.raises(UnsupportedError, match="a move whose time the schedule does not give"):
        confirm(LINES, [("for", 3, [unknown]), dr(0, 0, 10)])


def test_rule_1_on_a_program_written_out_compares_each_op_with_its_neighbours(monkeypatch):
    # 4000 rounds written out: move qudit 0 into the zone, drive it, move it
    # back; each drive may only meet the moves next to it in time.
    tree = []
    for j in range(4000):
        t = 100 * j
        tree += [
            mv(t, 30, (0,), (0,), (16,)),
            dr(0, t + 40, 10),
            mv(t + 60, 30, (0,), (16,), (0,), line=SLM),
        ]
    calls = []
    plain = _sites_time._clash
    monkeypatch.setattr(_sites_time, "_clash", lambda a, b: calls.append(1) or plain(a, b))
    runs(tree)
    assert len(calls) <= 4000
    tree[-2] = dr(0, 100 * 3999 + 70, 10)
    assert "carried 399.96 us..399.99 us by 'slm'" in refused(tree)


def test_rule_1_on_a_long_measured_if_compares_each_op_with_its_own_arms_moves(monkeypatch):
    # A long move of qudit 0 in the then arm; the else arm written out, 2000
    # rounds of move, drive, move.
    other = []
    for j in range(2000):
        t = 100 * j
        other += [
            mv(t, 30, (0,), (0,), (16,)),
            dr(0, t + 40, 10),
            mv(t + 60, 30, (0,), (16,), (0,), line=SLM),
        ]
    tree = [
        branch([mv(0, 10**9, (0,), (0,), (16,)), mv(10**9, 10, (0,), (16,), (0,), line=SLM)], other)
    ]
    calls = []
    plain = _sites_time._clash
    monkeypatch.setattr(_sites_time, "_clash", lambda a, b: calls.append(1) or plain(a, b))
    runs(tree)
    assert len(calls) <= 2000


def test_a_zone_line_reaches_the_qudit_whose_tone_it_sends():
    # A drive on 'rydberg' at qudit 1's tone while qudit 1 is carried.
    tree = [mv(0, 100, (1,), (1,), (3,)), op("drive", RYDBERG, 50, 10, tone=1, reach=((),))]
    assert refused(tree).startswith(
        "qudit 1 is carried 0 ns..100 ns by 'aod', and the drive on 'rydberg' at 50 ns "
        "reaches qudit 1 meanwhile"
    )
    runs([mv(0, 100, (1,), (1,), (3,)), op("drive", RYDBERG, 100, 10, tone=1, reach=((),))])


# Kept loops: the body is walked once; every round is compared.


@pytest.mark.level0
def test_a_kept_loop_is_checked_for_every_round_from_its_first():
    body = [
        mv(0, 100, (0,), (0,), (16,)),
        dr(RYDBERG, 100, 20, shifts=(240,), reach=((0,),)),
        mv(120, 100, (0,), (16,), (0,), line=SLM),
        dr(0, 220, 20, shifts=(240,)),
    ]
    body[0] = mv(0, 100, (0,), (0,), (16,), shifts=(240,))
    body[2] = mv(120, 100, (0,), (16,), (0,), line=SLM, shifts=(240,))
    runs([loop(10**8, *body)])
    # Rounds 200 cycles apart: round k + 1's first move starts before round
    # k's move back ends.
    short = [
        mv(0, 100, (0,), (0,), (16,), shifts=(200,)),
        dr(RYDBERG, 100, 20, shifts=(200,), reach=((0,),)),
        mv(120, 100, (0,), (16,), (0,), line=SLM, shifts=(200,)),
    ]
    assert (
        "qudit 0 is moved by 'aod' from 200 ns, before its move by 'slm', written before it, "
        "ends (220 ns)" in refused([loop(10**8, *short)])
    )
    # One round only: nothing follows it.
    runs([loop(1, *short)])
    # A drive of qudit 0 late in the round overlaps the next round's move.
    late = [
        mv(0, 100, (0,), (0,), (16,), shifts=(240,)),
        mv(120, 100, (0,), (16,), (0,), line=SLM, shifts=(240,)),
        dr(0, 230, 20, shifts=(240,)),
    ]
    assert (
        "carried 240 ns..340 ns by 'aod', and the drive on the drive line of qudit 0 at 230 ns"
        in (refused([loop(1000, *late)]))
    )
    runs([loop(1, *late)])


def test_a_loop_written_out_or_peeled_is_checked_as_written():
    # The tracer writes out the first round ahead of the kept rest: the
    # peeled round's moves are ops of their own before the loop.
    peeled = mv(0, 100, (0,), (0,), (16,))
    rest = [
        dr(RYDBERG, 100, 20, shifts=(220,), reach=((0,),)),
        mv(120, 100, (1,), (1,), (17,), shifts=(220,)),
        mv(220, 100, (1,), (17,), (1,), line=SLM, shifts=(220,)),
    ]
    # Round 1 of the rest moves qudit 1 into the zone at 120 ns: after the
    # drive of the same round, and the drive of the next round (340 ns)
    # comes after its move back (220..320 ns).
    runs([peeled, loop(5, *rest)])
    # The drive of round 2 now starts at 300 ns, before round 1's move
    # back out of the zone ends.
    rest[0] = dr(RYDBERG, 100, 20, shifts=(200,), reach=((0,),))
    rest[1] = mv(120, 100, (1,), (1,), (17,), shifts=(200,))
    rest[2] = mv(220, 100, (1,), (17,), (1,), line=SLM, shifts=(200,))
    message = refused([peeled, loop(5, *rest)])
    assert "the move of qudit 1 from site 17 to site 1 by 'slm', written before it" in message
    # Written out: the rounds are plain ops in order.
    runs([peeled, dr(RYDBERG, 100, 20, reach=((0,),)), mv(120, 100, (1,), (1,), (17,))])


def test_nested_loops_are_compared_round_by_round_at_each_depth():
    inner = loop(
        4,
        mv(0, 100, (0,), (0,), (16,), shifts=(1000, 200)),
        mv(100, 100, (0,), (16,), (0,), line=SLM, shifts=(1000, 200)),
    )
    runs([loop(3, inner)])
    # The outer rounds 700 cycles apart: the last inner round (600..800) of
    # outer round k overlaps outer round k + 1's first (700..800).
    inner = loop(
        4,
        mv(0, 100, (0,), (0,), (16,), shifts=(700, 200)),
        mv(100, 100, (0,), (16,), (0,), line=SLM, shifts=(700, 200)),
    )
    assert (
        "qudit 0 is moved by 'aod' from 700 ns, before its move by 'slm', written before it, "
        "ends (800 ns)" in refused([loop(3, inner)])
    )
    runs([loop(1, inner)])


def test_a_move_is_compared_with_itself_a_round_later():
    # Each round carries qudit 0 for 300 cycles; the rounds start 200 apart.
    tree = [loop(1000, mv(0, 300, (0,), (16,), (16,), shifts=(200,)))]
    assert refused(tree) == (
        "qudit 0 is moved by 'aod' from 200 ns, before its move by 'aod', written before it, "
        "ends (300 ns); a qudit's moves run in the order written; start the later move on "
        "'aod' after the earlier one ends"
    )
    runs([loop(1000, mv(0, 300, (0,), (16,), (16,), shifts=(300,)))])


def test_an_inner_loop_keeps_what_the_outer_rounds_carry_past_it():
    # Round k + 1 of the outer loop meets qudit 0's move m2 of round k past
    # an inner loop that moves qudit 1 only.
    inner = loop(
        2,
        mv(0, 50, (1,), (1,), (17,), shifts=(1000, 100)),
        mv(50, 50, (1,), (17,), (1,), line=SLM, shifts=(1000, 100)),
    )
    body = [
        inner,
        mv(200, 100, (0,), (0,), (16,), shifts=(1000,)),
        mv(400, 100, (0,), (16,), (0,), line=SLM, shifts=(1000,)),
    ]
    runs([loop(3, *body)])
    body[2] = mv(400, 900, (0,), (16,), (0,), line=SLM, shifts=(1000,))
    assert (
        "qudit 0 is moved by 'aod' from 1.2 us, before its move by 'slm', written before it, "
        "ends (1.3 us)" in refused([loop(3, *body)])
    )


# Measured ifs: ops in the two arms never run together.


@pytest.mark.level0
def test_ops_in_the_two_arms_of_an_if_are_not_compared_and_the_paths_after_it_are():
    moved = mv(0, 1000, (0,), (0,), (16,))
    runs([branch([moved], [dr(0, 0, 500)])])
    # After the if, the drive runs with the move on the path that moved.
    assert "qudit 0 is carried" in refused([branch([moved]), dr(0, 500, 100)])
    # Each arm's last move of qudit 0 comes before the move after the if.
    after = mv(500, 1000, (0,), (_sites.ANY_SITE,), (5,), line=SLM)
    assert "before its move by 'aod'" in refused(
        [branch([moved], [mv(0, 100, (0,), (0,), (3,), line=SLM)]), after]
    )
    runs(
        [
            branch([moved], [mv(0, 100, (0,), (0,), (3,), line=SLM)]),
            mv(1000, 1000, (0,), (_sites.ANY_SITE,), (5,), line=SLM),
        ]
    )


def test_arms_of_an_if_in_a_loop_run_together_in_different_rounds():
    # Round 1's move of qudit 0 (60..160) overlaps round 0's drive of it in
    # the other arm (60..70); in one round the two never run together.
    tree = [
        loop(
            2,
            branch([mv(10, 100, (0,), (0,), (16,), shifts=(50,))], [dr(0, 60, 10, shifts=(50,))]),
        )
    ]
    assert (
        "qudit 0 is carried 60 ns..160 ns by 'aod', and the drive on the drive line of qudit 0 "
        "at 60 ns" in refused(tree)
    )
    runs([loop(1, *tree[0][2])])


@pytest.mark.parametrize("drive_first", [True, False])
def test_zone_drives_after_an_if_whose_arms_end_on_different_kinds(drive_first):
    # The then path drives the zone three times in a row (0..10, 0..500,
    # 40..50): each of those runs before qudit 2 enters the zone at 100.
    long_drive = dr(RYDBERG, 0, 500, reach=((0,),))
    into = mv(20, 10, (1,), (1,), (17,), line=SLM)
    arms = [[long_drive], [into]] if drive_first else [[into], [long_drive]]
    tree = [
        dr(RYDBERG, 0, 10, reach=((),)),
        branch(*arms),
        dr(RYDBERG, 40, 10, reach=((0,), (0, 1))),
        mv(100, 10, (2,), (2,), (18,)),
    ]
    assert "move of qudit 2 from site 2 to site 18 by 'aod', written after it" in refused(tree)


def test_a_zone_drive_after_an_if_that_moves_into_the_zone_on_one_path():
    tree = [
        branch([mv(0, 1000, (0,), (0,), (16,))]),
        dr(RYDBERG, 400, 100, reach=((0,), ())),
    ]
    assert "move of qudit 0 from site 0 to site 16 by 'aod', written before it" in refused(tree)
    runs([tree[0], dr(RYDBERG, 1000, 100, reach=((0,), ()))])


def test_a_departure_from_a_site_that_depends_on_the_path():
    # After the if qudit 0 is at 16 or at 3; it leaves over 0..2 us, and
    # qudit 1 arrives at 3 at 1 us.
    tree = [
        branch([mv(0, 0, (0,), (0,), (16,))], [mv(0, 0, (0,), (0,), (3,), line=SLM)]),
        mv(0, 2000, (0,), (_sites.ANY_SITE,), (5,)),
        mv(0, 1000, (1,), (1,), (3,), line=SLM),
    ]
    assert "qudit 1 arrives at site 3 at 1 us, before qudit 0 has left it" in refused(tree)


# What the check reads.


def test_a_program_without_moves_is_not_read_further():
    # No move node: nothing is checked, even a run-time length.
    runs([("for", 3, [op("wait", 0, None, None)]), dr(0, 0, 10)])


def test_a_move_in_a_program_whose_times_are_known_only_when_it_runs_is_refused():
    tree = [mv(0, 1000, (0,), (0,), (16,)), ("wait", None, 0, -1, 0, 10, [], True)]
    with pytest.raises(UnsupportedError, match="known only when the program runs"):
        confirm(LINES, tree)


def test_a_loop_of_no_round_runs_nothing():
    runs([mv(0, 1000, (0,), (0,), (16,)), loop(0, dr(0, 0, 10, shifts=(10,)))])


# Generated programs, against every execution of every path.


def _program(rng, depth=0, budget=None):
    """A random tree: moves, drives, readouts, zone drives, loops, ifs."""
    budget = budget if budget is not None else [10]
    nodes = []
    for _ in range(rng.randint(1, 3)):
        if budget[0] <= 0:
            break
        budget[0] -= 1
        roll = rng.random()
        if roll < 0.15 and depth < 2:
            nodes.append(
                ("for", rng.randint(1, 3), _program(rng, depth + 1, budget), rng.randint(0, 60))
            )
        elif roll < 0.27:
            nodes.append(("if", _program(rng, depth, budget), _program(rng, depth, budget)))
        elif roll < 0.6:
            qudits = tuple(sorted(rng.sample(range(3), rng.randint(1, 2))))
            frm = tuple(rng.choice([0, 1, 2, 3, 16, 17, 18, _sites.ANY_SITE]) for _ in qudits)
            to = tuple(rng.choice([s for s in (0, 1, 2, 3, 16, 17, 18) if s != f]) for f in frm)
            nodes.append(("m", rng.choice([AOD, SLM]), qudits, frm, to))
        else:
            line = rng.choice([0, 1, 2, RYDBERG, READOUT])
            kind = "readout" if line == READOUT else "drive"
            reach = ((rng.choice([0, 1, 2]),),) if line == RYDBERG else None
            nodes.append(("p", kind, line, reach))
    return nodes


def _timed(rng, nodes, shifts=()):
    """The tree as confirm() reads it: times and shifts drawn (an op's
    shift per round is now and then not its loop's)."""
    out = []
    for node in nodes:
        if node[0] in ("m", "p") and shifts and rng.random() < 0.2:
            shifts = (*shifts[:-1], shifts[-1] + rng.randint(1, 8))
        if node[0] == "for":
            out.append(("for", node[1], _timed(rng, node[2], (*shifts, node[3]))))
        elif node[0] == "if":
            out.append(("if", _timed(rng, node[1], shifts), _timed(rng, node[2], shifts)))
        elif node[0] == "m":
            _, line, qudits, frm, to = node
            out.append(mv(rng.randint(0, 50), rng.randint(1, 20), qudits, frm, to, line, shifts))
        else:
            _, kind, line, reach = node
            out.append(op(kind, line, rng.randint(0, 50), rng.randint(1, 20), shifts, reach=reach))
    return out


def _paths(nodes, rounds=()):
    """Every path: a list of (node, start, end) in program order."""
    paths = [[]]
    for node in nodes:
        if node[0] == "for":
            for k in range(node[1]):
                paths = [p + q for p in paths for q in _paths(node[2], (*rounds, k))]
        elif node[0] == "if":
            paths = [
                p + q for p in paths for q in _paths(node[1], rounds) + _paths(node[2], rounds)
            ]
        else:
            start = node[4] + sum(k * s for k, s in zip(rounds, node[6], strict=False))
            paths = [p + [(node, start, start + node[5])] for p in paths]
    return paths


def _touches(m):
    """Whether *m* is a move of a candidate into or out of the zone."""
    zone = ZONES[RYDBERG]
    return m[0] == "move" and any(
        q in zone.candidates and (f == _sites.ANY_SITE or f in zone.sites or t in zone.sites)
        for q, f, t in zip(m[8], m[9], m[10], strict=True)
    )


def _zoned(d):
    return d[0] == "drive" and d[2] == RYDBERG


def _violates(path):
    """Whether one path breaks a rule, every pair of executions compared."""
    for i, (a, a0, a1) in enumerate(path):
        for b, b0, b1 in path[i + 1 :]:
            for x, x0, x1, y, y0, y1 in ((a, a0, a1, b, b0, b1), (b, b0, b1, a, a0, a1)):
                if x[0] == "move" and y[0] != "move" and y[2] != RYDBERG:
                    reach = {LINES[y[2]][1]} | ({LINES[y[3]][1]} if y[3] != y[2] else set())
                    if set(x[8]) & reach and x0 < y1 and y0 < x1:
                        return "transit"
            if a[0] == "move" and b[0] == "move" and set(a[8]) & set(b[8]) and b0 < a1:
                return "order"
            if (_touches(a) and _zoned(b)) or (_zoned(a) and _touches(b)):
                if b0 < a1:
                    return "zone"
    # A site's arrival against the departures since the arrival before it.
    arrivals = {t for n, _, _ in path if n[0] == "move" for t in n[10]}
    for s in arrivals:
        left = []
        for n, _, n1 in path:
            if n[0] != "move":
                continue
            leaves = any(f in (s, _sites.ANY_SITE) for f in n[9])
            arrives = s in n[10]
            if leaves:
                if left and left[-1][0] == "arrived":
                    left = []
                left.append(("left", n1, n))
            if arrives:
                if any(m is not n and end > n1 for kind, end, m in left if kind == "left"):
                    return "site"
                left.append(("arrived", n1, n))
    return None


_EXECUTION_SEEDS = list(range(20))


@pytest.mark.parametrize("seed", _EXECUTION_SEEDS)
def test_generated_programs_against_every_execution_of_every_path(seed):
    import random

    rng = random.Random(seed)
    tree = _timed(rng, _program(rng))
    expected = [v for v in map(_violates, _paths(tree)) if v]
    try:
        confirm(LINES, tree, zones=ZONES)
    except pulse.CompilationError as e:
        assert expected, (seed, str(e))
    else:
        assert not expected, (seed, expected)


@pytest.mark.level3
def test_generated_programs_against_every_execution_of_every_path_at_every_seed():
    _seeds.every_seed(
        test_generated_programs_against_every_execution_of_every_path,
        range(2000),
        keep="_EXECUTION_SEEDS",
    )


# Segments: where the qudits are over one run.


def then_arm(branch, rounds):
    return True


@pytest.mark.level0
def test_segments_of_a_run_give_where_the_qudits_rest_and_which_are_carried():
    tree = [
        dr(0, 0, 100),
        mv(100, 300, (0, 1), (0, 1), (16, 17)),
        dr(RYDBERG, 400, 50, reach=((0, 1),)),
        mv(450, 300, (0, 1), (16, 17), (0, 1)),
    ]
    found = list(_sites_time.segments(tree, {0: 0, 1: 1, 2: 2}, then_arm))
    assert found == [
        (0, 100, {0: 0, 1: 1, 2: 2}, {}),
        (100, 400, {2: 2}, {0: (0, 16, AOD, 100, 400), 1: (1, 17, AOD, 100, 400)}),
        (400, 450, {0: 16, 1: 17, 2: 2}, {}),
        (450, 750, {2: 2}, {0: (16, 0, AOD, 450, 750), 1: (17, 1, AOD, 450, 750)}),
    ]
    # Without a move: one stretch, to the end of the run.
    assert list(_sites_time.segments([dr(0, 0, 100), dr(1, 50, 200)], {0: 0}, then_arm)) == [
        (0, 250, {0: 0}, {})
    ]


def test_segments_follow_the_arm_each_round_takes_and_read_a_long_loop_lazily():
    body = branch([mv(0, 10, (0,), (0,), (16,), shifts=(100,))], [dr(0, 0, 10, shifts=(100,))])
    tree = [loop(10**8, body, mv(50, 10, (0,), (_sites.ANY_SITE,), (0,), line=SLM, shifts=(100,)))]
    asked = []

    def odd_rounds(branch, rounds):
        asked.append((branch, rounds))
        return rounds[0] % 2 == 1

    found = _sites_time.segments(tree, {0: 0}, odd_rounds)
    first = [next(found) for _ in range(5)]
    assert first == [
        (0, 50, {0: 0}, {}),
        (50, 60, {}, {0: (0, 0, SLM, 50, 60)}),
        (60, 100, {0: 0}, {}),
        (100, 110, {}, {0: (0, 16, AOD, 100, 110)}),
        (110, 150, {0: 16}, {}),
    ]
    assert asked[:2] == [(0, (0,)), (0, (1,))]
    assert len(asked) <= 4


def test_segments_wait_for_moves_written_later_that_start_sooner():
    # The else arm's move of qudit 1 starts during qudit 0's, written
    # before it; the next round's move starts before this round's ends.
    tree = [
        mv(0, 100, (0,), (0,), (16,)),
        branch([], [mv(10, 20, (1,), (1,), (17,), line=SLM)]),
    ]
    found = list(_sites_time.segments(tree, {0: 0, 1: 1}, lambda branch, rounds: False))
    assert [(t0, t1, sorted(carried)) for t0, t1, _, carried in found] == [
        (0, 10, [0]),
        (10, 30, [0, 1]),
        (30, 100, [0]),
    ]
    tree = [loop(2, mv(0, 100, (0,), (16,), (16,), shifts=(50,)), dr(1, 0, 10, shifts=(50,)))]
    found = list(_sites_time.segments(tree, {0: 16}, then_arm))
    assert [(t0, t1) for t0, t1, _, _ in found] == [(0, 50), (50, 100), (100, 150)]


def test_a_move_of_no_length_lands_as_it_leaves():
    found = list(
        _sites_time.segments([mv(10, 0, (0,), (0,), (16,)), dr(0, 0, 20)], {0: 0}, then_arm)
    )
    assert found == [(0, 10, {0: 0}, {}), (10, 20, {0: 16}, {})]


def _held_while_reading(rounds):
    """The peak memory of reading segments() of a loop of *rounds* rounds
    followed by a move written after it that runs first, and the count."""
    import tracemalloc

    tree = [
        loop(
            rounds,
            mv(0, 30, (0,), (0,), (3,), shifts=(100,)),
            mv(40, 30, (0,), (3,), (0,), shifts=(100,)),
        ),
        mv(5, 10, (1,), (1,), (16,), line=SLM),
    ]
    tracemalloc.start()
    try:
        count = sum(1 for _ in _sites_time.segments(tree, {0: 0, 1: 1}, then_arm))
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    return peak, count


def test_segments_hold_no_more_as_the_rounds_grow():
    # Read in the order written, every move of the loop that runs after the
    # move written after it was held (8 MB at 1e4 rounds).
    peak, count = _held_while_reading(20_000)
    assert count == 4 * 20_000 + 1
    assert peak < 1_000_000


@pytest.mark.level2
def test_segments_of_a_million_rounds_hold_no_more():
    # In a process of its own: tracemalloc counts every thread's allocations,
    # and in a pytest-xdist worker execnet's thread allocates while this runs
    # (1.17 MB peak on free-threaded 3.14).
    import os
    import subprocess
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    code = (
        f"import sys; sys.path.insert(0, {str(root)!r}); "
        "from tests.test_sites_time import _held_while_reading; "
        "print(*_held_while_reading(10**6))"
    )
    run = subprocess.run(
        [sys.executable, "-c", code], env=dict(os.environ), capture_output=True, text=True
    )
    assert run.returncode == 0, run.stderr
    peak, count = (int(word) for word in run.stdout.split()[-2:])
    assert count == 4 * 10**6 + 1
    assert peak < 1_000_000


def _choices(seed):
    """An arm per (branch, rounds), the same however often and in whatever
    order it is asked (segments() asks out of program order)."""
    import random

    def choose(branch, rounds):
        return random.Random(str((seed, branch, rounds))).random() < 0.5

    return choose


def _run(nodes, choose):
    """One run of *nodes* as written: (node, start) per op, in program
    order, the ifs numbered as segments() numbers them."""
    numbers = {}

    def number(nodes):
        for node in nodes:
            if node[0] == "for":
                number(node[2])
            elif node[0] == "if":
                numbers[id(node)] = len(numbers)
                number(node[1])
                number(node[2])

    number(nodes)
    out = []

    def walk(nodes, rounds):
        for node in nodes:
            if node[0] == "for":
                for k in range(node[1]):
                    walk(node[2], (*rounds, k))
            elif node[0] == "if":
                walk(node[1] if choose(numbers[id(node)], rounds) else node[2], rounds)
            else:
                out.append(
                    (node, node[4] + sum(k * s for k, s in zip(rounds, node[6], strict=False)))
                )

    walk(nodes, ())
    return out


def _segments_by_hand(tree, start, choose):
    run = _run(tree, choose)
    events = []
    for seq, (node, t0) in enumerate(n for n in run if n[0][0] == "move"):
        events.append((t0, 1, seq, "start", node, t0, t0 + node[5]))
        events.append((t0 + node[5], 0, seq, "end", node, t0, t0 + node[5]))
    at, carried, now, out = dict(start), {}, 0, []
    for t, _, _, what, node, t0, t1 in sorted(events, key=lambda e: e[:3]):
        if t > now:
            out.append((now, t, dict(at), dict(carried)))
            now = t
        for q, s in zip(node[8], node[10], strict=True):
            if what == "start":
                carried[q] = (at.pop(q, _sites.ANY_SITE), s, node[2], t0, t1)
            else:
                carried.pop(q, None)
                at[q] = s
    end = max((t0 + node[5] for node, t0 in run), default=0)
    if end > now:
        out.append((now, end, dict(at), dict(carried)))
    return out


_SEGMENTS_SEEDS = list(range(20))


@pytest.mark.parametrize("seed", _SEGMENTS_SEEDS)
def test_generated_segments_against_a_run_written_out(seed):
    import random

    rng = random.Random(seed)
    tree = _timed(rng, _program(rng))
    try:
        confirm(LINES, tree, zones=ZONES)
    except pulse.CompilationError:
        return
    start = {0: 0, 1: 1, 2: 2}
    found = list(_sites_time.segments(tree, start, _choices(seed)))
    assert found == _segments_by_hand(tree, start, _choices(seed)), seed


@pytest.mark.level3
def test_generated_segments_against_a_run_written_out_at_every_seed():
    _seeds.every_seed(
        test_generated_segments_against_a_run_written_out,
        range(2000),
        keep="_SEGMENTS_SEEDS",
    )


# ── Real schedules ─────────────────────────────────────────────────────────
#
# Qudits 0..3 can be moved (sites 0..3; 16 sites at y = 0 um, 16 at y = 40
# um); qudit 8's drive line stands in for the move line, qudit 9's for a zone
# line whose zone holds sites 16..19.

POSITIONS = [(6.0 * i, 0.0) for i in range(16)] + [(6.0 * i, 40.0) for i in range(16)]
START = {q: q for q in range(4)}
QS = pulse.quantum_system(
    name="sited_in_time",
    qudits={
        i: PhysicalQudit(i, 5.0e9 + 1.0e7 * i, 50.0, 30.0, anharmonicity_hz=-2.5e8)
        for i in range(10)
    },
    clock_ghz=1.0,
)
BOX = pulse.Controller(
    clock_ghz=1.0,
    drive_lines=[DriveLine(i) for i in range(10)],
    readout_lines=list(range(10)),
)
ENTANGLING = frozenset(range(16, 20))


class StandInMoveLine:
    """1 ns per nm of the longest path (40 um: 40 us)."""

    name = "mover"

    def shortest_ns(self, positions, at, moving):
        return 1000.0 * max(math.dist(positions[at[q]], positions[s]) for q, s in moving.items())


MOVES: dict[int, tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]] = {}
REACHES: dict[int, tuple[tuple[int, ...], ...]] = {}
FIRST = 1 << 20


def move(line, *qudits, to, duration=None):
    """The test statement (see the module docstring)."""
    raise AssertionError("move() runs only in a kernel")


def zone_drive(line, waveform):
    """A drive on the stand-in zone line that records its reach."""
    raise AssertionError("zone_drive() runs only in a kernel")


@pytest.fixture(autouse=True)
def statements(monkeypatch):
    monkeypatch.setattr(_sites, "system_sites", lambda system: (POSITIONS, START))
    plain = _emitter.PulseIREmitter._dispatch_call

    def dispatch(self, callable_val, call_args, kwargs):
        if callable_val is move:
            line, *qudits = call_args
            given = dict(kwargs or {})
            indices, from_sites, ns = _sites.moved(
                self, StandInMoveLine(), qudits, given["to"], given.get("duration")
            )
            self._push_pulse_results("wait", [line, round(ns * self.b.clock_ghz)])
            number = FIRST + len(MOVES) + len(REACHES)
            self.b._record(_SITE, [number, 2])
            to = tuple(given["to"])
            MOVES[number] = (indices, from_sites, to)
            return
        if callable_val is zone_drive:
            reach = tuple(
                tuple(q for q, s in sorted(state.items()) if s in ENTANGLING)
                for state in _sites.now(self)
            )
            self._push_pulse_results("drive", list(call_args))
            number = FIRST + len(MOVES) + len(REACHES)
            self.b._record(_SITE, [number, 0])
            REACHES[number] = reach
            return
        plain(self, callable_val, call_args, kwargs)

    monkeypatch.setattr(_emitter.PulseIREmitter, "_dispatch_call", dispatch)
    MOVES.clear()
    REACHES.clear()


def scheduled(kernel, **options):
    """The scheduled program of *kernel*, its stand-in waits read back as
    moves and its stand-in zone drives with their reach: (lines, tree)."""
    q = QS.qudits
    low = pulse.compile(kernel, quantum_system=QS, control_system=BOX, **options).lower(
        q[0], q[1], q[2], q[3], q[8], q[9]
    )
    lines, tree = low._module.site_tree()
    named = []
    for role, qudit in lines:
        if role == "drive" and qudit == 8:
            named.append(("move", 0, "mover"))
        elif role == "drive" and qudit == 9:
            named.append(("drive", (0, 1, 2, 3), "rydberg"))
        else:
            named.append((role, qudit))

    def back(nodes):
        out = []
        for node in nodes:
            if node[0] == "for":
                out.append(("for", node[1], back(node[2])))
            elif node[0] == "if":
                out.append(("if", back(node[1]), back(node[2])))
            elif node[0] == "wait" and node[1] in MOVES:
                out.append(("move", *node[1:8], *MOVES[node[1]]))
            elif node[0] == "drive" and node[1] in REACHES:
                out.append((*node, REACHES[node[1]]))
            else:
                out.append(node)
        return out

    zone = {
        i: ZoneLine("entangling", ENTANGLING, (0, 1, 2, 3))
        for i, e in enumerate(named)
        if len(e) > 2 and e[2] == "rydberg"
    }
    return named, back(tree), zone


def count(nodes, kind):
    total = 0
    for node in nodes:
        if node[0] in ("for", "if"):
            total += sum(count(part, kind) for part in node[1:] if isinstance(part, list))
        total += node[0] == kind
    return total


@pulse.kernel
def drive_in_transit(a, b, c, d, mover_q, beam_q):
    mover = get_drive_line(mover_q)
    raman = get_drive_line(a)
    move(mover, a, b, to=(16, 17))
    drive(raman, square(1000, 0.1))


@pulse.kernel
def drive_after_sync(a, b, c, d, mover_q, beam_q):
    mover = get_drive_line(mover_q)
    raman = get_drive_line(a)
    move(mover, a, b, to=(16, 17))
    sync(mover, raman)
    drive(raman, square(1000, 0.1))


@pytest.mark.level0
def test_the_schedule_of_a_drive_that_is_not_synced_after_a_move_is_refused():
    lines, tree, zones = scheduled(drive_in_transit)
    assert count(tree, "move") == 1
    with pytest.raises(pulse.CompilationError) as caught:
        confirm(lines, tree, zones=zones)
    assert str(caught.value).startswith("qudits 0, 1 are carried 0 ns..40 us by 'mover'")
    lines, tree, zones = scheduled(drive_after_sync)
    confirm(lines, tree, zones=zones)


@pulse.kernel
def zoned_cycle(a, b, c, d, mover_q, beam_q):
    mover = get_drive_line(mover_q)
    beam = get_drive_line(beam_q)
    for _ in range(1000):
        move(mover, a, b, to=(16, 17))
        sync(mover, beam)
        zone_drive(beam, square(200, 0.1))
        sync(beam, mover)
        move(mover, a, b, to=(0, 1))
        sync(mover, beam)


@pulse.kernel
def zoned_cycle_unsynced(a, b, c, d, mover_q, beam_q):
    mover = get_drive_line(mover_q)
    beam = get_drive_line(beam_q)
    for _ in range(1000):
        move(mover, a, b, to=(16, 17))
        zone_drive(beam, square(200, 0.1))
        sync(beam, mover)
        move(mover, a, b, to=(0, 1))


@pytest.mark.level0
def test_a_kept_zoned_cycle_is_confirmed_by_walking_its_body_once():
    lines, tree, zones = scheduled(zoned_cycle)
    assert [node[0] for node in tree] == ["for"]
    assert count(tree, "move") == 2
    assert [n[8] for n in tree[0][2] if n[0] == "drive" and len(n) > 8] == [((0, 1),)]
    confirm(lines, tree, zones=zones)
    lines, tree, zones = scheduled(zoned_cycle_unsynced)
    with pytest.raises(pulse.CompilationError, match="written before it, runs 0 ns..40 us"):
        confirm(lines, tree, zones=zones)


@pulse.kernel
def refill_on_a_result(a, b, c, d, mover_q, beam_q):
    mover = get_drive_line(mover_q)
    beam = get_drive_line(beam_q)
    m = readout(get_readout_line(c), square(400, 0.1))
    if m:
        move(mover, a, to=(16,))
    sync(mover, beam)
    zone_drive(beam, square(200, 0.1))


@pytest.mark.level0
def test_a_zone_drive_after_a_measured_if_has_a_reach_per_path_and_is_confirmed():
    lines, tree, zones = scheduled(refill_on_a_result)
    assert count(tree, "move") == 1
    reaches = [n[8] for n in tree if n[0] == "drive" and len(n) > 8]
    assert reaches == [((), (0,))] or reaches == [((0,), ())]
    confirm(lines, tree, zones=zones)


# ── Idle fill: a transit is not idle ───────────────────────────────────────


class _Tree:
    def __init__(self, lines, tree):
        self._found = (lines, tree)

    def site_tree(self):
        return self._found


@pytest.mark.level0
def test_a_qudits_transit_is_not_an_idle_window_of_its_drive_line():
    lines = [("drive", 0), ("drive", 1), ("move", 0)]
    tree = [
        ("drive", 0, 0, 0, 0, 100, [], False),
        ("drive", 1, 1, 1, 0, 100, [], False),
        ("move", 2, 2, -1, 300, 400, [], False, (0,), (0,), (16,)),
        ("drive", 3, 0, 0, 1000, 100, [], False),
        ("drive", 4, 1, 1, 1000, 100, [], False),
    ]
    read_lines, items = _idle_windows.read(_Tree(lines, tree))
    found = _idle_windows.gaps(read_lines, items)
    # Qudit 0 idles 100..300 and 700..1000; qudit 1 the whole 100..1000.
    assert [g.idle() for g in found[0]][1] == [(100, 300), (700, 1000)]
    assert [g.idle() for g in found[1]][1] == [(100, 1000)]
    # A drive line that reaches moving qudits idles through the transit.
    found = _idle_windows.gaps(read_lines, items, reaches_moving={0})
    assert [g.idle() for g in found[0]][1] == [(100, 1000)]


def test_a_transit_written_after_the_qudits_next_drive_is_laid_by_time():
    # The move of qudit 2 is written last and runs at 20..23, in the
    # window 9..51 between its two drives.
    lines = [("drive", 0), ("drive", 1), ("drive", 2), ("move", 0)]
    tree = [
        ("drive", 0, 2, 2, 7, 2, [], False),
        ("drive", 1, 2, 2, 51, 5, [], False),
        ("move", 2, 3, -1, 20, 3, [], False, (2,), (2,), (3,)),
    ]
    read_lines, items = _idle_windows.read(_Tree(lines, tree))
    gap = _idle_windows.gaps(read_lines, items)[2][1]
    assert (gap.start, gap.end, gap.idle()) == (9, 51, [(9, 20), (23, 51)])


def test_the_last_check_of_an_idle_fill_looks_at_moves():
    lines = [("drive", 0), ("move", 0, "aod")]
    tree = [
        ("move", 1, 1, -1, 0, 100, [], False, (0,), (0,), (16,)),
        ("drive", -1, 0, 0, 50, 10, [], False),
    ]
    read_lines, items = _idle_windows.read(_Tree(lines, tree))
    with pytest.raises(pulse.InternalError, match="a move carries it"):
        _idle_windows._clear_of_the_qudit(read_lines, items, "k")
    _idle_windows._clear_of_the_qudit(read_lines, items, "k", reaches_moving={0})


def test_a_named_line_of_one_qudit_is_not_its_own_line():
    lines = [("drive", (3,), "zone"), ("drive", (3,)), ("drive", 3)]
    assert _idle_windows.read(_Tree(lines, []))[0] == [("drive", -1), ("drive", 3), ("drive", 3)]


def test_idle_windows_read_lines_in_the_walks_form():
    lines = [("drive", (0,)), ("move", 0, "aod"), ("drive", (0, 1), "rydberg"), ("readout", 1)]
    assert _idle_windows.read(_Tree(lines, []))[0] == [
        ("drive", 0),
        ("move", -1),
        ("drive", -1),
        ("readout", 1),
    ]


def test_the_check_reads_a_module_through_its_site_tree():
    lines = [("drive", 0), ("move", 0, "aod")]
    tree = [
        ("move", None, 1, -1, 0, 400, [], False, (0,), (0,), (16,)),
        ("drive", None, 0, 0, 100, 100, [], False),
    ]
    with pytest.raises(pulse.CompilationError, match="carried 0 ns..400 ns by 'aod'"):
        _sites_time.check(_Tree(lines, tree))
