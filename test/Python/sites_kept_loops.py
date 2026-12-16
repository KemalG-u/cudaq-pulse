# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck --strict-whitespace %s

# Kernels that move qudits between sites with a test move statement, in kept
# loops and measured ifs: which loops stay kept and how many ifs remain.
# The statement and the sites are set up as tests/test_sites.py's fixture does.
# Replaces, from tests/test_sites.py:
#   test_a_kept_loop_stays_kept_only_when_its_rounds_end_where_they_begin
#   test_kept_loops_and_the_kernels_they_call
#   test_a_kept_loop_around_a_measured_if
#   test_a_loop_left_at_a_break_is_left_where_the_break_is
#   test_a_kept_loop_whose_rounds_end_on_the_paths_they_begin_on_stays_kept
#   test_path_states_keep_only_the_outcomes_that_decide_the_sites
#   test_a_loop_traced_again_in_each_attempt_at_the_loops_around_it_widens_afresh
#   test_a_loop_whose_sites_settle_after_its_first_round_keeps_the_rest
#   test_a_loop_whose_sites_still_change_past_the_rounds_peeled
#   test_a_loop_whose_sites_settle_after_three_rounds_keeps_the_rest
#   test_a_result_a_kept_loop_carries_out_keeps_its_outcomes

import math

import cudaq_pulse as pulse
from cudaq_pulse import _sites
from cudaq_pulse.controller import ControllerLimitError, DriveLine
from cudaq_pulse.kernel import _emitter
from cudaq_pulse.quantum_systems import PhysicalQudit

POSITIONS = [(6.0 * i, 0.0) for i in range(16)] + [(6.0 * i, 40.0) for i in range(16)]
START = {q: q for q in range(8)}
QS = pulse.quantum_system(
    name="sited",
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


class StandInMoveLine:
    """A move line's rules as plain data: 1 us per um of the longest move,
    and qudits moved together keep their order along x and along y."""

    name = "mover"

    def __init__(self, ns_per_um: float = 1000.0, keeps_order: bool = True) -> None:
        self.ns_per_um = ns_per_um
        self.keeps_order = keeps_order
        self.asked: list[tuple[dict[int, int], dict[int, int]]] = []

    def shortest_ns(self, positions, at, moving):
        self.asked.append((dict(at), dict(moving)))
        if self.keeps_order:
            qs = sorted(moving)
            for i, a in enumerate(qs):
                for b in qs[i + 1 :]:
                    for axis, word in ((0, "x"), (1, "y")):
                        before = positions[at[a]][axis] - positions[at[b]][axis]
                        after = positions[moving[a]][axis] - positions[moving[b]][axis]
                        if before * after < 0 or (before != 0) != (after != 0):
                            raise ControllerLimitError(
                                [f"mover: qudits {a} and {b} would cross or merge along {word}"]
                            )
        longest = max(math.dist(positions[at[q]], positions[s]) for q, s in moving.items())
        return self.ns_per_um * longest


def move(line, *qudits, to, duration=None):
    """The test statement (see the module docstring); never runs on the host."""
    raise AssertionError("move() runs only in a kernel")


def where():
    """Records where the qudits are at this point of the trace."""
    raise AssertionError("where() runs only in a kernel")


LINE = StandInMoveLine()
SEEN: list = []

# The test statements, run by the tracer as the pytest fixture runs them.
_sites.system_sites = lambda system: (POSITIONS, START)
_plain = _emitter.PulseIREmitter._dispatch_call


def _dispatch(self, callable_val, call_args, kwargs):
    if callable_val is move:
        line, *qudits = call_args
        given = dict(kwargs or {})
        line_used = given.get("rules", LINE)
        _, _, ns = _sites.moved(self, line_used, qudits, given["to"], given.get("duration"))
        self._push_pulse_results("wait", [line, round(ns * self.b.clock_ghz)])
        return
    if callable_val is where:
        SEEN.append(_sites.now(self))
        self.stack.append(None)
        return
    _plain(self, callable_val, call_args, kwargs)


_emitter.PulseIREmitter._dispatch_call = _dispatch


def lowered(kernel, **options):
    q = QS.qudits
    return pulse.compile(kernel, quantum_system=QS, control_system=BOX, **options).lower(
        q[0], q[1], q[2], q[3], q[8]
    )


def case(name, text):
    print(f"// CASE: {name}")
    print(text)


@pulse.kernel
def kept_cycle(a, b, c, d, mover_q):
    mover = get_drive_line(mover_q)
    line = get_drive_line(a)
    for _ in range(1000):
        drive(line, square(100, 0.1))
        sync(line, mover)
        move(mover, a, b, to=(16, 17))
        move(mover, a, b, to=(0, 1))
        sync(mover, line)
    where()


@pulse.kernel
def one_way(a, b, c, d, mover_q):
    mover = get_drive_line(mover_q)
    for i in range(3):
        move(mover, a, to=(16 + i,))
    where()


@pulse.kernel
def ends_elsewhere(a, b, c, d, mover_q):
    mover = get_drive_line(mover_q)
    for _ in range(3):
        move(mover, a, to=(16,), duration=50_000)
        move(mover, a, to=(17,), duration=50_000)
    where()


def moves_and_back(mover, a):
    move(mover, a, to=(16,))
    move(mover, a, to=(0,))


@pulse.kernel
def helper_in_a_loop(a, b, c, d, mover_q):
    mover = get_drive_line(mover_q)
    for _ in range(100):
        moves_and_back(mover, a)
        for _ in range(10):
            move(mover, b, to=(17,))
            move(mover, b, to=(1,))


def leaves(mover, a):
    move(mover, a, to=(16,))


@pulse.kernel
def helper_that_leaves(a, b, c, d, mover_q):
    mover = get_drive_line(mover_q)
    for _ in range(2):
        leaves(mover, a)
        move(mover, b, to=(17,))
        for _ in range(4):
            move(mover, c, to=(18,))
    where()


@pulse.kernel
def refill_each_round(a, b, c, d, mover_q):
    mover = get_drive_line(mover_q)
    r = get_readout_line(a)
    for _ in range(3):
        m = readout(r, square(200, 0.05))
        sync(r, mover)
        if m:
            move(mover, a, to=(16,))
        sync(mover, r)
    where()


@pulse.kernel
def there_and_back_on_one_path(a, b, c, d, mover_q):
    mover = get_drive_line(mover_q)
    r = get_readout_line(a)
    for _ in range(3):
        m = readout(r, square(200, 0.05))
        sync(r, mover)
        if m:
            move(mover, a, to=(16,))
            move(mover, a, to=(0,))
        sync(mover, r)
    where()


@pulse.kernel
def break_then_elsewhere(a, b, c, d, mover_q):
    mover = get_drive_line(mover_q)
    r = get_readout_line(a)
    for _ in range(3):
        move(mover, a, to=(16,))
        m = readout(r, square(200, 0.05))
        sync(r, mover)
        if m:
            break
        move(mover, a, to=(0,))
    move(mover, b, to=(17,))
    where()


@pulse.kernel
def kept_with_an_else_that_moves_nothing(a, b, c, d, mover_q):
    mover = get_drive_line(mover_q)
    r = get_readout_line(a)
    m = readout(r, square(200, 0.05))
    sync(r, mover)
    if m:
        move(mover, a, to=(16,))
    sync(mover, r)
    for _ in range(50):
        m = readout(r, square(200, 0.05))
        sync(r, mover)
        if m:
            move(mover, a, to=(16,))
        else:
            drive(get_drive_line(b), square(40, 0.1))
        sync(mover, r)
    where()


@pulse.kernel
def kept_reset_by_its_own_result(a, b, c, d, mover_q):
    mover = get_drive_line(mover_q)
    r = get_readout_line(a)
    for _ in range(50):
        m = readout(r, square(200, 0.05))
        sync(r, mover)
        if m:
            move(mover, a, to=(16,))
        sync(mover, r)
        if m:
            move(mover, a, to=(0,))
        sync(mover, r)
    where()


@pulse.kernel
def kept_on_narrower_paths(a, b, c, d, mover_q):
    mover = get_drive_line(mover_q)
    r = get_readout_line(a)
    m = readout(r, square(200, 0.05))
    n = readout(r, square(200, 0.05))
    sync(r, mover)
    if m:
        move(mover, a, to=(16,))
    sync(mover, r)
    if n:
        move(mover, a, to=(16,))
    else:
        move(mover, a, to=(0,))
    sync(mover, r)
    for _ in range(50):
        if m:
            move(mover, a, to=(16,))
        else:
            move(mover, a, to=(0,))
        sync(mover, r)
    where()


def nested_kept(rounds):
    @pulse.kernel
    def kernel(a, b, c, d, mover_q):
        mover = get_drive_line(mover_q)
        r = get_readout_line(a)
        for _ in range(2):
            for _ in range(2):
                for _ in range(2):
                    for _ in range(2):
                        m = readout(r, square(200, 0.05))
                        sync(r, mover)
                        if m:
                            move(mover, a, to=(16,))
                        sync(mover, r)
                        for _ in range(rounds):
                            m = readout(r, square(200, 0.05))
                            sync(r, mover)
                            if m:
                                move(mover, a, to=(16,))
                            else:
                                drive(get_drive_line(b), square(40, 0.1))
                            sync(mover, r)
                        move(mover, a, to=(0,))
        where()

    return kernel


def settles_after_one_round(rounds):
    @pulse.kernel
    def kernel(a, b, c, d, mover_q):
        mover = get_drive_line(mover_q)
        r = get_readout_line(a)
        for _ in range(rounds):
            m = readout(r, square(200, 0.05))
            sync(r, mover)
            if m:
                move(mover, a, to=(16,))
            else:
                move(mover, a, to=(0,))
            sync(mover, r)
        where()

    return kernel


def three_results_settle_after_three_rounds(rounds):
    @pulse.kernel
    def kernel(a, b, c, d, mover_q):
        mover = get_drive_line(mover_q)
        r = get_readout_line(a)
        for _ in range(rounds):
            m0 = readout(r, square(200, 0.05))
            m1 = readout(r, square(200, 0.05))
            m2 = readout(r, square(200, 0.05))
            sync(r, mover)
            if m0:
                move(mover, c, to=(18,))
            if m1:
                move(mover, d, to=(23,))
                move(mover, a, to=(16,))
            else:
                move(mover, a, to=(20,))
            if m2:
                move(mover, d, to=(19,))
                move(mover, c, to=(22,))
            sync(mover, r)
        where()

    return kernel


def carried_result(rounds):
    @pulse.kernel
    def kernel(a, b, c, d, mover_q):
        mover = get_drive_line(mover_q)
        r = get_readout_line(a)
        m = readout(r, square(200, 0.05))
        sync(r, mover)
        if m:
            move(mover, a, to=(16,))
        sync(mover, r)
        for _ in range(rounds):
            m = readout(r, square(200, 0.05))
            sync(r, mover)
            if m:
                move(mover, a, to=(16,))
            else:
                move(mover, a, to=(0,))
            sync(mover, r)
        # The last round's result: qudit 0 is at 16 exactly when it is 1.
        if m:
            move(mover, a, to=(0,))
        sync(mover, r)
        where()
        move(mover, b, to=(16,))

    return kernel


def carried_under_two_names(rounds, tested):
    @pulse.kernel
    def on_m(a, b, c, d, mover_q):
        mover = get_drive_line(mover_q)
        r = get_readout_line(a)
        m = readout(r, square(200, 0.05))
        sync(r, mover)
        last = m
        if m:
            move(mover, a, to=(16,))
        sync(mover, r)
        for _ in range(rounds):
            m = readout(r, square(200, 0.05))
            sync(r, mover)
            last = m  # noqa: F841 (a second name for the result carried out)
            if m:
                move(mover, a, to=(16,))
            else:
                move(mover, a, to=(0,))
            sync(mover, r)
        if m:
            move(mover, a, to=(0,))
        sync(mover, r)
        where()
        move(mover, b, to=(16,))

    @pulse.kernel
    def on_last(a, b, c, d, mover_q):
        mover = get_drive_line(mover_q)
        r = get_readout_line(a)
        m = readout(r, square(200, 0.05))
        sync(r, mover)
        last = m
        if m:
            move(mover, a, to=(16,))
        sync(mover, r)
        for _ in range(rounds):
            m = readout(r, square(200, 0.05))
            sync(r, mover)
            last = m
            if m:
                move(mover, a, to=(16,))
            else:
                move(mover, a, to=(0,))
            sync(mover, r)
        if last:
            move(mover, a, to=(0,))
        sync(mover, r)
        where()
        move(mover, b, to=(16,))

    return on_m if tested == "m" else on_last


# A loop whose rounds end where they begin stays kept; one that ends
# elsewhere is written out.
case("kept_cycle", lowered(kept_cycle).mlir())
case("one_way", lowered(one_way).mlir())
case("ends_elsewhere", lowered(ends_elsewhere).mlir())

# CHECK-LABEL: // CASE: kept_cycle{{$}}
# CHECK-COUNT-1: scf.for
# CHECK-NOT:     scf.for
# CHECK-LABEL: // CASE: one_way{{$}}
# CHECK-NOT:     scf.for
# CHECK-LABEL: // CASE: ends_elsewhere{{$}}
# CHECK-NOT:     scf.for

# Kept loops around a helper's moves, and a helper that leaves.
case("helper_in_a_loop", lowered(helper_in_a_loop).mlir())
case("helper_that_leaves", lowered(helper_that_leaves).mlir())

# CHECK-LABEL: // CASE: helper_in_a_loop{{$}}
# CHECK-COUNT-2: scf.for
# CHECK-NOT:     scf.for
# CHECK-LABEL: // CASE: helper_that_leaves{{$}}
# CHECK-NOT:     scf.for

# A kept loop around a measured if.
case("refill_each_round", lowered(refill_each_round).mlir())
case("refill_each_round_written_out", lowered(refill_each_round, unroll_threshold=100).mlir())
case("there_and_back_on_one_path", lowered(there_and_back_on_one_path).mlir())

# CHECK-LABEL: // CASE: refill_each_round{{$}}
# CHECK-COUNT-1: scf.for
# CHECK-NOT:     scf.for
# CHECK-LABEL: // CASE: refill_each_round_written_out{{$}}
# CHECK-NOT:     scf.for
# CHECK-LABEL: // CASE: there_and_back_on_one_path{{$}}
# CHECK-COUNT-1: scf.for
# CHECK-NOT:     scf.for

# A loop left at a measured break.
case("break_then_elsewhere", lowered(break_then_elsewhere, loop_exit="run_out").mlir())

# CHECK-LABEL: // CASE: break_then_elsewhere{{$}}
# CHECK-COUNT-1: scf.for
# CHECK-NOT:     scf.for

# Kept loops whose rounds end on the outcomes they begin on.
text = lowered(kept_with_an_else_that_moves_nothing).mlir()
case("else_moves_nothing_for", text)
case("else_moves_nothing_if", text)
case("reset_by_its_own_result", lowered(kept_reset_by_its_own_result).mlir())

# CHECK-LABEL: // CASE: else_moves_nothing_for{{$}}
# CHECK-COUNT-1: scf.for
# CHECK-NOT:     scf.for
# CHECK-LABEL: // CASE: else_moves_nothing_if{{$}}
# CHECK-COUNT-2: scf.if
# CHECK-NOT:     scf.if
# CHECK-LABEL: // CASE: reset_by_its_own_result{{$}}
# CHECK-COUNT-1: scf.for
# CHECK-NOT:     scf.for

# Rounds that end on outcomes of other results, at the same sites.
case("narrower_paths", lowered(kept_on_narrower_paths).mlir())

# CHECK-LABEL: // CASE: narrower_paths{{$}}
# CHECK-COUNT-1: scf.for
# CHECK-NOT:     scf.for

# A loop traced again in each attempt at the four loops around it.
for rounds in (50, 100_000_000):
    text = lowered(nested_kept(rounds)).mlir()
    case(f"nested_kept {rounds} for", text)
    case(f"nested_kept {rounds} if", text)

# CHECK-LABEL: // CASE: nested_kept 50 for{{$}}
# CHECK-COUNT-5: scf.for
# CHECK-NOT:     scf.for
# CHECK-LABEL: // CASE: nested_kept 50 if{{$}}
# CHECK-COUNT-2: scf.if
# CHECK-NOT:     scf.if
# CHECK-LABEL: // CASE: nested_kept 100000000 for{{$}}
# CHECK-COUNT-5: scf.for
# CHECK-NOT:     scf.for
# CHECK-LABEL: // CASE: nested_kept 100000000 if{{$}}
# CHECK-COUNT-2: scf.if
# CHECK-NOT:     scf.if

# Sites that settle after the first round: one round written out, the rest
# one loop; written out whole under a high threshold.
text = lowered(settles_after_one_round(100_000_000)).mlir()
case("settles_after_one_round for", text)
case("settles_after_one_round if", text)
case("settles_after_one_round 6", lowered(settles_after_one_round(6)).mlir())
case(
    "settles_after_one_round 6 written out",
    lowered(settles_after_one_round(6), unroll_threshold=1000).mlir(),
)

# CHECK-LABEL: // CASE: settles_after_one_round for{{$}}
# CHECK-COUNT-1: scf.for
# CHECK-NOT:     scf.for
# CHECK-LABEL: // CASE: settles_after_one_round if{{$}}
# CHECK-COUNT-2: scf.if
# CHECK-NOT:     scf.if
# CHECK-LABEL: // CASE: settles_after_one_round 6{{$}}
# CHECK-COUNT-1: scf.for
# CHECK-NOT:     scf.for
# CHECK-LABEL: // CASE: settles_after_one_round 6 written out{{$}}
# CHECK-NOT:     scf.for

# Sites that still change past the two rounds peeled: a short loop (at most
# four rounds) is written out to its end.
_peeled, _written_out = _sites._MOST_PEELED, _sites._MOST_WRITTEN_OUT
_sites._MOST_PEELED, _sites._MOST_WRITTEN_OUT = 2, 4
for rounds in (3, 4):
    lowered(three_results_settle_after_three_rounds(rounds), unroll_threshold=1000)
    case(f"peeled two {rounds}", lowered(three_results_settle_after_three_rounds(rounds)).mlir())
_sites._MOST_PEELED, _sites._MOST_WRITTEN_OUT = _peeled, _written_out

# CHECK-LABEL: // CASE: peeled two 3{{$}}
# CHECK-NOT:     scf.for
# CHECK-LABEL: // CASE: peeled two 4{{$}}
# CHECK-NOT:     scf.for

# Sites that settle after three rounds: three rounds peeled, the rest kept.
for rounds in (4, 5, 100_000_000):
    text = lowered(three_results_settle_after_three_rounds(rounds)).mlir()
    case(f"three rounds {rounds} for", text)
    case(f"three rounds {rounds} if", text)
    if rounds < 10:
        written = lowered(three_results_settle_after_three_rounds(rounds), unroll_threshold=1000)
        case(f"three rounds {rounds} written out", written.mlir())

# CHECK-LABEL: // CASE: three rounds 4 for{{$}}
# CHECK-COUNT-1: scf.for
# CHECK-NOT:     scf.for
# CHECK-LABEL: // CASE: three rounds 4 if{{$}}
# CHECK-COUNT-12: scf.if
# CHECK-NOT:     scf.if
# CHECK-LABEL: // CASE: three rounds 4 written out{{$}}
# CHECK-NOT:     scf.for
# CHECK-LABEL: // CASE: three rounds 5 for{{$}}
# CHECK-COUNT-1: scf.for
# CHECK-NOT:     scf.for
# CHECK-LABEL: // CASE: three rounds 5 if{{$}}
# CHECK-COUNT-12: scf.if
# CHECK-NOT:     scf.if
# CHECK-LABEL: // CASE: three rounds 5 written out{{$}}
# CHECK-NOT:     scf.for
# CHECK-LABEL: // CASE: three rounds 100000000 for{{$}}
# CHECK-COUNT-1: scf.for
# CHECK-NOT:     scf.for
# CHECK-LABEL: // CASE: three rounds 100000000 if{{$}}
# CHECK-COUNT-12: scf.if
# CHECK-NOT:     scf.if

# A result a kept loop carries out, under one name and under two.
case("carried_result", lowered(carried_result(100_000_000)).mlir())
for tested in ("m", "last"):
    case(f"carried as {tested}", lowered(carried_under_two_names(100_000_000, tested)).mlir())

# CHECK-LABEL: // CASE: carried_result{{$}}
# CHECK-COUNT-1: scf.for
# CHECK-NOT:     scf.for
# CHECK-LABEL: // CASE: carried as m{{$}}
# CHECK-COUNT-1: scf.for
# CHECK-NOT:     scf.for
# CHECK-LABEL: // CASE: carried as last{{$}}
# CHECK-COUNT-1: scf.for
# CHECK-NOT:     scf.for
