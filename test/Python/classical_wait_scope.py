# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck %s

# A run-time wait holds back only the lines that depend on it: what the
# scheduled program keeps of a loop that carries a measurement past a
# run-time wait, and which lines it sets apart on timelines of their own.
# Replaces these tests of tests/classical/test_wait_scope.py:
# test_one_line_keeps_its_program,
# test_a_loop_that_carries_a_measurement_stays_a_loop,
# test_with_more_lines_than_lanes_no_round_runs_ahead,
# test_rounds_ahead_that_set_no_line_apart_are_not_kept,
# test_a_request_that_reads_nothing_of_its_rounds_keeps_its_loop,
# test_requests_that_no_wait_holds_before_run_ahead_with_their_round,
# test_beside_exchanged_names_no_round_runs_ahead,
# test_a_value_tied_to_a_kept_one_runs_no_round_ahead_beside_a_loop_that_does.
# As the suite does, the process quantum system is the ladder of 8192 qudits
# and the handles are those of the ladder of 256 (tests/conftest.py,
# tests/_handles.py).

import os
import re

import cudaq_pulse as pulse
from cudaq_pulse.classical import Link
from cudaq_pulse.quantum_systems import PhysicalQudit
from cudaq_pulse.quantum_systems._registry import ENV_VAR, register_quantum_system


def ladder_target(n: int) -> pulse.QuantumSystem:
    return pulse.quantum_system(
        name=f"ladder:{n}",
        qudits={
            i: PhysicalQudit(i, 5.0e9 + 1.0e8 * i, 50.0, 30.0, anharmonicity_hz=-300e6)
            for i in range(n)
        },
    )


register_quantum_system("ladder", lambda arg: ladder_target(int(arg) if arg else 64))
os.environ[ENV_VAR] = "ladder:8192"
os.environ.setdefault("CUDAQ_PULSE_VERIFY", "1")
Q = ladder_target(256).qudits

RO, BOUNDS = 200, (16, 4000)


def length(bits: pulse.Bits) -> float:
    return 100.0 + 50.0 * bits[0]


LENGTH = pulse.classical(length, name="length_bounded", max_latency_ns=50, latency_mode="bounded")


def _seen(bits: pulse.Bits) -> pulse.Bits:
    return [bits[0]]


SEEN = pulse.classical(_seen, name="seen", max_latency_ns=40, link=1)


def _either(bits: pulse.Bits) -> pulse.Bits:
    return [bits[0] ^ bits[1]]


EITHER = pulse.classical(_either, name="either", max_latency_ns=40, link=1)


def _bit(bits: pulse.Bits) -> pulse.Bits:
    return [bits[0]]


def _tenth(bits: pulse.Bits) -> float:
    return 0.1 * bits[0]


# Calls over the first link (the one of two slots in two_slots).
BIT_LAZY = pulse.classical(_bit, name="bit_lazy", max_latency_ns=150, submit="lazy")
BIT_SOON = pulse.classical(_bit, name="bit_soon", max_latency_ns=80, submit="lazy")
BIT_NOW = pulse.classical(_bit, name="bit_now", max_latency_ns=150)
TENTH_LAZY = pulse.classical(_tenth, name="tenth_lazy", max_latency_ns=80, submit="lazy")
TENTH_NOW = pulse.classical(_tenth, name="tenth_now", max_latency_ns=80)
TENTH_OTHER = pulse.classical(_tenth, name="tenth_other", max_latency_ns=40, link=1, submit="lazy")


def two_slots():
    return pulse.ControlSystem(
        controllers=[pulse.Controller(feedback_latency_cycles=9)],
        links={"host": Link(fixed_ns=3, slots=2), "decoder": Link(feedback_ns=20)},
    )


def lower(kernel, *args, **options):
    return pulse.compile(kernel, **options).lower(*args)


def timelines(low):
    """The timeline of each line, in allocation order (as
    tests/classical/_schedule_matrix.py's line_timelines)."""
    allocations = re.findall(r"pulse\.get_(?:drive|readout)_line [^\n]*", low.mlir())
    found = {}
    for line, text in enumerate(allocations):
        match = re.search(r"classical\.timeline = (\d+)", text)
        found[line] = int(match.group(1)) if match else 0
    return found


def apart(low):
    return len(set(timelines(low).values())) > 1


def events(low):
    return sorted((e.kind, e.line, e.start_cycles, e.duration_cycles) for e in low.schedule)


def calls(low):
    return [
        (c.function, c.submit_cycles, c.due_cycles, c.taken_cycles, c.first_use_cycles)
        for c in low.classical_report()
    ]


def both(kernel, trips, **options):
    """*kernel* with its loop kept and with its loop written out."""
    return (
        lower(kernel, Q[0], Q[1], Q[2], trips, unroll_threshold=unroll, **options)
        for unroll in (0, 10**6)
    )


# One line, one run-time wait: the program has no timelines.
@pulse.kernel
def one_line(q):
    d = get_drive_line(q)
    r = get_readout_line(q)
    drive(d, square(40, 0.1))
    m = readout(r, square(RO, 0.05))
    wait(d, LENGTH.submit([m]).result(), bounds=BOUNDS)
    drive(d, square(40, 0.1))


for policy in ("asap", "alap"):
    print(f"// CASE: one line {policy}")
    print(lower(one_line, Q[0], schedule=policy).mlir())

# CHECK-LABEL: // CASE: one line asap
# CHECK-NOT:   classical.timeline
# CHECK-LABEL: // CASE: one line alap
# CHECK-NOT:   classical.timeline


def carried(shape):
    """A kernel whose loop calls ``seen`` on a carried measurement while a
    wait of run-time length holds back the drive line (tests/classical/
    test_wait_scope.py's _carried)."""
    if shape == "read":

        @pulse.kernel
        def read(q, p, t, rounds: int):
            d = get_drive_line(q)
            r = get_readout_line(q)
            s = get_readout_line(p)
            m = readout(s, square(RO, 0.05))
            tau = LENGTH.submit([m]).result()
            for _ in range(rounds):
                SEEN.submit([m]).result()
                wait(d, tau, bounds=BOUNDS)
                drive(d, square(40, 0.1))
                m = readout(r, square(RO, 0.05))

        return read
    if shape == "two calls":

        @pulse.kernel
        def two_calls(q, p, t, rounds: int):
            d = get_drive_line(q)
            r = get_readout_line(q)
            s = get_readout_line(p)
            first = readout(s, square(RO, 0.05))
            m = readout(s, square(RO, 0.05))
            tau = LENGTH.submit([m]).result()
            for _ in range(rounds):
                SEEN.submit([m]).result()
                wait(d, tau, bounds=BOUNDS)
                drive(d, square(40, 0.1))
                SEEN.submit([first]).result()
                m = readout(r, square(RO, 0.05))

        return two_calls
    if shape == "handed":

        @pulse.kernel
        def handed(q, p, t, rounds: int):
            d = get_drive_line(q)
            r = get_readout_line(q)
            s = get_readout_line(p)
            w = get_readout_line(t)
            m = readout(s, square(RO, 0.05))
            n = readout(w, square(RO - 20, 0.05))
            tau = LENGTH.submit([m]).result()
            for _ in range(rounds):
                SEEN.submit([m]).result()
                wait(d, tau, bounds=BOUNDS)
                drive(d, square(40, 0.1))
                m = n
                n = readout(r, square(RO, 0.05))

        return handed
    if shape == "handed to a later name":

        @pulse.kernel
        def handed_later(q, p, t, rounds: int):
            d = get_drive_line(q)
            r = get_readout_line(q)
            s = get_readout_line(p)
            w = get_readout_line(t)
            m = readout(s, square(RO, 0.05))
            earlier = readout(w, square(RO - 20, 0.05))
            tau = LENGTH.submit([m]).result()
            for _ in range(rounds):
                SEEN.submit([m]).result()
                wait(d, tau, bounds=BOUNDS)
                drive(d, square(40, 0.1))
                m = earlier
                earlier = readout(r, square(RO, 0.05))

        return handed_later
    if shape == "read after the loop":

        @pulse.kernel
        def read_after(q, p, t, rounds: int):
            d = get_drive_line(q)
            r = get_readout_line(q)
            s = get_readout_line(p)
            w = get_readout_line(t)
            m = readout(s, square(RO, 0.05))
            n = readout(w, square(RO - 20, 0.05))
            tau = LENGTH.submit([m]).result()
            for _ in range(rounds):
                SEEN.submit([m]).result()
                wait(d, tau, bounds=BOUNDS)
                drive(d, square(40, 0.1))
                m = n
                n = readout(r, square(RO, 0.05))
            SEEN.submit([m]).result()

        return read_after

    @pulse.kernel
    def exchanged(q, p, t, rounds: int):
        d = get_drive_line(q)
        s = get_readout_line(p)
        w = get_readout_line(t)
        m = readout(s, square(RO, 0.05))
        n = readout(w, square(RO - 20, 0.05))
        tau = LENGTH.submit([m]).result()
        for _ in range(rounds):
            SEEN.submit([m]).result()
            wait(d, tau, bounds=BOUNDS)
            drive(d, square(40, 0.1))
            m, n = n, m

    return exchanged


# A loop that carries a measurement stays one loop, and the rounds ahead of
# it are no more with more rounds (the program is as long at 10, 1000 and
# 100000 trips); but for the exchanged names, they are ahead of it: at 1000
# trips the lines are apart.
for shape in (
    "read",
    "handed",
    "handed to a later name",
    "read after the loop",
    "two calls",
    "exchanged",
):
    kernel = carried(shape)
    sizes = []
    for trips in (10, 1000, 100_000):
        low = lower(kernel, Q[0], Q[1], Q[2], trips, schedule="asap", unroll_threshold=0)
        text = low.mlir()
        sizes.append(len(text.splitlines()))
        print(f"// CASE: stays a loop {shape} trips={trips}")
        if trips == 1000:
            print(f"apart: {apart(low)}")
        print(text)
    print(f"// CASE: stays a loop {shape} sizes")
    print(f"one size: {len(set(sizes)) == 1}")

# CHECK-LABEL: // CASE: stays a loop read trips=10
# CHECK:       scf.for
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: stays a loop read trips=1000
# CHECK:       apart: True
# CHECK:       scf.for
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: stays a loop read trips=100000
# CHECK:       scf.for
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: stays a loop read sizes
# CHECK:       one size: True
# CHECK-LABEL: // CASE: stays a loop handed trips=10
# CHECK:       scf.for
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: stays a loop handed trips=1000
# CHECK:       apart: True
# CHECK:       scf.for
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: stays a loop handed trips=100000
# CHECK:       scf.for
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: stays a loop handed sizes
# CHECK:       one size: True
# CHECK-LABEL: // CASE: stays a loop handed to a later name trips=10
# CHECK:       scf.for
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: stays a loop handed to a later name trips=1000
# CHECK:       apart: True
# CHECK:       scf.for
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: stays a loop handed to a later name trips=100000
# CHECK:       scf.for
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: stays a loop handed to a later name sizes
# CHECK:       one size: True
# CHECK-LABEL: // CASE: stays a loop read after the loop trips=10
# CHECK:       scf.for
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: stays a loop read after the loop trips=1000
# CHECK:       apart: True
# CHECK:       scf.for
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: stays a loop read after the loop trips=100000
# CHECK:       scf.for
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: stays a loop read after the loop sizes
# CHECK:       one size: True
# CHECK-LABEL: // CASE: stays a loop two calls trips=10
# CHECK:       scf.for
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: stays a loop two calls trips=1000
# CHECK:       apart: True
# CHECK:       scf.for
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: stays a loop two calls trips=100000
# CHECK:       scf.for
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: stays a loop two calls sizes
# CHECK:       one size: True
# CHECK-LABEL: // CASE: stays a loop exchanged trips=10
# CHECK:       scf.for
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: stays a loop exchanged trips=1000
# CHECK:       scf.for
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: stays a loop exchanged trips=100000
# CHECK:       scf.for
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: stays a loop exchanged sizes
# CHECK:       one size: True

# Three readout lines are more than the readout lanes: every line waits for
# every run-time wait (all on timeline 0), and the schedule runs the loop's
# first round ahead of it and no more: two requests before the loop (the
# one for the wait's length and that round's).
for policy in ("rcp", "alap_rcp"):
    low = lower(carried("handed"), Q[0], Q[1], Q[2], 1000, schedule=policy, unroll_threshold=0)
    print(f"// CASE: more lines than lanes {policy}")
    print(f"timelines: {sorted(set(timelines(low).values()))}")
    print(low.mlir())

# CHECK-LABEL: // CASE: more lines than lanes rcp
# CHECK:       timelines: [0]
# CHECK-NOT:   scf.for
# CHECK:       classical.submit %
# CHECK-NOT:   scf.for
# CHECK:       classical.submit %
# CHECK-NOT:   classical.submit %
# CHECK:       scf.for
# CHECK-LABEL: // CASE: more lines than lanes alap_rcp
# CHECK:       timelines: [0]
# CHECK-NOT:   scf.for
# CHECK:       classical.submit %
# CHECK-NOT:   scf.for
# CHECK:       classical.submit %
# CHECK-NOT:   classical.submit %
# CHECK:       scf.for


# The inner loop's one round reads m0 from s or from r, but the branch after
# the loops, on the waiting line, ties every line: one timeline, the module
# as it is (three requests in two loops).
@pulse.kernel
def nested_rounds(q, p, t, rounds: int):
    b = get_drive_line(p)
    r = get_readout_line(q)
    s = get_readout_line(p)
    w = get_readout_line(t)
    m0 = readout(s, square(83, 0.05))
    m1 = readout(w, square(23, 0.05))
    tau = LENGTH.submit([m1]).result()
    for _ in range(rounds):
        EITHER.submit([m0, m1]).result()
        for _ in range(1):
            SEEN.submit([m0]).result()
            m1 = readout(s, square(52, 0.05))
        m0 = readout(r, square(90, 0.05))
    wait(b, tau, bounds=BOUNDS)
    if m1:
        drive(b, square(9, 0.1))


rolled, written = both(nested_rounds, 3, schedule="asap")
print("// CASE: rounds ahead not kept")
print(f"apart: {apart(rolled)}")
print(f"events equal: {events(rolled) == events(written)}")
print("// CASE: rounds ahead not kept requests")
print(rolled.mlir())
print("// CASE: rounds ahead not kept loops")
print(rolled.mlir())

# CHECK-LABEL: // CASE: rounds ahead not kept
# CHECK:       apart: False
# CHECK:       events equal: True
# CHECK-LABEL: // CASE: rounds ahead not kept requests
# CHECK-COUNT-3: {{ = classical.submit }}
# CHECK-NOT:   {{ = classical.submit }}
# CHECK-LABEL: // CASE: rounds ahead not kept loops
# CHECK-COUNT-2: scf.for
# CHECK-NOT:   scf.for


# The second request of a round reads a measurement from before the loop:
# with the first round ahead it would go out in bursts over the link's two
# slots. The loop stays as it is: one loop, its lines joined, as long at 40
# trips as at 400.
@pulse.kernel
def free(q, p, t, rounds: int):
    a = get_drive_line(q)
    b = get_drive_line(p)
    c = get_drive_line(t)
    r = get_readout_line(q)
    s = get_readout_line(p)
    n = readout(r, square(62, 0.05))
    tau = LENGTH.submit([n]).result()
    wait(c, tau, bounds=BOUNDS)
    first = readout(s, square(16, 0.05))
    for _ in range(rounds):
        SEEN.submit([n]).result()
        wait(a, tau, bounds=BOUNDS)
        wait(b, tau, bounds=BOUNDS)
        BIT_LAZY.submit([first]).result()
        n = readout(s, square(37, 0.05))
    wait(b, tau, bounds=BOUNDS)


sizes = []
for trips in (40, 400):
    low = lower(
        free,
        Q[0],
        Q[1],
        Q[2],
        trips,
        schedule="asap",
        unroll_threshold=0,
        control_system=two_slots(),
    )
    text = low.mlir()
    sizes.append(len(text.splitlines()))
    print(f"// CASE: reads nothing of its rounds trips={trips}")
    print(f"apart: {apart(low)}")
    print(text)
print("// CASE: reads nothing of its rounds sizes")
print(f"one size: {len(set(sizes)) == 1}")

# CHECK-LABEL: // CASE: reads nothing of its rounds trips=40
# CHECK:       apart: False
# CHECK:       scf.for
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: reads nothing of its rounds trips=400
# CHECK:       apart: False
# CHECK:       scf.for
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: reads nothing of its rounds sizes
# CHECK:       one size: True


# The inner loop's requests read a measurement the outer loop carries and no
# run-time wait is in the inner loop: the outer loop's first round runs
# ahead, and the kept loops (at least two) are scheduled as the loops
# written out, on a link of two slots too.
@pulse.kernel
def nested_free(q, p, t, rounds: int):
    a = get_drive_line(q)
    b = get_drive_line(p)
    c = get_drive_line(t)
    r = get_readout_line(q)
    w = get_readout_line(t)
    m = readout(r, square(28, 0.05))
    tau = TENTH_LAZY.submit([m]).result()
    wait(b, (tau * 400.0 + 20.0) * pulse.ns, bounds=(8 * pulse.ns, 400 * pulse.ns))
    for _ in range(rounds):
        drive(c, square(9, 0.00001))
        for _ in range(4):
            BIT_SOON.submit([m]).result()
            TENTH_OTHER.submit([m]).result()
        m = readout(w, square(85, 0.05))
    wait(a, (tau * 400.0 + 20.0) * pulse.ns, bounds=(8 * pulse.ns, 400 * pulse.ns))
    BIT_NOW.submit([m]).result()


for policy in ("asap", "alap"):
    rolled, written = both(nested_free, 9, schedule=policy, control_system=two_slots())
    print(f"// CASE: no wait holds before {policy}")
    print(f"apart: {apart(rolled)}")
    print(f"timelines equal: {timelines(rolled) == timelines(written)}")
    print(f"calls equal: {calls(rolled) == calls(written)}")
    print(f"durations equal: {rolled.duration == written.duration}")
    print(rolled.mlir())

# CHECK-LABEL: // CASE: no wait holds before asap
# CHECK:       apart: True
# CHECK:       timelines equal: True
# CHECK:       calls equal: True
# CHECK:       durations equal: True
# CHECK:       scf.for
# CHECK:       scf.for
# CHECK-LABEL: // CASE: no wait holds before alap
# CHECK:       apart: True
# CHECK:       timelines equal: True
# CHECK:       calls equal: True
# CHECK:       durations equal: True
# CHECK:       scf.for
# CHECK:       scf.for


# One name is read on w before the loop and on r in it; two others are
# exchanged each round. The loop stays as it is: no later than written out,
# r and w on one timeline (the lines are in the order a, b, r, s, w, x),
# and over the two slots the one request before the loop is the one for
# the wait's length.
@pulse.kernel
def ring(q, p, t, u, rounds: int):
    a = get_drive_line(q)
    b = get_drive_line(p)
    r = get_readout_line(q)
    s = get_readout_line(p)
    w = get_readout_line(t)
    x = get_readout_line(u)
    m0 = readout(x, square(16, 0.05))
    m1 = readout(w, square(52, 0.05))
    m2 = readout(s, square(84, 0.05))
    tau = TENTH_LAZY.submit([m2]).result()
    readout(r, square(85, 0.05))
    wait(b, (tau * 400.0 + 20.0) * pulse.ns, bounds=(8 * pulse.ns, 400 * pulse.ns))
    for _ in range(rounds):
        TENTH_NOW.submit([m1]).result()
        BIT_LAZY.submit([m2]).result()
        drive(a, square(10, tau * 0.0001))
        m0, m2 = m2, m0
        m1 = readout(r, square(47, 0.05))
    BIT_NOW.submit([m0]).result()
    BIT_NOW.submit([m1]).result()
    wait(b, (tau * 400.0 + 20.0) * pulse.ns, bounds=(8 * pulse.ns, 400 * pulse.ns))


for policy in ("asap", "alap"):
    for name, system in (("default", {}), ("two slots", {"control_system": two_slots()})):
        rolled, written = (
            lower(ring, Q[0], Q[1], Q[2], Q[3], 9, schedule=policy, unroll_threshold=u, **system)
            for u in (0, 10**6)
        )
        found = list(timelines(rolled).values())
        print(f"// CASE: beside exchanged names {policy} {name}")
        print(f"no later: {rolled.duration <= written.duration}")
        print(f"r and w joined: {found[2] == found[4]}")
    print(rolled.mlir())

# CHECK-LABEL: // CASE: beside exchanged names asap default
# CHECK:       no later: True
# CHECK:       r and w joined: True
# CHECK-LABEL: // CASE: beside exchanged names asap two slots
# CHECK:       no later: True
# CHECK:       r and w joined: True
# CHECK-NOT:   scf.for
# CHECK:       {{ = classical.submit }}
# CHECK-NOT:   {{ = classical.submit }}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: beside exchanged names alap default
# CHECK:       no later: True
# CHECK:       r and w joined: True
# CHECK-LABEL: // CASE: beside exchanged names alap two slots
# CHECK:       no later: True
# CHECK:       r and w joined: True
# CHECK-NOT:   scf.for
# CHECK:       {{ = classical.submit }}
# CHECK-NOT:   {{ = classical.submit }}
# CHECK:       scf.for


# The first loop's first round runs ahead; the second loop's calls read a
# measurement of w with the carried one, which ties the three lines in
# every round: no round of that loop runs ahead (no call of `either`
# between the two loops), whatever the first loop does.
@pulse.kernel
def two_loops(q, p, t, u, rounds: int):
    d = get_drive_line(q)
    r = get_readout_line(q)
    s = get_readout_line(p)
    w = get_readout_line(t)
    x = get_readout_line(u)
    m = readout(s, square(RO, 0.05))
    kept = readout(w, square(RO - 20, 0.05))
    tau = LENGTH.submit([m]).result()
    for _ in range(rounds):
        SEEN.submit([m]).result()
        wait(d, tau, bounds=BOUNDS)
        drive(d, square(40, 0.1))
        m = readout(r, square(RO, 0.05))
    for _ in range(rounds):
        EITHER.submit([m, kept]).result()
        wait(d, tau, bounds=BOUNDS)
        drive(d, square(40, 0.1))
        m = readout(x, square(RO, 0.05))


rolled, written = (
    lower(two_loops, Q[0], Q[1], Q[2], Q[3], 5, schedule="asap", unroll_threshold=unroll)
    for unroll in (0, 10**6)
)
print("// CASE: tied value beside a loop that runs ahead")
print(f"apart: {apart(rolled)}")
print(f"timelines equal: {timelines(rolled) == timelines(written)}")
print(f"events equal: {events(rolled) == events(written)}")
print(rolled.mlir())
print("// END")

# CHECK-LABEL: // CASE: tied value beside a loop that runs ahead
# CHECK:       apart: True
# CHECK:       timelines equal: True
# CHECK:       events equal: True
# CHECK:       scf.for
# CHECK-NOT:   @either
# CHECK:       scf.for
# CHECK-NOT:   scf.for
# CHECK-LABEL: // END
