# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Native calls release the GIL and are safe to make from several threads.

Four of these tests are at level 0, so that every pull request runs them,
on the free-threaded build too: compiles that run at once, the two caches
that threads share, a kernel's compiled forms and the built targets, and a
dispatcher made while its kernel is first asked for a line.
"""

from __future__ import annotations

import abc
import dataclasses
import sys
import threading
from concurrent.futures import ThreadPoolExecutor

import cudaq_pulse as pulse
import pytest

from tests._handles import Q
from tests.kernel.ir_corpus import active_reset, dd_loop, feedback_in_loop, parametric


def _many_drives(n):
    @pulse.kernel
    def many(q0):
        d = get_drive_line(q0)
        for i in range(n):
            drive(d, square(4 + (i % 7), 0.01 * (i % 5)))

    return many


def _compile(kernel, schedule="alap"):
    return pulse.compile(kernel, schedule=schedule, unroll_threshold=0).lower(Q[0])


@pytest.mark.level0
def test_concurrent_compiles_match_sequential_ones():
    jobs = [(k, s) for k in (dd_loop(8), active_reset, feedback_in_loop) for s in ("asap", "alap")]
    expected = [_compile(k, s).mlir() for k, s in jobs]
    with ThreadPoolExecutor(max_workers=8) as pool:
        got = list(pool.map(lambda job: _compile(*job).mlir(), jobs * 8))
    assert got == expected * 8


def test_concurrent_specializations_of_one_kernel():
    compiled = pulse.compile(parametric)
    q = Q[0]
    values = [(0.1 * i, i % 3 + 1) for i in range(32)]
    expected = [compiled.lower(q, *v).mlir() for v in values]
    with ThreadPoolExecutor(max_workers=8) as pool:
        got = list(pool.map(lambda v: compiled.lower(q, *v).mlir(), values))
    assert got == expected


@pytest.mark.level0
def test_concurrent_first_calls_compile_once():
    kernel = _many_drives(50)
    with ThreadPoolExecutor(max_workers=8) as pool:
        got = list(pool.map(lambda _: kernel.lower(Q[0]), range(64)))
    assert kernel.cache_info().compiled == 1
    assert all(lowered is got[0] for lowered in got)


def test_one_module_used_from_several_threads():
    compiled = _compile(feedback_in_loop)
    module = compiled._module
    events = module.events()
    text = module.print()

    def use(i):
        if i % 3 == 0:
            module.run_passes(["pulse-verify"])
        return module.events(), module.print()

    with ThreadPoolExecutor(max_workers=8) as pool:
        for got_events, got_text in pool.map(use, range(48)):
            assert got_events == events
            assert got_text == text


def test_lowering_runs_while_python_keeps_running():
    module = _compile(_many_drives(400))._module
    inside = threading.Event()  # the worker is in (or just around) the native call
    seen = threading.Event()  # this thread ran while the worker was inside
    done = threading.Event()
    rounds = []

    def lower():
        while not seen.is_set() and len(rounds) < 200:
            inside.set()
            module.run_full_lowering()
            inside.clear()
            rounds.append(None)
        done.set()

    # With a switch interval this long, a thread that holds the GIL keeps it
    # until it blocks or releases it. The worker never blocks, so this thread
    # can run while the worker is inside only if the native call releases
    # the GIL; then it sees `inside` set and the worker stops.
    interval = sys.getswitchinterval()
    sys.setswitchinterval(100.0)
    try:
        worker = threading.Thread(target=lower)
        worker.start()
        while not done.is_set():
            if inside.is_set():
                seen.set()
            done.wait(0.001)
        worker.join()
    finally:
        sys.setswitchinterval(interval)
    assert seen.is_set(), f"no Python ran during {len(rounds)} native lowerings"


def test_finding_a_rejected_value_s_line_raises_nothing_in_another_thread():
    @pulse.kernel
    def zero_sigma(q0):
        drive(get_drive_line(q0), gaussian(40, 0.1, 0.0))

    def host(n):
        return n + 1

    done = threading.Event()
    caught = []

    def other():
        while not done.is_set():
            try:
                host(1)
            except BaseException as error:
                caught.append(error)
                return

    interval = sys.getswitchinterval()
    sys.setswitchinterval(1e-5)
    thread = threading.Thread(target=other)
    thread.start()
    try:
        for _ in range(20):
            with pytest.raises(pulse.CompilationError):
                pulse.compile(zero_sigma).lower(Q[0])
    finally:
        done.set()
        thread.join()
        sys.setswitchinterval(interval)
    assert caught == []


def _together(n, work):
    """Run *work(i)* on *n* threads released at once; return the results."""
    barrier = threading.Barrier(n)

    def run(i):
        barrier.wait()
        return work(i)

    with ThreadPoolExecutor(n) as pool:
        return list(pool.map(run, range(n)))


def _stepped_tables(monkeypatch, step):
    """Make every read and store of a quantum system's frequency tables
    (``QuantumSystem._tables``) in ``_frequency_tables`` go through *step*:
    ``step(system, event, tables, count)``, where *event* is "read",
    "storing" or "stored" and *count* the count of carriers that call asks
    for, returns the tables a read gives."""
    from cudaq_pulse._device import QuantumSystem

    code = QuantumSystem._frequency_tables.__code__

    def read(system):
        tables = system.__dict__["_tables"]
        # Only the reads _frequency_tables makes: callers read them too.
        caller = sys._getframe(1)
        if caller.f_code is code:
            tables = step(system, "read", tables, caller.f_locals["count"])
        return tables

    def store(system, tables):
        step(system, "storing", tables, tables[0])
        system.__dict__["_tables"] = tables
        step(system, "stored", tables, tables[0])

    monkeypatch.setattr(QuantumSystem, "_tables", property(read, store), raising=False)


def _growth_lock_held():
    """Whether the lock the frequency tables grow under is held: by the
    thread that asks, in a step of its own growth."""
    from cudaq_pulse._device import QuantumSystem

    lock = vars(QuantumSystem._frequency_tables).get("lock")
    return lock is not None and lock.locked()


def _first_needs_of_two_threads(monkeypatch, small, large, held_until, counts=(1, 3)):
    """Run *small()* on a thread and then *large()* on this one, which need
    a quantum system's frequency tables for *counts* carriers, stepped as two
    threads can run: the small one reads the tables (too small) in its call
    for counts[0] carriers and stops there; it goes on when the large one, in
    its call for counts[1], reaches *held_until* ("its store": has kept its
    tables; "its second read": reads them a second time with no store
    between), and the large one goes on when the small one returns, or at
    once if the large one holds the lock the tables grow under (the small
    one then waits for it). Both stops must be reached: a stepping that
    never lines up fails. Return both results."""
    small_thread = []
    read_none, go_on, small_done = threading.Event(), threading.Event(), threading.Event()
    reads_since_store = [0]
    waits = []

    def step(system, event, tables, count):
        me = threading.current_thread()
        if me in small_thread:
            if event == "read" and count == counts[0] and not read_none.is_set():
                read_none.set()
                waits.append(("the small thread went on", go_on.wait(10)))
        elif count != counts[1] or event == "storing":
            pass
        else:
            reads_since_store[0] = -1 if event == "stored" else reads_since_store[0] + 1
            held = event == "stored" if held_until == "its store" else reads_since_store[0] == 2
            if held and not go_on.is_set():
                go_on.set()
                if not _growth_lock_held():
                    waits.append(("the small thread returned", small_done.wait(10)))
                    if event == "read":
                        tables = system.__dict__["_tables"]
        return tables

    _stepped_tables(monkeypatch, step)
    got = []

    def run_small():
        try:
            got.append(small())
        except Exception as error:
            got.append(error)
        finally:
            small_done.set()

    thread = threading.Thread(target=run_small)
    small_thread.append(thread)
    thread.start()
    try:
        assert read_none.wait(10)
        large_got = large()
    finally:
        lined_up = go_on.is_set()
        go_on.set()
        thread.join(10)
    assert lined_up, f"the large thread never reached {held_until}"
    assert all(done for _, done in waits), waits
    return got[0], large_got


@pytest.mark.parametrize("held_until", ["its store", "its second read"])
def test_a_thread_that_needs_more_carriers_gets_tables_for_them(monkeypatch, held_until):
    from tests._handles import ladder_target

    qpu = ladder_target(4, clock_ghz=2.0)
    if held_until == "its second read":
        # The large tables are there before both threads look.
        made = qpu._frequency_tables(3)
        tables = qpu.__dict__["_tables"]
        qpu.__dict__["_tables"] = (-1, None, None)

        def large():
            # A second thread made them after the small one read none.
            qpu.__dict__["_tables"] = tables
            return qpu._frequency_tables(3)

        assert len(made[1]) >= 3
    else:

        def large():
            return qpu._frequency_tables(3)

    small, large_got = _first_needs_of_two_threads(
        monkeypatch, lambda: qpu._frequency_tables(1), large, held_until
    )
    assert len(small[1]) >= 1 and len(small[2]) >= 1
    assert len(large_got[1]) >= 3 and len(large_got[2]) >= 3, (
        f"asked for 3 carriers, got a table of {len(large_got[1])}"
    )
    assert len(qpu._frequency_tables(3)[1]) >= 3


def test_the_tables_kept_only_grow(monkeypatch):
    # A thread stopped after it last looked at the tables, before it keeps
    # its own for one carrier: another thread that needs three either waits
    # for it or keeps its tables after it, never before.
    from tests._handles import ladder_target

    qpu = ladder_target(4, clock_ghz=2.0)
    small_thread, got = [], {}
    stopped, go_on = threading.Event(), threading.Event()
    reads = [0]

    waits = []

    def step(system, event, tables, count):
        if threading.current_thread() in small_thread and count == 1 and not stopped.is_set():
            reads[0] += event == "read"
            if reads[0] == 2 or event == "storing":
                stopped.set()
                waits.append(go_on.wait(10))
        return tables

    _stepped_tables(monkeypatch, step)

    def need(count):
        got[count] = qpu._frequency_tables(count)

    small = threading.Thread(target=need, args=(1,))
    small_thread.append(small)
    small.start()
    assert stopped.wait(10)
    large = threading.Thread(target=need, args=(3,))
    large.start()
    large.join(0.2)
    go_on.set()
    small.join(10)
    large.join(10)
    assert waits == [True]
    assert len(got[1][1]) >= 1 and len(got[3][1]) >= 3
    assert qpu.__dict__["_tables"][0] >= 3
    # Growing adds no attribute to the system: reads of its attributes stay
    # as fast as those of a system whose tables never grew.
    assert vars(qpu).keys() == vars(ladder_target(4, clock_ghz=2.0)).keys()


def test_first_lowerings_at_once_on_qudits_whose_carriers_differ(monkeypatch):
    from tests._handles import ladder_target

    def body(q: pulse.Qudit):
        d = get_drive_line(q)
        drive(d, square(16, 0.1))

    def lowered(qpu, compiled, qudit):
        return compiled.lower(qpu.qudits[qudit]).mlir()

    def target():
        # Controllers of two timesteps: a lowering needs the tables for
        # carriers 0 to the qudit's own.
        system = pulse.ControlSystem(
            controllers=[
                pulse.Controller(
                    drive_lines=[2 * k, 2 * k + 1],
                    readout_lines=[2 * k, 2 * k + 1],
                    clock_ghz=clock,
                    alignment_tolerance_cycles=1,
                )
                for k, clock in enumerate((1.0, 0.5))
            ]
        )
        return ladder_target(4, control_system=system, clock_ghz=2.0)

    alone = target()
    expected = [
        lowered(alone, pulse.compile(pulse.kernel(body), schedule="asap", quantum_system=alone), q)
        for q in (0, 2)
    ]
    qpu = target()
    # A kernel and a compiled kernel per thread: the two lowerings share
    # nothing but the quantum system.
    near, far = (
        pulse.compile(pulse.kernel(body), schedule="asap", quantum_system=qpu) for _ in range(2)
    )
    got = _first_needs_of_two_threads(
        monkeypatch, lambda: lowered(qpu, near, 0), lambda: lowered(qpu, far, 2), "its store"
    )
    assert list(got) == expected


def test_first_needs_at_once_of_new_quantum_systems_frequency_tables():
    from tests._handles import ladder_target

    def work(qpu, count):
        tables = qpu._frequency_tables(count)
        return min(len(tables[1]), len(tables[2])) >= count

    for _ in range(200):
        qpu = ladder_target(8, clock_ghz=2.0)
        assert _together(4, lambda i, qpu=qpu: work(qpu, (1, 3, 2, 8)[i])) == [True] * 4


def test_threads_that_need_the_same_carriers_at_once_grow_the_tables_once(monkeypatch):
    # The first thread stops at its store; the second, which needs the same
    # carriers, waits for it and then returns the tables it kept.
    from tests._handles import ladder_target

    qpu = ladder_target(4, clock_ghz=2.0)
    first, stores, waits, got = [], [], [], {}
    stopped, go_on = threading.Event(), threading.Event()

    def step(system, event, tables, count):
        if event == "storing":
            stores.append(tables)
            if threading.current_thread() in first and not stopped.is_set():
                stopped.set()
                waits.append(go_on.wait(10))
        return tables

    _stepped_tables(monkeypatch, step)

    def need(name):
        got[name] = qpu._frequency_tables(3)

    threads = {name: threading.Thread(target=need, args=(name,)) for name in ("first", "second")}
    first.append(threads["first"])
    threads["first"].start()
    assert stopped.wait(10)
    threads["second"].start()
    threads["second"].join(0.2)
    go_on.set()
    for thread in threads.values():
        thread.join(10)
    assert waits == [True]
    assert len(stores) == 1
    assert got["first"] is got["second"] is qpu.__dict__["_tables"]


def test_the_tables_kept_for_a_system_without_a_carrier_only_grow():
    # Carrier 1 is missing: the tables end at the last carrier asked for
    # and count carrier 0 alone, so every later need of two carriers or
    # more grows them again. A need of fewer carriers keeps the longer ones.
    from cudaq_pulse.quantum_systems import PhysicalQudit

    hz = {i: 5.0e9 + 1.0e8 * i for i in (0, 2, 3, 4)}
    qpu = pulse.quantum_system(
        name="without carrier 1",
        qudits={i: PhysicalQudit(i, f, 50.0, 30.0, anharmonicity_hz=-300e6) for i, f in hz.items()},
        clock_ghz=2.0,
    )
    lengths = []
    for count in (4, 2, 3, 1, 5, 2):
        tables = qpu._frequency_tables(count)
        assert tables is qpu.__dict__["_tables"]
        assert tables[0] == 1
        assert list(tables[1]) == [hz.get(i, 0.0) for i in range(len(tables[1]))]
        assert len(tables[1]) >= min(count, 5)
        lengths.append(len(tables[1]))
    assert lengths == [4, 4, 4, 4, 5, 5]


def _lacking_carrier_1(n):
    """A quantum system of qudits 0 and 2 to *n* - 1: carrier 1 is missing."""
    from cudaq_pulse.quantum_systems import PhysicalQudit

    return pulse.quantum_system(
        name=f"without carrier 1:{n}",
        qudits={
            i: PhysicalQudit(i, 5.0e9 + 1.0e8 * i, 50.0, 30.0, anharmonicity_hz=-300e6)
            for i in range(n)
            if i != 1
        },
        clock_ghz=2.0,
    )


def test_threads_that_grow_the_tables_of_a_system_without_a_carrier_keep_the_larger(
    monkeypatch,
):
    # A thread that needs three carriers stops where it has found the tables
    # too small (its second read); another, which needs five, then keeps its
    # tables, or waits for the first if it holds the lock. The first never
    # keeps its smaller tables over the larger ones.
    qpu = _lacking_carrier_1(6)
    small_thread, stores, waits, got = [], [], [], {}
    stopped, go_on = threading.Event(), threading.Event()
    reads = [0]

    def step(system, event, tables, count):
        if event == "storing":
            stores.append(len(tables[1]))
        elif threading.current_thread() in small_thread and not stopped.is_set():
            reads[0] += 1
            if reads[0] == 2:
                stopped.set()
                waits.append(go_on.wait(10))
        return tables

    _stepped_tables(monkeypatch, step)

    def need(count):
        got[count] = qpu._frequency_tables(count)

    small = threading.Thread(target=need, args=(3,))
    small_thread.append(small)
    large = threading.Thread(target=need, args=(5,))
    small.start()
    try:
        assert stopped.wait(10)
        large.start()
        large.join(0.2 if _growth_lock_held() else 10)
    finally:
        go_on.set()
        small.join(10)
        large.join(10)
    assert waits == [True]
    assert stores == sorted(stores) and stores[-1] == 5, stores
    assert len(got[3][1]) >= 3 and len(got[5][1]) == 5
    assert qpu.__dict__["_tables"] is got[5]


def _same_tables(tables, alone):
    return tables[0] == alone[0] and all(list(tables[i]) == list(alone[i]) for i in (1, 2))


def _timed_out(*_):
    raise TimeoutError


def _grown_in_a_child(systems, count, alone, also=lambda: True):
    """Fork; the child grows the frequency tables of *systems* for *count*
    carriers, with five seconds to do it. How it went: "right" (the tables
    made alone, *alone*, and *also()* true), "wrong", "hung" or "raised"."""
    import os
    import signal
    import warnings

    with warnings.catch_warnings():
        # Forking a process with threads: the child below runs Python only.
        warnings.simplefilter("ignore", DeprecationWarning)
        pid = os.fork()
    if pid == 0:
        code = 4
        try:
            signal.signal(signal.SIGALRM, _timed_out)
            signal.alarm(5)
            grown = [qpu._frequency_tables(count) for qpu in systems]
            signal.alarm(0)
            right = all(_same_tables(tables, alone) for tables in grown) and also()
            code = 0 if right else 2
        except TimeoutError:
            code = 3
        finally:
            os._exit(code)
    _, status = os.waitpid(pid, 0)
    return {0: "right", 2: "wrong", 3: "hung", 4: "raised"}.get(
        os.waitstatus_to_exitcode(status), "other"
    )


# A process forked while a thread grows a quantum system's frequency tables,
# and holds the lock they grow under, has no such thread: its own growths,
# of that system's tables and of another's, must neither wait for it nor
# give other tables than those made alone.
@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="forks a process with threads")
def test_a_child_forked_while_a_thread_grows_tables_grows_its_own(monkeypatch):
    from tests._handles import ladder_target

    alone = ladder_target(4, clock_ghz=2.0)._frequency_tables(3)
    qpu, other = ladder_target(4, clock_ghz=2.0), ladder_target(4, clock_ghz=2.0)
    grower, got, waits = [], [], []
    stopped, go_on = threading.Event(), threading.Event()

    def step(system, event, tables, count):
        # The grower stops at its store, after it made its tables.
        if event == "storing" and threading.current_thread() in grower and not stopped.is_set():
            stopped.set()
            waits.append(go_on.wait(10))
        return tables

    _stepped_tables(monkeypatch, step)
    thread = threading.Thread(target=lambda: got.append(qpu._frequency_tables(3)))
    grower.append(thread)
    thread.start()
    try:
        assert stopped.wait(10)
        child = _grown_in_a_child([qpu, other], 3, alone)
    finally:
        go_on.set()
        thread.join(10)
    assert child == "right"
    assert waits == [True]
    assert _same_tables(got[0], alone)


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="forks a process with threads")
def test_children_forked_while_a_thread_keeps_growing_tables_grow_their_own():
    from tests._handles import ladder_target

    alone = ladder_target(4, clock_ghz=2.0)._frequency_tables(3)
    systems = [ladder_target(4, clock_ghz=2.0) for _ in range(200)]
    fresh = [ladder_target(4, clock_ghz=2.0) for _ in range(20)]
    done = threading.Event()

    def grow():
        # The same systems over again, their tables dropped each time.
        while not done.is_set():
            for qpu in systems:
                qpu._tables = (-1, None, None)
                qpu._frequency_tables(3)

    thread = threading.Thread(target=grow)
    thread.start()
    children = []
    try:
        for qpu in fresh:
            children.append(_grown_in_a_child([qpu], 3, alone))
            if children[-1] != "right":
                break
    finally:
        done.set()
        thread.join(10)
    assert children == ["right"] * len(fresh)


# Two threads at the first growth in a process: the first is stopped as it
# registers what a forked child does, the second makes and keeps the lock
# and grows tables under it, stopped at its store. A child forked then drops
# the held lock, and the first thread, when it goes on, takes the lock the
# second one holds: it waits for it.
@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="forks a process with threads")
def test_threads_at_the_first_growth_in_a_process_take_one_lock_a_child_drops(monkeypatch):
    import os

    from cudaq_pulse._device import QuantumSystem

    from tests._handles import ladder_target

    alone = ladder_target(4, clock_ghz=2.0)._frequency_tables(3)
    systems = [ladder_target(4, clock_ghz=2.0) for _ in range(3)]
    # The first growth in a process: no lock on the method (what earlier
    # growths registered for a fork drops a lock only, and there is none).
    monkeypatch.setattr(QuantumSystem._frequency_tables, "__dict__", {})
    register = os.register_at_fork
    a, b, waits, got, registrations = [], [], [], {}, []
    a_stopped, a_go_on, b_stopped, b_go_on = (threading.Event() for _ in range(4))

    def registered(**handlers):
        registrations.append(threading.current_thread())
        if threading.current_thread() in a and not a_stopped.is_set():
            a_stopped.set()
            waits.append(a_go_on.wait(10))
        return register(**handlers)

    def step(system, event, tables, count):
        if event == "storing" and threading.current_thread() in b and not b_stopped.is_set():
            b_stopped.set()
            waits.append(b_go_on.wait(10))
        return tables

    monkeypatch.setattr(os, "register_at_fork", registered)
    _stepped_tables(monkeypatch, step)

    def need(name, qpu):
        got[name] = qpu._frequency_tables(3)

    a.append(threading.Thread(target=need, args=("a", systems[0])))
    b.append(threading.Thread(target=need, args=("b", systems[1])))
    try:
        a[0].start()
        assert a_stopped.wait(10)
        b[0].start()
        assert b_stopped.wait(10)
        child = _grown_in_a_child([systems[2]], 3, alone)
        a_go_on.set()
        a[0].join(0.2)
        a_waited = a[0].is_alive()
    finally:
        a_go_on.set()
        b_go_on.set()
        a[0].join(10)
        b[0].join(10)
    assert child == "right"
    assert a_waited, "the first thread did not wait for the lock the second one held"
    assert waits == [True, True]
    assert _same_tables(got["a"], alone) and _same_tables(got["b"], alone)
    # Each thread registered once; a later growth registers nothing more.
    assert _same_tables(ladder_target(4, clock_ghz=2.0)._frequency_tables(3), alone)
    assert registrations == [a[0], b[0]]


# What a forked child does drops the lock alone, of what is in the method's
# place then: a mock or a wrapper put there keeps the rest of its attributes
# in the child, and one put there after the first growth, which copied the
# held lock among them, does not make the child wait for it.
@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="forks a process with threads")
def test_a_child_forked_grows_through_a_mock_in_the_methods_place():
    from unittest import mock

    from cudaq_pulse._device import QuantumSystem

    from tests._handles import ladder_target

    alone = ladder_target(4, clock_ghz=2.0)._frequency_tables(3)
    original = QuantumSystem._frequency_tables
    with mock.patch.object(
        QuantumSystem, "_frequency_tables", autospec=True, side_effect=original
    ) as patched:
        # The first growth through the mock, which has no lock yet.
        ladder_target(4, clock_ghz=2.0)._frequency_tables(3)
        child = _grown_in_a_child([ladder_target(4, clock_ghz=2.0)], 3, alone)
        assert patched.call_count == 1
    assert child == "right"


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="forks a process with threads")
@pytest.mark.parametrize("installed", ["before the first growth", "after it"])
def test_a_child_forked_grows_through_a_wrapper_in_the_methods_place(monkeypatch, installed):
    import functools

    from cudaq_pulse._device import QuantumSystem

    from tests._handles import ladder_target

    alone = ladder_target(4, clock_ghz=2.0)._frequency_tables(3)
    original = QuantumSystem._frequency_tables
    # The first growth in a process: no lock on the method yet.
    monkeypatch.setattr(original, "__dict__", {})

    def wrap():
        @functools.wraps(original)
        def wrapper(self, count):
            return original(self, count)

        monkeypatch.setattr(QuantumSystem, "_frequency_tables", wrapper)
        return wrapper

    if installed == "after it":
        ladder_target(4, clock_ghz=2.0)._frequency_tables(3)
        wrapper = wrap()
        assert vars(wrapper)["lock"] is vars(original)["lock"]
    else:
        wrapper = wrap()
        ladder_target(4, clock_ghz=2.0)._frequency_tables(3)
    # A thread grows tables through the wrapper and stops at its store,
    # holding the lock.
    qpu = ladder_target(4, clock_ghz=2.0)
    grower, got, waits = [], [], []
    stopped, go_on = threading.Event(), threading.Event()

    def step(system, event, tables, count):
        if event == "storing" and threading.current_thread() in grower and not stopped.is_set():
            stopped.set()
            waits.append(go_on.wait(10))
        return tables

    _stepped_tables(monkeypatch, step)
    thread = threading.Thread(target=lambda: got.append(qpu._frequency_tables(3)))
    grower.append(thread)
    thread.start()
    try:
        assert stopped.wait(10)
        child = _grown_in_a_child(
            [qpu, ladder_target(4, clock_ghz=2.0)],
            3,
            alone,
            also=lambda: QuantumSystem._frequency_tables.__wrapped__ is original,
        )
    finally:
        go_on.set()
        thread.join(10)
    assert child == "right"
    assert waits == [True]
    assert _same_tables(got[0], alone)
    assert QuantumSystem._frequency_tables is wrapper


# Bytecodes of a call that finds the tables large enough: the same as
# without the lock, on a system with every carrier and on one that lacks
# carrier 1 (the call asks for more carriers than it has from 0 on).
_CALL_ON_LARGE_ENOUGH_TABLES = {
    (3, 12): (26, 84),
    (3, 13): (25, 82),
    (3, 14): (26, 85),
    (3, 15): (26, 85),
}


@pytest.mark.skipif(
    sys.version_info[:2] not in _CALL_ON_LARGE_ENOUGH_TABLES,
    reason="counted on CPython 3.12 to 3.15",
)
def test_a_call_on_tables_large_enough_runs_what_it_ran_without_the_lock():
    from tests._handles import ladder_target
    from tests._work import bytecodes

    every, lacking = ladder_target(8, clock_ghz=2.0), _lacking_carrier_1(8)
    every._frequency_tables(8)
    lacking._frequency_tables(8)
    assert lacking.__dict__["_tables"][0] == 1
    counted = (
        bytecodes(lambda: every._frequency_tables(8)),
        bytecodes(lambda: lacking._frequency_tables(8)),
    )
    assert counted == _CALL_ON_LARGE_ENOUGH_TABLES[sys.version_info[:2]]


# Bytecodes one growth of the frequency tables runs per 16 carriers more, on
# a quantum system whose even qudits give a readout: the work of the loops
# over the carriers, which the lock the tables grow under leaves as it was.
_GROWTH_PER_16_CARRIERS = {(3, 12): 328, (3, 13): 288, (3, 14): 304, (3, 15): 304}


@pytest.mark.skipif(
    sys.version_info[:2] not in _GROWTH_PER_16_CARRIERS, reason="counted on CPython 3.12 to 3.15"
)
def test_a_growth_of_the_tables_costs_per_carrier_what_its_loops_do():
    from cudaq_pulse._device import QuantumSystem
    from cudaq_pulse.quantum_systems import DispersiveReadout, PhysicalQudit

    from tests._work import bytecodes

    def growth(n):
        qpu = pulse.quantum_system(
            name=f"readouts on even qudits:{n}",
            qudits={
                i: PhysicalQudit(
                    i,
                    5.0e9 + 1.0e8 * i,
                    50.0,
                    30.0,
                    anharmonicity_hz=-300e6,
                    **(
                        {"readout": DispersiveReadout(frequency_hz=7.0e9 + 1.0e7 * i)}
                        if i % 2 == 0
                        else {}
                    ),
                )
                for i in range(n)
            },
            clock_ghz=2.0,
        )

        def grow():
            qpu._tables = (-1, None, None)
            qpu._frequency_tables(n)

        return bytecodes(grow)

    assert growth(20) - growth(4) == _GROWTH_PER_16_CARRIERS[sys.version_info[:2]]
    # CPython 3.13 and later load or store two locals in one instruction
    # only when both have one of the first 16 slots: the names of the loops
    # keep theirs.
    names = QuantumSystem._frequency_tables.__code__.co_varnames
    loops = (
        "carrier",
        "carriers",
        "frequencies",
        "frequency",
        "qudits",
        "readouts",
        "size",
        "table",
    )
    assert max(map(names.index, loops)) < 16


@pytest.mark.level0
def test_concurrent_first_loads_build_each_target_and_calibration_once(monkeypatch):
    from cudaq_pulse.quantum_systems import calibration, transmon

    monkeypatch.setattr(transmon, "_BUILT", {})
    monkeypatch.setattr(calibration, "_LOADED", {})
    loads = []
    load = calibration.Calibration.load
    monkeypatch.setattr(
        calibration.Calibration,
        "load",
        staticmethod(lambda *a, **k: loads.append(a) or load(*a, **k)),
    )
    indexed = calibration._indexed

    def counted(*a):
        found = indexed(*a)
        if found is not None:
            loads.append(a)
        return found

    monkeypatch.setattr(calibration, "_indexed", counted)
    targets = _together(16, lambda i: transmon._described_surface17())
    assert len(loads) == 1
    assert all(t is targets[0] for t in targets)


def test_registering_targets_while_others_resolve(monkeypatch):
    from cudaq_pulse.quantum_systems import _registry

    monkeypatch.setattr(_registry, "_factories", dict(_registry._registry()))
    monkeypatch.setattr(_registry, "_resolved", {})

    def work(i):
        for round in range(200):
            if i % 2:
                _registry.register_quantum_system(f"stress_{i}_{round}", lambda arg: None)
            else:
                assert "transmon_lattice" in pulse.systems.available_quantum_systems()
                assert _registry.make_quantum_system("transmon_lattice:2").qudit_count == 2

    _together(8, work)
    names = pulse.systems.available_quantum_systems()
    assert all(f"stress_{i}_{r}" in names for i in (1, 3, 5, 7) for r in range(200))


def _two_timesteps():
    """Four qudits: the lines of the first two move in timesteps of 2
    cycles, those of the last two in timesteps of 4."""
    from tests._handles import ladder_target

    system = pulse.ControlSystem(
        controllers=[
            pulse.Controller(
                drive_lines=[2 * k, 2 * k + 1],
                readout_lines=[2 * k, 2 * k + 1],
                clock_ghz=clock,
                alignment_tolerance_cycles=1,
            )
            for k, clock in enumerate((1.0, 0.5))
        ]
    )
    return ladder_target(4, control_system=system, clock_ghz=2.0)


# Its trace asks for the timestep of the line of the qudit a call binds.
def _rounded(q: pulse.Qudit):
    line = get_drive_line(q)
    drive(line, square(pulse.round_duration(line, 13), 0.1))


@pulse.kernel
def _rounded_by_name(q: pulse.Qudit):
    line = get_drive_line(q)
    drive(line, square(pulse.round_duration(line, 13), 0.1))


# 13 cycles are 14 on a line of qudit 0 and 16 on a line of qudit 2.
_ROUNDED = {0: [(0, 0, 14)], 2: [(2, 0, 16)]}


def _drives(compiled, qpu, order):
    return {
        q: [
            (e.qudit, e.start, e.duration_cycles)
            for e in compiled.lower(qpu.qudits[q]).schedule
            if e.kind == "drive"
        ]
        for q in order
    }


def _filled(qudit, window):
    line = get_drive_line(qudit)
    drive(line, square(4, 0.1))


@pytest.mark.parametrize(
    ("made_by", "order"),
    [
        pytest.param("compile", (2, 0), marks=pytest.mark.level0),
        ("compile", (0, 2)),
        ("pickle", (2, 0)),
        ("kernel with a loop_exit", (2, 0)),
        ("compile with a loop_exit", (2, 0)),
        ("replace_idle", (2, 0)),
    ],
)
def test_a_dispatcher_made_while_its_kernel_first_asks_for_a_line(monkeypatch, made_by, order):
    # From its first question on, a kernel's dispatchers keep a program per
    # distinct lines of its runtime qudits. A thread that makes a dispatcher
    # reads the kernel's dispatcher type and then lists the dispatcher; it
    # is held here between the two while the kernel is first asked, so the
    # kernel does not find its dispatcher, which has the type read before.
    import pickle

    from cudaq_pulse.kernel import _kernel

    qpu = _two_timesteps()
    if made_by == "pickle":
        kernel = _rounded_by_name
    elif made_by == "kernel with a loop_exit":
        kernel = pulse.kernel(_rounded, loop_exit="run_out")
    else:
        kernel = pulse.kernel(_rounded)
    first = pulse.compile(kernel, schedule="asap", quantum_system=qpu)
    sent = pickle.dumps(first) if made_by == "pickle" else None
    fill = pulse.IdleReplacement(pulse.kernel(_filled), threshold=100)
    reading, asked, made = threading.Event(), threading.Event(), []
    init = _kernel._Dispatcher.__init__

    def held(self, *args):
        if threading.current_thread() is maker:
            reading.set()
            assert asked.wait(60)
        init(self, *args)

    def make():
        if made_by == "pickle":
            made.append(pickle.loads(sent))
        elif made_by == "replace_idle":
            made.append(first.replace_idle(fill))
        elif made_by == "compile with a loop_exit":
            # The kernel as one with that loop_exit, made here, asks for
            # itself: right before too.
            made.append(
                pulse.compile(kernel, schedule="asap", quantum_system=qpu, loop_exit="run_out")
            )
        else:
            made.append(pulse.compile(kernel, schedule="asap", quantum_system=qpu))

    monkeypatch.setattr(_kernel._Dispatcher, "__init__", held)
    maker = threading.Thread(target=make)
    maker.start()
    assert reading.wait(60)
    assert _drives(first, qpu, (0,)) == {0: _ROUNDED[0]}
    asked.set()
    maker.join()
    if made_by == "replace_idle":
        # Idle replacement does not take a kernel with runtime qudits yet;
        # its dispatcher is found as any other is.
        with pytest.raises(pulse.UnsupportedError, match="idle replacement"):
            made[0].lower(qpu.qudits[2])
        assert type(made[0]._dispatch) is type(first._dispatch)
        assert made[0]._dispatch in kernel._keyed_by_lines
        return
    # On qudit 0 the 16 cycles of qudit 2's line, with no error, or the 14
    # of qudit 0's refused on qudit 2's line, if one program served both.
    assert _drives(made[0], qpu, order) == _ROUNDED
    assert _drives(first, qpu, order) == _ROUNDED
    if made_by != "compile with a loop_exit":
        assert made[0]._dispatch in kernel._keyed_by_lines


@pytest.mark.parametrize("second_made", ["before the first question", "during it"])
def test_a_call_that_meets_its_kernels_first_question_is_traced_once(monkeypatch, second_made):
    # One thread's trace asks the kernel's first question and is held while
    # the kernel has the dispatchers it looks through. A second compiled
    # kernel meets it there: one made before, whose own first trace is about
    # to ask, or one made at that moment, which the kernel has not seen.
    # Either gets the program of its qudit's lines and traces it once.
    from cudaq_pulse import _placed_lines
    from cudaq_pulse.kernel import _placing

    qpu = _two_timesteps()
    kernel = pulse.kernel(_rounded)
    first = pulse.compile(kernel, schedule="asap", quantum_system=qpu)
    early = second_made == "before the first question"
    second = [pulse.compile(kernel, schedule="asap", quantum_system=qpu)] if early else []
    tracing, copied, waiting, go = (threading.Event() for _ in range(4))
    dispatchers, switching = _placed_lines._dispatchers, _placed_lines._switching
    results, traces = {}, []
    build = _placing.build

    class Copied:
        def __iter__(self):
            found = list(dispatchers)
            if threading.current_thread() is asker:
                copied.set()
                assert go.wait(60)
            return iter(found)

    class Watched:
        def __enter__(self):
            if threading.current_thread() is other:
                waiting.set()
            return switching.__enter__()

        def __exit__(self, *raised):
            return switching.__exit__(*raised)

    def traced(*args, **kwargs):
        traces.append(None)
        if early and threading.current_thread() is other:
            tracing.set()
            assert copied.wait(60)
        return build(*args, **kwargs)

    def ask():
        results["first"] = _drives(first, qpu, (0,))

    def meet():
        if not early:
            second.append(pulse.compile(kernel, schedule="asap", quantum_system=qpu))
        results["second"] = _drives(second[0], qpu, (0,))

    monkeypatch.setattr(_placed_lines, "_dispatchers", Copied())
    monkeypatch.setattr(_placed_lines, "_switching", Watched())
    monkeypatch.setattr(_placing, "build", traced)
    asker, other = threading.Thread(target=ask), threading.Thread(target=meet)
    if early:
        other.start()
        assert tracing.wait(60)
        asker.start()
    else:
        asker.start()
        assert copied.wait(60)
        other.start()
    assert waiting.wait(60)
    go.set()
    asker.join()
    other.join()
    assert results == {"first": {0: _ROUNDED[0]}, "second": {0: _ROUNDED[0]}}
    assert len(traces) == 2
    # Each compiled kernel has traced the program of qudit 0's lines, and
    # traces the one of qudit 2's.
    assert _drives(second[0], qpu, (0, 2)) == _ROUNDED
    assert _drives(first, qpu, (2, 0)) == _ROUNDED
    assert _drives(second[0], qpu, (2, 0)) == _ROUNDED
    assert len(traces) == 4


def test_first_compiles_at_once_of_a_kernel_that_asks_for_a_line():
    qpu = _two_timesteps()
    # The quantum system's frequency tables, made by a first lowering.
    pulse.compile(pulse.kernel(_rounded), quantum_system=qpu).lower(qpu.qudits[3])
    for _ in range(100):
        kernel = pulse.kernel(_rounded)

        def work(i, kernel=kernel):
            compiled = pulse.compile(kernel, schedule="asap", quantum_system=qpu)
            return _drives(compiled, qpu, (0, 2) if i % 2 == 0 else (2, 0))

        assert _together(8, work) == [_ROUNDED] * 8


@pytest.mark.parametrize("loop_exit", [None, "run_out"])
def test_what_a_kernel_gets_after_it_is_made_adds_no_attribute(loop_exit):
    # Other threads may load a kernel's attributes, or its dispatcher's,
    # while it is first asked for a line (the test above) or first compiled
    # with another loop_exit=. On free-threaded CPython 3.14 an attribute
    # added then, not replaced, moves the others out of the object's inline
    # values, and a method-form load (``kernel._dispatcher_type(...)``)
    # running meanwhile may find none of them: an AttributeError, rarely.
    # Every attribute set later is one the object has from the start.
    qpu = _two_timesteps()
    if loop_exit is None:
        kernel = pulse.kernel(_rounded)
    else:
        kernel = pulse.kernel(_rounded, loop_exit=loop_exit)
    own = kernel._dispatch
    held, own_held = set(vars(kernel)), set(vars(own))
    assert kernel._keyed_by_lines is None
    compiled = pulse.compile(kernel, schedule="asap", quantum_system=qpu)
    assert _drives(compiled, qpu, (2, 0)) == _ROUNDED
    assert _drives(kernel, qpu, (0, 2)) == _ROUNDED
    other = "host" if loop_exit == "run_out" else "run_out"
    twin = pulse.compile(kernel, schedule="asap", quantum_system=qpu, loop_exit=other).kernel
    assert _drives(twin, qpu, (2, 0)) == _ROUNDED
    assert kernel._keyed_by_lines is not None and kernel._loop_exit_twins
    assert own._tables and own._twins is kernel._loop_exit_twins
    assert (set(vars(kernel)), set(vars(own))) == (held, own_held)
    # cache_clear() still clears the twins' specializations.
    kernel.cache_clear()
    assert len(twin._dispatch._entries) == 0


def test_one_thread_makes_every_dispatcher_of_a_kernel_that_asks_with_its_lines(monkeypatch):
    # What finds a dispatcher made while its kernel was first asked is
    # never run by a program with one thread, whichever way and whenever
    # its dispatchers are made.
    import pickle

    from cudaq_pulse import _placed_lines

    walks, copies = [], []
    late, dispatchers = _placed_lines._late, _placed_lines._dispatchers

    class Counted:
        def __iter__(self):
            copies.append(None)
            return iter(list(dispatchers))

    monkeypatch.setattr(_placed_lines, "_late", lambda kernel: walks.append(kernel) or late(kernel))
    monkeypatch.setattr(_placed_lines, "_dispatchers", Counted())
    qpu = _two_timesteps()
    with_loop_exit = []
    for kernel, also_before in (
        (pulse.kernel(_rounded), True),
        (pulse.kernel(_rounded), False),
        (pulse.kernel(_rounded, loop_exit="run_out"), True),
    ):
        made = [pulse.compile(kernel, schedule="asap", quantum_system=qpu), kernel]
        # Idle replacement does not take such a kernel yet; its dispatcher
        # is one of the kernel's all the same.
        idled = made[0].replace_idle(pulse.IdleReplacement(pulse.kernel(_filled), threshold=100))
        if also_before:
            made.append(
                pulse.compile(kernel, schedule="asap", quantum_system=qpu, loop_exit="run_out")
            )
        assert _drives(kernel, qpu, (2, 0)) == _ROUNDED
        assert type(idled._dispatch) is type(made[0]._dispatch) is _placed_lines._ByLines
        made += [
            pulse.compile(kernel, schedule="asap", quantum_system=qpu),
            pulse.compile(kernel, schedule="alap", quantum_system=qpu, loop_exit="run_out"),
        ]
        with_loop_exit.append(made[-1].kernel)
        asked = type(kernel), kernel._keyed_by_lines
        for compiled in made:
            for order in ((0, 2), (2, 0), (0, 2)):
                assert _drives(compiled, qpu, order) == _ROUNDED
        assert asked == (type(kernel), kernel._keyed_by_lines)
    # Each kernel looked through the dispatchers once, at its first
    # question: the three, and each plain one as a kernel with a loop_exit,
    # made before its first question or after it.
    assert len(copies) == 5
    assert len({type(kernel) for kernel in with_loop_exit}) == 1
    by_name = pulse.compile(_rounded_by_name, schedule="asap", quantum_system=qpu)
    sent = pickle.dumps(by_name)
    for compiled in (pickle.loads(sent), by_name, pickle.loads(sent)):
        assert _drives(compiled, qpu, (2, 0)) == _ROUNDED
    assert walks == []


class _Mine(pulse.Kernel):
    """A kernel class of a user's own."""


@_Mine
def _mine_by_name(q: pulse.Qudit):
    line = get_drive_line(q)
    drive(line, square(pulse.round_duration(line, 13), 0.1))


@pulse.kernel(loop_exit="run_out")
def _leaving_by_name(q: pulse.Qudit):
    line = get_drive_line(q)
    drive(line, square(pulse.round_duration(line, 13), 0.1))


@pulse.kernel
def _twinned_by_name(q: pulse.Qudit):
    line = get_drive_line(q)
    drive(line, square(pulse.round_duration(line, 13), 0.1))


def test_a_kernel_that_asks_keeps_the_name_of_its_class():
    # From its first question on, a kernel that is not a plain one has a
    # class of its kind, made of its own: it prints as its own class, is an
    # instance of it, copies and (where its name finds it) pickles as before.
    import copy
    import pickle

    from cudaq_pulse.kernel._loop_exit import _LoopExitKernel

    class Local(pulse.Kernel):
        """Its qualified name is not its name."""

    qpu = _two_timesteps()
    twin = pulse.compile(_twinned_by_name, quantum_system=qpu, loop_exit="run_out").kernel
    for kernel, own, named in (
        (_mine_by_name, _Mine, True),
        (_Mine(_rounded), _Mine, False),
        (Local(_rounded), Local, False),
        (_leaving_by_name, _LoopExitKernel, True),
        (pulse.kernel(_rounded, loop_exit="run_out"), _LoopExitKernel, False),
        (twin, _LoopExitKernel, True),
    ):
        was = repr(kernel)
        assert type(kernel) is own
        assert _drives(kernel, qpu, (2, 0)) == _ROUNDED
        made = type(kernel)
        assert issubclass(made, own) and isinstance(kernel, own)
        names = ("__module__", "__qualname__", "__name__")
        assert [getattr(made, name) for name in names] == [getattr(own, name) for name in names]
        assert repr(made) == repr(own) and repr(kernel) == was
        assert copy.copy(kernel) is kernel and copy.deepcopy(kernel) is kernel
        again = pulse.compile(kernel, schedule="asap", quantum_system=qpu)
        assert _drives(copy.deepcopy(again), qpu, (2, 0)) == _ROUNDED
        if named:
            assert pickle.loads(pickle.dumps(kernel)) is kernel
            back = pickle.loads(pickle.dumps(again))
            assert back.kernel is kernel
            assert _drives(back, qpu, (0, 2)) == _ROUNDED


# Kernel classes of a user's own, each with what a class may run or keep
# when it is made: what each made or ran is in _HOOKED, by name in _BY_NAME.
_HOOKED: list[type] = []
_BY_NAME: dict[str, type] = {}


class _Tagged(pulse.Kernel):
    """Takes a class keyword, and keeps its subclasses by name."""

    def __init_subclass__(cls, *, tag, **kwargs):
        super().__init_subclass__(**kwargs)
        cls.tag = tag
        _HOOKED.append(cls)
        _BY_NAME[f"{cls.__module__}.{cls.__qualname__}"] = cls


class _TaggedOne(_Tagged, tag="one"):
    """A kind of _Tagged."""

    def called(self):
        return f"{self.tag} {self.__name__}"


class _Flavored(type):
    def __new__(mcls, name, bases, namespace, *, flavor, **kwargs):
        made = super().__new__(mcls, name, bases, namespace, **kwargs)
        made.flavor = flavor
        _HOOKED.append(made)
        return made


class _Spiced(pulse.Kernel, metaclass=_Flavored, flavor="salt"):
    """A metaclass of its own, which takes a class keyword."""

    def __repr__(self):
        return f"{self.flavor} {super().__repr__()}"


class _Shaped(pulse.Kernel, abc.ABC):
    @abc.abstractmethod
    def unit(self): ...


class _InCycles(_Shaped):
    """An abstract base's kind."""

    def unit(self):
        return "cycles"


class _Generic[**P](pulse.Kernel[P]):
    """A generic kind."""


@dataclasses.dataclass(init=False, eq=False, repr=False)
class _Noted(pulse.Kernel):
    note: str = "noted"


class _Slotted(pulse.Kernel):
    __slots__ = ("mark",)


class _Registered(pulse.Kernel):
    """Keeps its subclasses by name."""

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        _HOOKED.append(cls)
        _BY_NAME[f"{cls.__module__}.{cls.__qualname__}"] = cls


class _Plugin(_Registered):
    """Found by its name."""


_OWN = [_Mine, _TaggedOne, _Spiced, _InCycles, _Generic, _Noted, _Slotted, _Plugin, "local"]


def _asked(own):
    """A kernel of *own* (a class made here for "local") that has asked for
    the lines of its runtime qudits, the quantum system it asked on, and
    its class."""
    if own == "local":

        class Local(pulse.Kernel):
            """A class made inside a function."""

        own = Local
    qpu = _two_timesteps()
    kernel = own(_rounded)
    assert _drives(kernel, qpu, (2, 0)) == _ROUNDED
    assert type(kernel) is not own and isinstance(kernel, own)
    return kernel, qpu, own


@pytest.mark.parametrize("own", [_TaggedOne, _Spiced], ids=["hook", "metaclass"])
def test_a_kernel_class_made_with_a_class_keyword_asks(own):
    # At its first question a kernel of a class of the user's own takes a
    # subclass of it. Making it runs neither the subclass hook nor the
    # metaclass of the user's class, either of which may take a keyword the
    # class statement gave.
    hooked = list(_HOOKED)
    kernel, qpu, own = _asked(own)
    assert _HOOKED == hooked
    assert own.__name__ in repr(type(kernel))
    if own is _TaggedOne:
        assert kernel.called() == "one _rounded"
    else:
        assert repr(kernel).startswith("salt <pulse kernel _rounded")


@pytest.mark.parametrize("own", _OWN, ids=lambda own: getattr(own, "__name__", own))
def test_the_class_a_kernel_takes_makes_kernels_of_the_users_class(own):
    kernel, qpu, own = _asked(own)
    another = type(kernel)(_rounded)
    assert type(another) is own
    assert _drives(another, qpu, (0, 2)) == _ROUNDED
    assert type(another) is type(kernel)


def test_a_registry_of_kernel_classes_by_name_keeps_the_users_class():
    hooked = list(_HOOKED)
    kernel, qpu, own = _asked(_Plugin)
    assert _BY_NAME["tests.test_threads._Plugin"] is _Plugin
    assert _HOOKED == hooked


@pytest.mark.parametrize("own", _OWN, ids=lambda own: getattr(own, "__name__", own))
def test_the_class_a_kernel_takes_has_the_docstring_of_the_users_class(own):
    import inspect

    kernel, qpu, own = _asked(own)
    assert type(kernel).__doc__ == own.__doc__
    # A class with none documents as its first base with one.
    assert inspect.getdoc(type(kernel)) == inspect.getdoc(own)


def _source(cls):
    import inspect

    try:
        return inspect.getsource(cls)
    except OSError as error:
        return type(error)


@pytest.mark.parametrize(
    "own", [*_OWN, "made by type()"], ids=lambda own: getattr(own, "__name__", own)
)
def test_the_class_a_kernel_takes_has_the_source_of_the_users_class(own):
    if own == "made by type()":
        own = type("_Dynamic", (pulse.Kernel,), {"__module__": __name__})
    kernel, qpu, own = _asked(own)
    assert _source(type(kernel)) == _source(own)
    assert isinstance(_source(own), str) or own.__name__ == "_Dynamic"


@pytest.mark.parametrize("own", _OWN, ids=lambda own: getattr(own, "__name__", own))
def test_the_class_a_kernel_takes_is_kept_on_the_users_class(own):
    # Kept on the user's class, the class made lives as long as that class.
    kernel, qpu, own = _asked(own)
    assert vars(own)["_pulse_asking"] is type(kernel)
    second = own(_rounded)
    assert type(second) is own
    assert _drives(second, qpu, (0,)) == {0: _ROUNDED[0]}
    assert type(second) is type(kernel)


@pytest.mark.parametrize("own", _OWN, ids=lambda own: getattr(own, "__name__", own))
def test_the_class_a_kernel_takes_finds_what_the_users_class_has(own):
    # The class made has nothing of its own that the user's class has: the
    # user's methods, super() chains and what its class statement, its
    # metaclass, typing or a decorator kept on it are found as before.
    import functools

    kernel, qpu, own = _asked(own)
    made = type(kernel)
    assert issubclass(made, own) and isinstance(kernel, own) and isinstance(kernel, made)
    for name in ("tag", "flavor", "__parameters__", "__dataclass_fields__", "__slots__"):
        assert getattr(made, name, None) is getattr(own, name, None)
    # Only an ABC's has caches and abstract methods of its own.
    assert ("_abc_impl" in vars(made)) is ("_abc_impl" in vars(own))
    assert getattr(made, "__abstractmethods__", None) == getattr(own, "__abstractmethods__", None)
    shown = functools.singledispatch(lambda _: "a kernel")
    shown.register(own, lambda _: "its class")
    assert shown(kernel) == "its class"
    if own is _InCycles:
        assert kernel.unit() == "cycles"
    if own is _Slotted:
        kernel.mark = 1
        assert kernel.mark == 1


def test_the_class_a_kernel_takes_is_not_subclassed_and_its_own_is():
    qpu = _two_timesteps()
    kernel = _TaggedOne(_rounded)
    assert _drives(kernel, qpu, (0, 2)) == _ROUNDED
    with pytest.raises(TypeError, match=r"subclass tests\.test_threads\._TaggedOne$"):

        class Made(type(kernel), tag="two"):
            pass

    class Again(_TaggedOne, tag="two"):
        pass

    assert _HOOKED[-1] is Again and Again.tag == "two"
    again = Again(_rounded)
    assert type(again) is Again and again.called() == "two _rounded"
    assert _drives(again, qpu, (2, 0)) == _ROUNDED
    assert type(again).__bases__[1:] == (Again,) and type(type(again)(_rounded)) is Again


def test_kernel_classes_made_inside_a_function_are_freed():
    import gc
    import weakref

    qpu = _two_timesteps()
    kept = []

    def one():
        class Local(pulse.Kernel):
            pass

        kernel = Local(_rounded)
        assert _drives(kernel, qpu, (0,)) == {0: _ROUNDED[0]}
        kept.append((weakref.ref(Local), weakref.ref(type(kernel))))

    for _ in range(200):
        one()
    gc.collect()
    assert [ref() for pair in kept for ref in pair] == [None] * 400


def _caching(own_init):
    """A kernel class whose __new__ hands back the kernel it made for a
    function; with *own_init*, a subclass of it with an __init__ of its own
    that keeps the options of each call."""
    made = {}
    inits = []

    class Cached(pulse.Kernel):
        def __new__(cls, fn, **options):
            if fn not in made:
                made[fn] = super().__new__(cls)
            return made[fn]

    class Initialized(Cached):
        def __init__(self, fn, **options):
            inits.append(options)
            super().__init__(fn, **options)

    return (Initialized if own_init else Cached), inits


@pytest.mark.parametrize("own_init", [False, True], ids=["Kernel.__init__", "its own __init__"])
def test_a_kernel_class_whose_new_hands_back_the_kernel_it_made(own_init):
    # Constructed again, a kernel that has asked is handed back as it is:
    # no __init__ runs on it again (before its first question one does).
    own, inits = _caching(own_init)

    def other(q: pulse.Qudit):
        line = get_drive_line(q)
        drive(line, square(pulse.round_duration(line, 13), 0.1))

    qpu = _two_timesteps()
    kernel = own(_rounded)
    assert own(_rounded, schedule="asap") is kernel and kernel.schedule == "asap"
    assert _drives(kernel, qpu, (2, 0)) == _ROUNDED
    assert type(kernel) is not own and isinstance(kernel, own)
    assert own(_rounded) is kernel and type(kernel)(_rounded) is kernel
    assert own(_rounded, schedule="alap") is kernel and kernel.schedule == "asap"
    assert _drives(kernel, qpu, (0, 2)) == _ROUNDED
    fresh = type(kernel)(other, schedule="alap")
    assert type(fresh) is own and fresh is not kernel and fresh.schedule == "alap"
    assert _drives(fresh, qpu, (0, 2)) == _ROUNDED
    if own_init:
        assert inits == [{}, {"schedule": "asap"}, {"schedule": "alap"}]


def test_a_kernel_class_whose_metaclass_keeps_one_kernel():
    kept = {}

    class One(type):
        def __call__(cls, *args, **kwargs):
            if cls not in kept:
                kept[cls] = super().__call__(*args, **kwargs)
            return kept[cls]

    class Only(pulse.Kernel, metaclass=One):
        pass

    qpu = _two_timesteps()
    kernel = Only(_rounded)
    assert _drives(kernel, qpu, (2, 0)) == _ROUNDED
    assert type(kernel) is not Only and isinstance(kernel, Only)
    assert Only(_rounded) is kernel and type(kernel)(_rounded) is kernel
    assert _drives(kernel, qpu, (0, 2)) == _ROUNDED


def test_a_kernel_class_whose_init_takes_more_initializes_each_new_kernel():
    class Unit(pulse.Kernel):
        def __init__(self, fn, unit, **options):
            super().__init__(fn, **options)
            self.unit = unit

    qpu = _two_timesteps()
    kernel = Unit(_rounded, "ns", schedule="asap")
    assert _drives(kernel, qpu, (2, 0)) == _ROUNDED
    made = type(kernel)
    assert made is not Unit
    for another in (made(_rounded, "cycles", schedule="alap"), Unit(_rounded, "cycles")):
        assert type(another) is Unit and another is not kernel and another.unit == "cycles"
        assert _drives(another, qpu, (0, 2)) == _ROUNDED
        assert type(another) is made
    assert another.schedule is None
    assert kernel.unit == "ns" and kernel.schedule == "asap"
    with pytest.raises(TypeError, match="unit"):
        made(_rounded)


class _Refusing(type):
    # typing sets __parameters__ on a subclass of a generic class.
    def __setattr__(cls, name, value):
        if not name.startswith("__"):
            raise AttributeError(f"{cls.__name__} takes no attributes")
        super().__setattr__(name, value)


def _closed(error):
    class Closed(type):
        @property
        def _pulse_asking(cls):
            return None

        @_pulse_asking.setter
        def _pulse_asking(cls, value):
            raise error(f"cannot set '_pulse_asking' attribute of type {cls.__name__!r}")

    return Closed


def _immutable(cls):
    """Give *cls* the flag a class made by C code may have, which refuses
    any attribute and any change of an instance's class."""
    import ctypes

    words = (ctypes.c_ulong * 64).from_address(id(cls))
    found = [i for i in range(64) if words[i] == cls.__flags__]
    assert len(found) == 1
    words[found[0]] |= 1 << 8  # Py_TPFLAGS_IMMUTABLETYPE
    with pytest.raises(TypeError, match="immutable"):
        cls.anything = None


@pytest.mark.parametrize(
    "refuses", ["__slots__", "__setattr__", AttributeError, TypeError, "immutable"]
)
def test_a_kernel_class_that_takes_no_attribute(refuses):
    # A metaclass's own __setattr__ is passed by, and a class's __slots__ are
    # its instances': the class made is kept. A class that takes no attribute
    # has a class made per kernel; its kernels keep their class if it is
    # immutable, and find their dispatchers as before.
    meta = type
    if refuses == "__setattr__":
        meta = _Refusing
    elif refuses in (AttributeError, TypeError):
        meta = _closed(refuses)

    class Closed(pulse.Kernel, metaclass=meta):
        __slots__ = ("mark",) if refuses == "__slots__" else ()

    if refuses == "immutable":
        _immutable(Closed)
    qpu = _two_timesteps()
    kernels = [Closed(_rounded), Closed(_rounded)]
    for kernel in kernels:
        assert _drives(kernel, qpu, (2, 0)) == _ROUNDED
        assert isinstance(kernel, Closed)
    kept = vars(Closed).get("_pulse_asking")
    if refuses in ("__slots__", "__setattr__"):
        assert kept is type(kernels[0]) is type(kernels[1]) is not Closed
    elif refuses == "immutable":
        assert kept is None and type(kernels[0]) is type(kernels[1]) is Closed
    else:
        assert kept is None and type(kernels[0]) is not type(kernels[1])
        assert Closed not in (type(kernels[0]), type(kernels[1]))


# An ABC keeps caches of the classes it was checked against, and a registry.
# The ABC kernel classes below are made in each test, so that what one test
# leaves in them is not seen by another.


def test_an_abc_kernel_class_answers_isinstance_after_a_check_against_the_class_taken():
    class Family(pulse.Kernel, abc.ABC):
        pass

    class Member(Family):
        pass

    qpu = _two_timesteps()
    a, b = Family(_rounded), Member(_rounded)
    assert issubclass(Family, Family)
    assert _drives(a, qpu, (2, 0)) == _ROUNDED
    made = type(a)
    assert made is not Family and "_abc_impl" in vars(made)
    # What an __eq__ written as isinstance(other, type(self)) asks.
    assert not isinstance(b, made)
    assert isinstance(b, Family) and issubclass(Member, Family)
    assert isinstance(a, Family) and issubclass(made, Family)
    assert not issubclass(Family, made) and made not in Family.__mro__
    assert not isinstance(Family(_rounded), made)
    assert _drives(b, qpu, (0, 2)) == _ROUNDED
    assert isinstance(b, Family) and isinstance(b, Member) and not isinstance(b, made)


def test_the_class_an_abc_kernel_takes_has_its_abstract_methods():
    import inspect

    kernel, qpu, own = _asked(_InCycles)
    made = type(kernel)
    assert made.__abstractmethods__ == own.__abstractmethods__ == frozenset()
    assert not inspect.isabstract(made) and inspect.isabstract(_Shaped)
    # An abstract kernel class still refuses a kernel, as before.
    with pytest.raises(TypeError, match="abstract"):
        _Shaped(_rounded)

    class Half(_Shaped):
        pass

    with pytest.raises(TypeError, match="abstract"):
        Half(_rounded)
    assert type(made(_rounded)) is _InCycles


def test_a_class_registered_with_an_abc_kernel_class_and_with_the_class_taken():
    class Family(pulse.Kernel, abc.ABC):
        pass

    class Virtual:
        pass

    class Elsewhere:
        pass

    qpu = _two_timesteps()
    kernel = Family(_rounded)
    assert _drives(kernel, qpu, (2, 0)) == _ROUNDED
    made = type(kernel)
    assert not isinstance(Virtual(), made) and not isinstance(Virtual(), Family)
    Family.register(Virtual)
    assert issubclass(Virtual, Family) and isinstance(Virtual(), Family)
    # As for any subclass: what is registered with its base is not its
    # virtual subclass, and what is registered with it is its base's too.
    assert not issubclass(Virtual, made)
    made.register(Elsewhere)
    assert issubclass(Elsewhere, made) and isinstance(Elsewhere(), made)
    assert issubclass(Elsewhere, Family) and isinstance(Elsewhere(), Family)


def test_an_abc_kernel_class_whose_subclass_hook_takes_a_class_keyword():
    hooked = []

    class Tagged(pulse.Kernel, abc.ABC):
        def __init_subclass__(cls, *, tag, **kwargs):
            super().__init_subclass__(**kwargs)
            cls.tag = tag
            hooked.append(cls)

        @abc.abstractmethod
        def unit(self): ...

    class One(Tagged, tag="one"):
        def unit(self):
            return "cycles"

    class More(One, tag="more"):
        pass

    qpu = _two_timesteps()
    kernel, more = One(_rounded), More(_rounded)
    assert _drives(kernel, qpu, (0, 2)) == _ROUNDED
    made = type(kernel)
    assert hooked == [One, More] and made.tag == "one" and kernel.unit() == "cycles"
    assert made.__abstractmethods__ == frozenset()
    assert not isinstance(more, made)
    assert isinstance(more, One) and issubclass(More, One) and issubclass(More, Tagged)
    assert _drives(more, qpu, (2, 0)) == _ROUNDED
    assert isinstance(more, One) and type(more).tag == "more" and hooked == [One, More]


def test_an_abc_kernel_class_with_no_abc_state_of_its_own_answers_as_before():
    # A class made by type.__new__ as an ABCMeta class, as a metaclass that
    # does not call ABCMeta.__new__ makes it, uses its base's caches. The
    # class its kernels take does too, so each answer is the one the class
    # gives when its kernels have not asked.
    answers = []
    for asks in (False, True):

        class Family(pulse.Kernel, abc.ABC):
            pass

        class Member(Family):
            pass

        bare = type.__new__(abc.ABCMeta, "Bare", (Family,), {"__module__": __name__})
        assert "_abc_impl" not in vars(bare)
        kernel, member = bare(_rounded), Member(_rounded)
        if asks:
            assert _drives(kernel, _two_timesteps(), (2, 0)) == _ROUNDED
            assert type(kernel) is not bare and "_abc_impl" not in vars(type(kernel))
        assert isinstance(kernel, bare) and isinstance(kernel, Family)
        answers.append(
            (
                isinstance(member, type(kernel)),
                isinstance(member, Family),
                issubclass(Member, Family),
                issubclass(Family, Family),
            )
        )
    assert answers[0] == answers[1]


_ABC_HELPER_GONE = (
    "abc._abc_init, which cudaq_pulse._placed_lines uses, is gone or does not do "
    "what it did on this CPython: make the class of an ABC kernel class with "
    "ABCMeta.__new__ in _placed_lines._asking_class instead"
)


def test_the_abc_helper_of_the_standard_library_the_class_taken_uses():
    # The class a kernel of an ABC kernel class takes is made without
    # ABCMeta.__new__ and given its ABC state of its own by abc._abc_init,
    # a name of the standard library's own: this checks it on each CPython.
    from cudaq_pulse import _placed_lines

    assert getattr(abc, "_abc_init", None) is _placed_lines._abc_init, _ABC_HELPER_GONE

    class Base(abc.ABC):
        @abc.abstractmethod
        def unit(self): ...

    class Kind(Base):
        pass

    class Sibling(Kind):
        def unit(self):
            return 1

    class Elsewhere:
        pass

    made = type.__new__(abc.ABCMeta, "Made", (Kind,), {"__module__": __name__})
    done = type.__new__(abc.ABCMeta, "Done", (Kind,), {"__module__": __name__, "unit": len})
    assert "_abc_impl" not in vars(made), _ABC_HELPER_GONE
    for cls in (made, done):
        assert _placed_lines._abc_init(cls) is None, _ABC_HELPER_GONE
        assert "_abc_impl" in vars(cls), _ABC_HELPER_GONE
    assert made.__abstractmethods__ == frozenset({"unit"}), _ABC_HELPER_GONE
    assert done.__abstractmethods__ == frozenset(), _ABC_HELPER_GONE
    with pytest.raises(TypeError, match="abstract"):
        made()
    assert isinstance(done(), Kind)
    assert not issubclass(Sibling, made) and issubclass(Sibling, Kind), _ABC_HELPER_GONE
    Kind.register(Elsewhere)
    assert issubclass(Elsewhere, Kind) and not issubclass(Elsewhere, made), _ABC_HELPER_GONE


def _rounded_each(register: pulse.Register, amplitudes: list[float], cycles):
    for q, amplitude in zip(register, amplitudes, strict=True):
        line = get_drive_line(q)
        drive(line, square(pulse.round_duration(line, cycles), amplitude))


class _Cycles:
    """A static value the key holds by identity: compared by identity."""

    def __init__(self, n):
        self.n = n


def _rounded_by(register: pulse.Register, amplitudes: list[float], cycles):
    for q, amplitude in zip(register, amplitudes, strict=True):
        line = get_drive_line(q)
        drive(line, square(pulse.round_duration(line, cycles.n), amplitude))


@pytest.mark.parametrize("drifting", [False, True])
def test_the_key_with_the_lines_is_the_key_without_them_and_the_lines(drifting):
    # ``_ByLines._key`` is ``_Placing._key`` written out, with the lines
    # after it: compared on quantum systems with and without drift, static
    # values keyed by value and by identity, and the compiled kernels too.
    from cudaq_pulse import _placed_lines
    from cudaq_pulse.kernel._placing import _Placing

    qpu = _two_timesteps()
    if drifting:
        from cudaq_pulse.quantum_systems.drift import Drift, ParameterDrift

        drift = Drift({q: ParameterDrift() for q in qpu.physical_qudits}, seed=0)
        qpu = drift(qpu, 1 * pulse.s)
    for body, held in ((_rounded_each, int), (_rounded_by, _Cycles)):
        kernel = pulse.kernel(body)
        compiled = pulse.compile(kernel, schedule="asap", quantum_system=qpu)
        for qudits, cycles in (((0, 2), 13), ((2, 3, 1), 9), ((1,), 13)):
            handles = [qpu.qudits[q] for q in qudits]
            amplitudes = [0.1] * len(handles)
            steps = [2 if q < 2 else 4 for q in qudits]
            for lowering in (kernel, compiled):
                value = held(cycles)
                lowered = lowering.lower(handles, amplitudes, value)
                durations = [e.duration_cycles for e in lowered.schedule if e.kind == "drive"]
                assert durations == [-(-cycles // step) * step for step in steps]
                dispatcher = lowering._dispatch
                assert type(dispatcher) is _placed_lines._ByLines
                values = kernel._bind(handles, amplitudes, value)
                without = _Placing._key(dispatcher, qpu, values)
                key = dispatcher._key(qpu, values)
                assert key[: len(without)] == without
                assert [line[0][0] for line in key[len(without) :]] == steps
