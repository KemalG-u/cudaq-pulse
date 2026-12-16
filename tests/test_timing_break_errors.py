# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A wait whose length is an answer of a classical call carries its number
among the kernel's, by which an error finds its kernel line, and what a
pass, the schedule or a controller says of a point where a program's timing
can move is an error in the terms of the kernel.
"""

from __future__ import annotations

import collections
import re
from pathlib import Path

import cudaq_pulse as pulse
import pytest
from cudaq_pulse import CompilationError, Controller, ControlSystem, TimingError
from cudaq_pulse.controller import ControllerLimitError

from tests._handles import Q

LINKS = {"fb": pulse.Link(fixed_ns=4, feedback_ns=8)}
SYSTEM = ControlSystem(links=LINKS)
_SOURCE = Path(__file__).read_text(encoding="utf-8").splitlines()


def _line(mark: str) -> int:
    """The line of this file that ends with the comment *mark*."""
    (found,) = [n for n, text in enumerate(_SOURCE, start=1) if text.rstrip().endswith(f"# {mark}")]
    return found


@pulse.classical(link="fb", max_latency_ns=200)
def next_wait(bits: pulse.Bits) -> float:
    return 40.0 if bits[0] else 80.0


@pulse.classical(link="fb", max_latency_ns=200, latency_mode="blocking")
def decide_blocking(bits: pulse.Bits) -> bool:
    return bool(bits[0])


def _lowered(kernel, *values, system=SYSTEM, **options):
    return pulse.compile(kernel, control_system=system, **options).lower(Q[0], Q[1], *values)


def _sites(scheduled) -> list[int]:
    return [int(n) for n in re.findall(r"pulse\.break_site = (\d+) : i64", scheduled.mlir())]


# ── The wait's number rides on the op ───────────────────────────────────────


@pulse.kernel
def two_answer_waits(a, b):
    db = get_drive_line(b)
    rb = get_readout_line(b)
    m = readout(rb, square(400 * pulse.ns, 0.05))
    t = next_wait.submit([m]).result()
    wait(db, t * pulse.ns, bounds=(20 * pulse.ns, 100 * pulse.ns))
    drive(db, square(40 * pulse.ns, 0.2))
    wait(db, t * pulse.ns, bounds=(20 * pulse.ns, 100 * pulse.ns))


def test_each_wait_whose_length_is_an_answer_carries_its_own_number():
    assert _sites(_lowered(two_answer_waits)) == [0, 1]


@pulse.kernel
def answer_wait_in_rounds(a, b, rounds: int):
    db = get_drive_line(b)
    rb = get_readout_line(b)
    for _ in range(rounds):
        m = readout(rb, square(400 * pulse.ns, 0.05))
        t = next_wait.submit([m]).result()
        wait(db, t * pulse.ns, bounds=(20 * pulse.ns, 100 * pulse.ns))
        sync(db, rb)


def test_a_wait_in_a_loop_is_numbered_once_kept_and_once_a_round_written_out():
    assert set(_sites(_lowered(answer_wait_in_rounds, 3, unroll_threshold=0))) == {0}
    assert _sites(_lowered(answer_wait_in_rounds, 3, unroll_threshold=1000)) == [0, 1, 2]


@pulse.kernel
def fixed_and_bound_waits(a, b, tau: float):
    da = get_drive_line(a)
    db = get_drive_line(b)
    wait(da, 100 * pulse.ns)
    wait(db, tau * pulse.ns, bounds=(10 * pulse.ns, 300 * pulse.ns))
    sync(da, db)
    drive(db, square(40 * pulse.ns, 0.2))


# ── A point a pass refuses ──────────────────────────────────────────────────


@pulse.kernel
def answer_wait_in_a_branch(a, b):
    db = get_drive_line(b)
    rb = get_readout_line(b)
    m = readout(rb, square(400 * pulse.ns, 0.05))
    t = next_wait.submit([m]).result()
    sync(db, rb)
    if m:
        wait(db, t * pulse.ns, bounds=(20 * pulse.ns, 100 * pulse.ns))  # wait in a branch
    drive(db, square(40 * pulse.ns, 0.2))


def _refused(kernel) -> CompilationError:
    with pytest.raises(CompilationError) as info:
        _lowered(kernel)
    text = str(info.value)
    assert "loc(unknown)" not in text and "note:" not in text and "scf.if" not in text
    assert "pulse.schedule_block" not in text and '"pulse.wait"' not in text
    return info.value


def test_a_wait_whose_length_is_an_answer_in_a_branch_names_its_line():
    error = _refused(answer_wait_in_a_branch)
    assert error.code == "runtime_value"
    (problem,) = error.problems
    assert (problem.file, problem.line) == (__file__, _line("wait in a branch"))
    assert problem.source.startswith("wait(db, t * pulse.ns")
    assert str(error) == (
        "kernel 'answer_wait_in_a_branch' cannot be scheduled:\n"
        f"  {__file__}:{_line('wait in a branch')}: a wait whose length is an answer cannot be "
        "inside one arm of a branch taken while the program runs: its arms would end at times "
        "known only then; wait after the branch, and let the answer be 0 where no wait is wanted"
    )


@pulse.kernel
def blocking_answer_in_a_branch(a, b):
    db = get_drive_line(b)
    rb = get_readout_line(b)
    m = readout(rb, square(400 * pulse.ns, 0.05))
    sync(db, rb)
    if m:
        m2 = readout(rb, square(400 * pulse.ns, 0.05))
        flip = decide_blocking.submit([m2]).result()
        sync(db, rb)
        if flip:
            drive(db, square(40 * pulse.ns, 0.2))


def test_an_answer_waited_for_in_a_branch_names_its_function():
    error = _refused(blocking_answer_in_a_branch)
    assert error.code == "runtime_value"
    assert str(error) == (
        "kernel 'blocking_answer_in_a_branch' cannot be scheduled:\n"
        "  the answer of decide_blocking is waited for as long as it takes, which cannot be "
        "inside one arm of a branch taken while the program runs; take it before or after "
        "the branch"
    )


@pulse.kernel(schedule="asap")
def block_with_an_answer_wait(a, b):
    db = get_drive_line(b)
    rb = get_readout_line(b)
    m = readout(rb, square(400 * pulse.ns, 0.05))
    t = next_wait.submit([m]).result()
    wait(db, t * pulse.ns, bounds=(20 * pulse.ns, 100 * pulse.ns))  # wait in a block
    drive(db, square(40 * pulse.ns, 0.2))


@pulse.kernel
def calls_the_block_with_an_answer_wait(a, b):
    block_with_an_answer_wait(a, b)


def test_a_wait_whose_length_is_an_answer_in_a_kernel_with_its_own_schedule_names_its_line():
    error = _refused(calls_the_block_with_an_answer_wait)
    assert error.code == "schedule_block"
    (problem,) = error.problems
    assert (problem.file, problem.line) == (__file__, _line("wait in a block"))
    assert problem.message == (
        "a wait whose length is an answer cannot be inside a kernel called with its own "
        "schedule=, whose length is fixed"
    )
    assert problem.fix == "call the kernel without schedule=, or move the wait out of it"


@pulse.kernel
def calls_the_block_with_an_answer_wait_twice(a, b):
    block_with_an_answer_wait(a, b)
    block_with_an_answer_wait(a, b)


def test_a_kernel_line_refused_more_than_once_is_one_problem():
    error = _refused(calls_the_block_with_an_answer_wait_twice)
    assert error.code == "schedule_block"
    (problem,) = error.problems
    assert (problem.file, problem.line) == (__file__, _line("wait in a block"))


@pulse.kernel(schedule="asap")
def block_with_a_blocking_answer(a, b):
    db = get_drive_line(b)
    rb = get_readout_line(b)
    m = readout(rb, square(400 * pulse.ns, 0.05))
    flip = decide_blocking.submit([m]).result()
    sync(db, rb)
    if flip:
        drive(db, square(40 * pulse.ns, 0.2))


@pulse.kernel
def calls_the_block_with_a_blocking_answer(a, b):
    block_with_a_blocking_answer(a, b)


def test_an_answer_waited_for_in_a_kernel_with_its_own_schedule_names_its_function():
    error = _refused(calls_the_block_with_a_blocking_answer)
    assert error.code == "schedule_block"
    (problem,) = error.problems
    assert problem.message.startswith("the answer of decide_blocking is waited for as long as")
    assert problem.fix.startswith("return the future from the kernel")


@pulse.kernel
def misuses_a_frame(a, b):
    db = get_drive_line(b)
    drive(db, square(40 * pulse.ns, 0.2))


def test_another_failure_of_the_passes_stays_as_it_is():
    from cudaq_pulse._break_errors import refused_error

    class Builder:
        classical = ()

    text = (
        "MLIR pass pipeline failed\n  loc(unknown): some other fault\n"
        "    note: see current operation: %0 = op"
    )
    assert refused_error(text, "k", None, (), Builder()) is None
    assert (
        refused_error("pulse scheduling failed\n  loc(unknown): x", "k", None, (), Builder())
        is None
    )
    text = "a variable wait cannot be inside a pulse.schedule_block"
    assert refused_error(text, "k", None, (), Builder()) is None
    assert _lowered(misuses_a_frame) is not None


def test_a_pass_that_cannot_run_fails_a_kernel_with_float_parameters(monkeypatch):
    # What fails before the schedule is no failure of the schedule: a kernel
    # with float parameters, which may be scheduled with its values, must
    # not take it for one.
    from cudaq_pulse import compiler

    monkeypatch.setitem(compiler._PASS_MAP, pulse.Pass.VERIFY, "no-such-pass")
    with pytest.raises(RuntimeError, match="Unknown pass: no-such-pass"):
        _lowered(fixed_and_bound_waits, 100.0)


# ── The same point, refused by the schedule when no pass ran ────────────────


def test_the_schedule_refuses_a_wait_in_a_kernel_with_its_own_schedule_by_its_line():
    with pytest.raises(CompilationError) as info:
        _lowered(calls_the_block_with_an_answer_wait, passes=())
    assert info.value.code == "schedule_block"
    assert str(info.value) == (
        "kernel 'calls_the_block_with_an_answer_wait' cannot be scheduled:\n"
        f"  {__file__}:{_line('wait in a block')}: a wait whose length is an answer cannot be "
        "inside a kernel called with its own schedule=, whose length is fixed; call the kernel "
        "without schedule=, or move the wait out of it"
    )


def test_the_schedule_refuses_an_answer_waited_for_in_a_kernel_with_its_own_schedule():
    with pytest.raises(CompilationError) as info:
        _lowered(calls_the_block_with_a_blocking_answer, passes=())
    assert info.value.code == "schedule_block"
    assert str(info.value) == (
        "kernel 'calls_the_block_with_a_blocking_answer' cannot be scheduled:\n"
        "  the answer of decide_blocking is waited for as long as it takes, which cannot be "
        "inside a kernel called with its own schedule=, whose length is fixed; return the "
        "future from the kernel and take the answer after it returns, or call the kernel "
        "without schedule="
    )


# ── A wait that nothing bounds, under a limit ───────────────────────────────


@pulse.kernel
def unbounded_answer_wait(a, b):
    db = get_drive_line(b)
    rb = get_readout_line(b)
    m = readout(rb, square(400 * pulse.ns, 0.05))
    t = next_wait.submit([m]).result()
    wait(db, t * pulse.ns)  # unbounded wait
    drive(db, square(40 * pulse.ns, 0.2))


def test_an_unbounded_wait_under_a_longest_program_names_its_line():
    controller = Controller(
        drive_lines=[0, 1], readout_lines=[0, 1], max_program_duration=1 * pulse.ms
    )
    system = ControlSystem(controllers=[controller], links=LINKS)
    with pytest.raises(CompilationError) as info:
        _lowered(unbounded_answer_wait, system=system)
    assert info.value.code == "limit_exceeded"
    assert str(info.value) == (
        "kernel 'unbounded_answer_wait' runs under controllers[0]'s max_program_duration of "
        f"1e+06 ns, but the wait at {__file__}:{_line('unbounded wait')} has no highest length; "
        "bound it with wait(..., bounds=(lowest, highest)), or drop max_program_duration"
    )


@pulse.kernel
def unbounded_wait_after_rounds(a, b, rounds: int):
    db = get_drive_line(b)
    rb = get_readout_line(b)
    for _ in range(rounds):
        m = readout(rb, square(400 * pulse.ns, 0.05))
        t = next_wait.submit([m]).result()
        wait(db, t * pulse.ns, bounds=(20 * pulse.ns, 100 * pulse.ns))
        sync(db, rb)
    m = readout(rb, square(400 * pulse.ns, 0.05))
    t = next_wait.submit([m]).result()
    wait(db, t * pulse.ns)  # unbounded wait after rounds
    drive(db, square(40 * pulse.ns, 0.2))


@pytest.mark.parametrize("threshold", [0, 1000])
def test_an_unbounded_wait_after_a_loop_of_waits_names_its_own_line(threshold):
    # Kept, the loop's wait is one of the program's; written out, three.
    controller = Controller(
        drive_lines=[0, 1], readout_lines=[0, 1], max_program_duration=1 * pulse.ms
    )
    system = ControlSystem(controllers=[controller], links=LINKS)
    with pytest.raises(CompilationError) as info:
        _lowered(unbounded_wait_after_rounds, 3, system=system, unroll_threshold=threshold)
    assert f"the wait at {__file__}:{_line('unbounded wait after rounds')} has" in str(info.value)


# ── Finding the line traces the kernel again: only one that is self-contained ─

_SEEN: list[int] = []
_TABLE = {"compiles": 0}
_DONE: dict[str, bool] = {}
_CALIBRATION = {"amplitude": 0.2, "rounds": [1, 2]}
_AMPLITUDES = iter([0.1, 0.2, 0.3, 0.4])
_LISTS: collections.defaultdict[int, list[int]] = collections.defaultdict(list)
_FLAGS = [True]


class _Counter:
    count = 0

    def bump(self) -> float:
        self.count += 1
        return 0.2


_COUNTER = _Counter()


def _tail(db, rb):
    m = readout(rb, square(400 * pulse.ns, 0.05))
    t = next_wait.submit([m]).result()
    wait(db, t * pulse.ns)  # the unbounded wait of every kernel here


def reads_a_table(a, b):
    db = get_drive_line(b)
    rb = get_readout_line(b)
    results = []
    for _ in _CALIBRATION["rounds"]:
        drive(db, square(40 * pulse.ns, _CALIBRATION["amplitude"]))
        results.append(readout(rb, square(400 * pulse.ns, 0.05)))
    t = next_wait.submit(results[:1]).result()
    wait(db, t * pulse.ns)  # unbounded wait of a kernel that reads a table


def appends_to_a_list(a, b):
    _SEEN.append(1)
    _TABLE["compiles"] += 1
    _tail(get_drive_line(b), get_readout_line(b))


def waits_elsewhere_the_second_time(a, b):
    db = get_drive_line(b)
    rb = get_readout_line(b)
    _SEEN.append(1)
    m = readout(rb, square(400 * pulse.ns, 0.05))
    t = next_wait.submit([m]).result()
    if len(_SEEN) > 1:
        wait(db, t * pulse.ns)
        return
    wait(db, t * pulse.ns)


def marks_itself_prepared(a, b):
    db = get_drive_line(b)
    rb = get_readout_line(b)
    m = readout(rb, square(400 * pulse.ns, 0.05))
    t = next_wait.submit([m]).result()
    if "prepared" in _DONE:
        wait(db, t * pulse.ns)
        return
    _DONE["prepared"] = True
    wait(db, t * pulse.ns)


def reads_a_defaultdict(a, b):
    _LISTS[len(_LISTS)]
    _tail(get_drive_line(b), get_readout_line(b))


def looks_into_an_iterator(a, b):
    found = 0.2 in _AMPLITUDES
    db = get_drive_line(b)
    drive(db, square(40 * pulse.ns, 0.2 if found else 0.1))
    _tail(db, get_readout_line(b))


def takes_from_an_iterator(a, b):
    db = get_drive_line(b)
    drive(db, square(40 * pulse.ns, _AMPLITUDES.__next__()))
    _tail(db, get_readout_line(b))


def loops_over_an_iterator(a, b):
    db = get_drive_line(b)
    for amplitude in _AMPLITUDES:
        drive(db, square(40 * pulse.ns, amplitude))
        break
    _tail(db, get_readout_line(b))


def calls_a_method_before(a, b):
    db = get_drive_line(b)
    drive(db, square(40 * pulse.ns, _COUNTER.bump()))
    _tail(db, get_readout_line(b))


def calls_a_method_after(a, b):
    db = get_drive_line(b)
    _tail(db, get_readout_line(b))
    drive(db, square(40 * pulse.ns, _COUNTER.bump()))


def reads_a_flag(a, b):
    db = get_drive_line(b)
    rb = get_readout_line(b)
    m = readout(rb, square(400 * pulse.ns, 0.05))
    t = next_wait.submit([m]).result()
    if _FLAGS[0]:
        wait(db, 100 * pulse.ns)
    wait(db, t * pulse.ns)


_OLD_TEXT = "but this wait in it has no highest length"


def _too_long(body) -> str:
    controller = Controller(
        drive_lines=[0, 1], readout_lines=[0, 1], max_program_duration=1 * pulse.ms
    )
    system = ControlSystem(controllers=[controller], links=LINKS)
    with pytest.raises(CompilationError) as info:
        _lowered(pulse.kernel(body), system=system)
    assert info.value.code == "limit_exceeded"
    return str(info.value)


def _reset():
    global _AMPLITUDES
    del _SEEN[:]
    _TABLE["compiles"] = 0
    _DONE.clear()
    _LISTS.clear()
    _COUNTER.count = 0
    _FLAGS[0] = True
    _AMPLITUDES = iter([0.1, 0.2, 0.3, 0.4])


def _state():
    return (
        list(_SEEN),
        dict(_TABLE),
        dict(_DONE),
        {key: list(value) for key, value in _LISTS.items()},
        _COUNTER.count,
    )


def test_a_kernel_that_only_reads_a_table_of_its_module_names_the_line():
    text = _too_long(reads_a_table)
    line = _line("unbounded wait of a kernel that reads a table")
    assert f"but the wait at {__file__}:{line} has no highest length" in text
    assert _CALIBRATION == {"amplitude": 0.2, "rounds": [1, 2]}


# What one trace leaves of the objects each kernel touches, and of the
# iterator what is left in it.
_NOT_TRACED_AGAIN = [
    (appends_to_a_list, ([1], {"compiles": 1}, {}, {}, 0), 4),
    (waits_elsewhere_the_second_time, ([1], {"compiles": 0}, {}, {}, 0), 4),
    (marks_itself_prepared, ([], {"compiles": 0}, {"prepared": True}, {}, 0), 4),
    (reads_a_defaultdict, ([], {"compiles": 0}, {}, {0: []}, 0), 4),
    (looks_into_an_iterator, ([], {"compiles": 0}, {}, {}, 0), 2),
    (takes_from_an_iterator, ([], {"compiles": 0}, {}, {}, 0), 3),
    (loops_over_an_iterator, ([], {"compiles": 0}, {}, {}, 0), 3),
    (calls_a_method_before, ([], {"compiles": 0}, {}, {}, 1), 4),
    (calls_a_method_after, ([], {"compiles": 0}, {}, {}, 1), 4),
]


@pytest.mark.parametrize(
    ("body", "state", "left"), _NOT_TRACED_AGAIN, ids=[row[0].__name__ for row in _NOT_TRACED_AGAIN]
)
def test_a_kernel_that_touches_its_host_code_is_traced_once_and_names_no_line(body, state, left):
    _reset()
    text = _too_long(body)
    # The message this error had before it could name a line: never the line
    # of another wait, and nothing of the kernel's host code ran twice.
    assert _OLD_TEXT in text and "the wait at" not in text
    assert _state() == state
    assert len(list(_AMPLITUDES)) == left
    _reset()


# Kernels whose host code hides where a first look does not go: in code made
# inside a function, behind a value of this package, behind a method that
# is not named as one that changes its object.
_SYSTEM_OF_A_QUDIT = Q[0].quantum_system


def _nested():
    def inner():
        _SEEN.append(1)
        return 0.2

    return inner()


def _through_a_lambda():
    make = lambda: _SEEN.append(1) or 0.2  # noqa: E731
    return make()


def _two_deep():
    def outer():
        def inner():
            _SEEN.append(1)
            return 0.2

        return inner()

    return outer()


def _through_a_class():
    class Appends:
        def amplitude(self):
            _SEEN.append(1)
            return 0.2

    return Appends().amplitude()


def _bump():
    _SEEN.append(1)
    return 0.2


def calls_a_nested_function(a, b):
    db = get_drive_line(b)
    drive(db, square(40 * pulse.ns, _nested()))
    _tail(db, get_readout_line(b))


def calls_a_lambda(a, b):
    db = get_drive_line(b)
    drive(db, square(40 * pulse.ns, _through_a_lambda()))
    _tail(db, get_readout_line(b))


def calls_two_deep(a, b):
    db = get_drive_line(b)
    drive(db, square(40 * pulse.ns, _two_deep()))
    _tail(db, get_readout_line(b))


def calls_a_method_of_a_class_made_there(a, b):
    db = get_drive_line(b)
    drive(db, square(40 * pulse.ns, _through_a_class()))
    _tail(db, get_readout_line(b))


def changes_a_dict_of_a_quantum_system(a, b):
    held = _SYSTEM_OF_A_QUDIT.__dict__
    held.update(seen=1.0 + held.get("seen", 0.0))
    _SEEN.append(1)
    _tail(get_drive_line(b), get_readout_line(b))


def calls_a_function_set_on_the_package(a, b):
    db = get_drive_line(b)
    drive(db, square(40 * pulse.ns, pulse.helper_of_this_test()))
    _tail(db, get_readout_line(b))


def calls_init_of_a_list(a, b):
    _SEEN.__init__([1])
    _tail(get_drive_line(b), get_readout_line(b))


def calls_init_of_a_dict(a, b):
    _TABLE.__init__(compiles=_TABLE["compiles"] + 1)
    _SEEN.append(1)
    _tail(get_drive_line(b), get_readout_line(b))


def reaches_a_method_by_its_name(a, b):
    _SEEN.__getattribute__("append")(1)
    _tail(get_drive_line(b), get_readout_line(b))


_UNREAD = [
    calls_a_nested_function,
    calls_a_lambda,
    calls_two_deep,
    calls_a_method_of_a_class_made_there,
    changes_a_dict_of_a_quantum_system,
    calls_a_function_set_on_the_package,
    calls_init_of_a_list,
    calls_init_of_a_dict,
    reaches_a_method_by_its_name,
]


@pytest.mark.parametrize("body", _UNREAD, ids=[body.__name__ for body in _UNREAD])
def test_host_code_out_of_plain_sight_is_not_run_twice(body, monkeypatch):
    from cudaq_pulse._break_errors import _self_contained

    monkeypatch.setattr(pulse, "helper_of_this_test", _bump, raising=False)
    monkeypatch.delitem(_SYSTEM_OF_A_QUDIT.__dict__, "seen", raising=False)
    _reset()
    assert not _self_contained(body, (Q[0], Q[1]))
    text = _too_long(body)
    assert _OLD_TEXT in text and "the wait at" not in text
    # Each of them appends once per trace.
    assert _SEEN == [1]
    assert _SYSTEM_OF_A_QUDIT.__dict__.get("seen", 1.0) == 1.0
    _SYSTEM_OF_A_QUDIT.__dict__.pop("seen", None)
    _reset()


# A name that holds a list of the module on one path and one the function
# builds on another is not the function's to change.
_LOG = [0]
_FLAG = True


def appends_through_or(a, b):
    x = _LOG or []
    x.append(1)
    _tail(get_drive_line(b), get_readout_line(b))


def appends_through_a_conditional(a, b):
    x = _LOG if _FLAG else []
    x.append(1)
    _tail(get_drive_line(b), get_readout_line(b))


def extends_through_or(a, b):
    x = _LOG or []
    x.extend([1])
    _tail(get_drive_line(b), get_readout_line(b))


def inserts_through_or(a, b):
    x = _LOG or []
    x.insert(1, 1)
    _tail(get_drive_line(b), get_readout_line(b))


@pulse.kernel
def _kernel_that_appends_through_or(db):
    x = _LOG or []
    x.append(1)
    drive(db, square(40 * pulse.ns, 0.2))


def calls_a_kernel_that_appends_through_or(a, b):
    db = get_drive_line(b)
    _kernel_that_appends_through_or(db)
    _tail(db, get_readout_line(b))


def _helper_that_appends_through_or():
    x = _LOG or []
    x.append(1)
    return 0.2


def calls_a_helper_that_appends_through_or(a, b):
    db = get_drive_line(b)
    drive(db, square(40 * pulse.ns, _helper_that_appends_through_or()))
    _tail(db, get_readout_line(b))


def waits_elsewhere_once_the_list_grew(a, b):
    db = get_drive_line(b)
    rb = get_readout_line(b)
    x = _LOG or []
    x.append(1)
    m = readout(rb, square(400 * pulse.ns, 0.05))
    t = next_wait.submit([m]).result()
    if len(_LOG) > 2:
        wait(db, t * pulse.ns)
        return
    wait(db, t * pulse.ns)


def appends_to_either(a, b):
    mine = []
    (_LOG if _FLAG else mine).append(1)
    _tail(get_drive_line(b), get_readout_line(b))


def appends_through_a_walrus(a, b):
    (x := _LOG).append(1)
    db = get_drive_line(b)
    drive(db, square(40 * pulse.ns, 0.2 if x else 0.1))
    _tail(db, get_readout_line(b))


def appends_in_one_case(a, b):
    match _FLAG:
        case True:
            x = _LOG
        case _:
            x = []
    x.append(1)
    _tail(get_drive_line(b), get_readout_line(b))


def _helper_with_a_try():
    try:
        x = []
    finally:
        _LOG.append(1)
    return 0.2 + len(x)


def calls_a_helper_with_a_try(a, b):
    db = get_drive_line(b)
    drive(db, square(40 * pulse.ns, _helper_with_a_try()))
    _tail(db, get_readout_line(b))


def _appends_to_a_keyword(*, into):
    into.append(1)
    return 0.2


def calls_a_helper_that_appends_to_what_it_is_given(a, b):
    db = get_drive_line(b)
    drive(db, square(40 * pulse.ns, _appends_to_a_keyword(into=_LOG)))
    _tail(db, get_readout_line(b))


_ON_ONE_PATH = [
    appends_through_or,
    appends_through_a_conditional,
    extends_through_or,
    inserts_through_or,
    calls_a_kernel_that_appends_through_or,
    calls_a_helper_that_appends_through_or,
    waits_elsewhere_once_the_list_grew,
    appends_to_either,
    appends_through_a_walrus,
    appends_in_one_case,
    calls_a_helper_with_a_try,
    calls_a_helper_that_appends_to_what_it_is_given,
]


@pytest.mark.parametrize("body", _ON_ONE_PATH, ids=[body.__name__ for body in _ON_ONE_PATH])
def test_a_list_of_the_module_reached_on_one_path_is_not_changed_twice(body):
    from cudaq_pulse._break_errors import _self_contained

    _LOG[:] = [0]
    assert not _self_contained(body, (Q[0], Q[1]))
    text = _too_long(body)
    assert _OLD_TEXT in text and "the wait at" not in text
    # One trace adds one entry.
    assert _LOG == [0, 1]
    _LOG[:] = [0]


def takes_from_a_dict_through_or(a, b):
    d = _TABLE or {}
    d.pop("compiles")
    _tail(get_drive_line(b), get_readout_line(b))


def test_a_dict_of_the_module_reached_on_one_path_is_not_the_functions_own():
    from cudaq_pulse._break_errors import _self_contained

    assert not _self_contained(takes_from_a_dict_through_or, (Q[0], Q[1]))


@pulse.classical(link="fb", max_latency_ns=200)
def counted_amplitude(x: float) -> float:
    _SEEN.append(1)
    return 0.2 * x


def runs_the_python_of_a_classical_function(a, b):
    db = get_drive_line(b)
    drive(db, square(40 * pulse.ns, counted_amplitude.implementation(1.0)))
    _tail(db, get_readout_line(b))


def test_the_python_of_a_classical_function_is_not_run_twice():
    from cudaq_pulse._break_errors import _self_contained

    _reset()
    assert not _self_contained(runs_the_python_of_a_classical_function, (Q[0], Q[1]))
    text = _too_long(runs_the_python_of_a_classical_function)
    assert _OLD_TEXT in text and "the wait at" not in text
    assert _SEEN == [1]
    _reset()


def marks_a_quantum_system_done(a, b):
    db = get_drive_line(b)
    rb = get_readout_line(b)
    m = readout(rb, square(400 * pulse.ns, 0.05))
    t = next_wait.submit([m]).result()
    if "done" in _SYSTEM_OF_A_QUDIT.frequencies:
        wait(db, t * pulse.ns)
        return
    _SYSTEM_OF_A_QUDIT.frequencies["done"] = 1.0
    wait(db, t * pulse.ns)


def test_a_kernel_that_marks_a_quantum_system_names_no_other_wait(monkeypatch):
    from cudaq_pulse._break_errors import _self_contained

    # A second trace would find the mark and write the wait inside the if.
    monkeypatch.setattr(_SYSTEM_OF_A_QUDIT, "frequencies", dict(_SYSTEM_OF_A_QUDIT.frequencies))
    assert not _self_contained(marks_a_quantum_system_done, (Q[0], Q[1]))
    text = _too_long(marks_a_quantum_system_done)
    assert _OLD_TEXT in text and "the wait at" not in text
    assert _SYSTEM_OF_A_QUDIT.frequencies["done"] == 1.0


def test_what_makes_a_kernel_self_contained():
    from cudaq_pulse._break_errors import _self_contained

    def closes_over(a, b):
        wait(get_drive_line(b), state[0] * pulse.ns)

    def changes_what_it_closes_over(a, b):
        state[0] = 200
        wait(get_drive_line(b), state[0] * pulse.ns)

    state = [100]
    assert _self_contained(reads_a_table, (Q[0], Q[1]))
    assert _self_contained(reads_a_flag, (Q[0], Q[1]))
    for body, *_ in _NOT_TRACED_AGAIN:
        assert not _self_contained(body, (Q[0], Q[1])), body.__name__
    # A name closed over is as a global: read, not changed.
    assert _self_contained(closes_over, (Q[0], Q[1]))
    assert not _self_contained(changes_what_it_closes_over, (Q[0], Q[1]))
    # A list the kernel builds is its own to change; a list it is given is
    # not, and an object of another kind is not looked into.
    assert _self_contained(appends_to_a_local_list, (Q[0], Q[1], [0.1, 0.2]))
    assert not _self_contained(appends_to_its_argument, (Q[0], Q[1], [0.1, 0.2]))
    assert not _self_contained(appends_to_a_local_list, (Q[0], Q[1], object()))


def appends_to_a_local_list(a, b, amplitudes):
    db = get_drive_line(b)
    taken = []
    for amplitude in amplitudes:
        taken.append(amplitude)
        drive(db, square(40 * pulse.ns, amplitude))


def appends_to_its_argument(a, b, amplitudes):
    db = get_drive_line(b)
    amplitudes.append(0.3)
    for amplitude in amplitudes:
        drive(db, square(40 * pulse.ns, amplitude))


def test_a_second_trace_that_writes_another_program_names_no_line():
    from cudaq_pulse.kernel.packed_ir_builder import PackedIRBuilder

    # A flag another thread could change between the two traces: here the
    # test changes it, where the second trace is set up.
    finder = PackedIRBuilder.finder

    def changed(self, word, kind=None):
        _FLAGS[0] = False
        return finder(self, word, kind)

    _reset()
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(PackedIRBuilder, "finder", changed)
        text = _too_long(reads_a_flag)
    assert _OLD_TEXT in text and "the wait at" not in text
    _reset()


def test_finding_a_line_in_one_thread_raises_nothing_in_another():
    import threading

    failures: list[BaseException] = []
    texts: list[str] = []
    done = threading.Event()

    def compiles():
        try:
            for _ in range(10):
                texts.append(_too_long(reads_a_table))
        except BaseException as error:
            failures.append(error)

    def computes():
        try:
            while not done.is_set():
                sorted(str(n) for n in range(50))
        except BaseException as error:
            failures.append(error)

    workers = [threading.Thread(target=compiles) for _ in range(4)]
    others = [threading.Thread(target=computes) for _ in range(4)]
    for thread in workers + others:
        thread.start()
    for thread in workers:
        thread.join()
    done.set()
    for thread in others:
        thread.join()
    assert failures == []
    line = _line("unbounded wait of a kernel that reads a table")
    assert len(texts) == 40
    assert all(f"the wait at {__file__}:{line} has" in text for text in texts)


def _budgeted_unbounded_wait(a, b):
    db = get_drive_line(b)
    rb = get_readout_line(b)
    m = readout(rb, square(400 * pulse.ns, 0.05))
    t = next_wait.submit([m]).result()
    wait(db, t * pulse.ns)  # unbounded wait in a budget
    drive(db, square(40 * pulse.ns, 0.2))


def test_an_unbounded_wait_in_a_duration_budget_names_its_line():
    kernel = pulse.kernel(max_duration_cycles=4000)(_budgeted_unbounded_wait)
    with pytest.raises(TimingError) as info:
        _lowered(kernel)
    (problem,) = info.value.problems
    assert (problem.file, problem.line) == (__file__, _line("unbounded wait in a budget"))
    assert "this wait in it has no highest length" in problem.message


# ── A capability a controller lacks is reported once ────────────────────────


@pulse.kernel
def branches_on_a_blocking_answer(a, b):
    db = get_drive_line(b)
    rb = get_readout_line(b)
    m = readout(rb, square(400 * pulse.ns, 0.05))
    flip = decide_blocking.submit([m]).result()
    sync(db, rb)
    if flip:
        drive(db, square(40 * pulse.ns, 0.2))


def test_an_answer_a_branch_tests_is_reported_once_with_its_declared_name():
    supports = ["play", "readout", "wait", "sync", "call", "branch", "loop"]
    controller = Controller(drive_lines=[0, 1], readout_lines=[0, 1], supports=supports)
    system = ControlSystem(controllers=[controller], links=LINKS)
    with pytest.raises(ControllerLimitError) as info:
        _lowered(branches_on_a_blocking_answer, system=system)
    lines = [line for line in str(info.value).splitlines() if "needs 'answer'" in line]
    assert len(lines) == 1
    assert "the answer of decide_blocking at cycle" in lines[0]
