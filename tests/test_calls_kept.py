# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The schedule passes place a ``pulse.call`` and keep it: the schedule of a
program whose gates are calls is the schedule of the same program with each
gate written where it is applied.

Each generated program (``_calls_kept_programs``) is scheduled two ways
under each policy, and the drives, readouts, waits and frame updates of the
controller export are compared: its gates as calls, and each gate's
operations in place (scheduled with the program around them). A call is
placed as its operations written in place, so the two are the same, but
where a call in a loop is placed as one unit with its function's own
timing, because its operations written in place move by different periods.
"""

from __future__ import annotations

import dataclasses
import re

import cudaq_pulse as pulse
import pytest
from cudaq_pulse._call_schedule import CallSchedule
from cudaq_pulse._loops import schedule_of
from cudaq_pulse._native import _cudaq_pulse_native as native
from cudaq_pulse.compiler import ScheduledEvent
from cudaq_pulse.ops import (
    drive,
    get_drive_line,
    get_readout_line,
    readout,
    shift_phase,
    square,
    sync,
    wait,
)

from tests._calls_kept_programs import Program, calls_in_rounds_of_rounds, generate, in_a_loop

PROGRAMS = generate(150)
POLICIES = ("asap", "alap", "rcp", "alap_rcp")
# Lanes for the policies with resource limits: few enough that gates wait.
LIMITS = {"max_drives": 2, "max_readouts": 1}


@pytest.fixture(scope="module")
def system():
    return pulse.quantum_system("transmon_surface17")


def scheduled(text: str, policy: str) -> str:
    """The module *text* scheduled under *policy* and verified."""
    module = native.MLIRPipeline().parse_to_module(text)
    module.schedule(policy, **(LIMITS if "rcp" in policy else {}))
    module.run_passes(["pulse-verify"])
    return module.print()


def events(text: str, program: Program, system) -> list[tuple]:
    loaded = pulse.load(text, entry="kernel", qudits=system.qudits[: program.qudits])
    return sorted(
        (e["kind"], e["line"], e["start_cycles"], e["duration_cycles"], tuple(e["iteration"]))
        for e in loaded.export_to_controller()["events"]
        if e["kind"] in ("drive", "readout", "wait", "frame_update")
    )


def compare(program: Program, policy: str, system) -> str:
    """Compares *program* under *policy*; how closely it matched."""
    text = program.text("kept")
    kept = scheduled(text, policy)
    # The calls stay calls (a loop's first round may be scheduled apart, with
    # calls of its own): no operation of a gate is written where it is
    # applied.
    assert kept.count("pulse.call @") >= text.count("pulse.call @")
    for op in ("pulse.drive ", "pulse.readout ", "pulse.wait ", "pulse.schedule_block"):
        assert kept.count(op) == text.count(op)
    with_calls = events(kept, program, system)
    assert with_calls
    if with_calls == events(scheduled(program.text("in_place"), policy), program, system):
        return "equal"
    assert in_a_loop(kept)
    return "kept whole"


@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("part", range(6))
def test_a_program_schedules_as_its_gates_written_out(policy, part, system):
    for index in range(part, len(PROGRAMS), 6):
        compare(PROGRAMS[index], policy, system)


def test_the_programs_cover_what_they_are_for():
    rolled = [p for p in PROGRAMS if any(trips for trips, _ in p.runs)]
    assert len(PROGRAMS) == 150
    assert 40 < sum(p.rigid for p in PROGRAMS) < 110
    assert len(rolled) > 50
    assert any(p.measured is not None for p in PROGRAMS)
    used = {key for p in PROGRAMS for _, steps in p.runs for key, _, _ in steps}
    assert used == {"x", "h", "y", "rz", "cx", "cx_tuned", "cz"}


def test_a_kept_call_costs_the_same_whatever_its_definition_holds(system):
    """The scheduled module grows per call by the call alone."""
    program = PROGRAMS[0]
    text = program.text("kept")
    kept = scheduled(text, "asap")
    for name in ("x", "twice", "cx", "cx_tuned", "late", "h"):
        assert kept.count(f"func.func private @{name}(") == text.count(
            f"func.func private @{name}("
        )
    assert kept.count("pulse.drive ") == text.count("pulse.drive ")


def _nodes(nodes) -> int:
    return sum(_nodes(node[1]) if len(node) == 2 else 1 for node in nodes)


@pytest.mark.parametrize("policy", POLICIES)
def test_the_schedule_read_through_calls_is_the_written_out_schedule(policy, system):
    """The event tree of a module with calls holds each called function
    once, and its reader gives the events, in the order, that the program
    with every call written out gives."""
    for program in PROGRAMS[::5]:
        module = native.MLIRPipeline().parse_to_module(program.text("kept"))
        module.schedule(policy, **(LIMITS if "rcp" in policy else {}))
        nodes, definitions, qudits = tree = module.event_tree(10_000)
        text = module.print()
        # Besides each function, a call that states op_starts has nodes of
        # its own, under its function's name and "#".
        functions = {name: d for name, d in definitions.items() if "#" not in name}
        assert set(functions) == {
            line.split("@")[1].split("(")[0]
            for line in text.splitlines()
            if line.startswith("  func.func private @")
        }
        assert {name.split("#")[0] for name in definitions} == set(functions)
        # A node per operation of the module's text, however often it runs.
        timed = sum(text.count(f"= pulse.{op} ") for op in ("drive", "readout", "wait"))
        assert _nodes(nodes) + sum(_nodes(d) for d in functions.values()) == timed + text.count(
            "pulse.call @"
        )
        kept = schedule_of(tree, ScheduledEvent)
        assert type(kept) is CallSchedule
        loaded = pulse.load(text, entry="kernel", qudits=system.qudits[: program.qudits])
        # The module as scheduled names no qudit of a system yet: its lines
        # are those of the entry's arguments.
        assert set(qudits) == {-1}
        written = [dataclasses.replace(event, qudit=-1) for event in loaded.schedule]
        assert len(kept) == len(written)
        assert list(kept) == written
        for index in (0, len(written) // 2, -1):
            assert kept[index] == written[index]
        assert kept[1:5] == written[1:5]
        assert kept.latest_end() == max(event.end for event in written)
        assert kept.latest_end(timed_only=True) == kept.latest_end()


LENGTH_ALONE = """
module {
  func.func @states_a_length(%q: !pulse.qudit) attributes {pulse.length_cycles = 40 : i64} {
    %d, %t = pulse.get_drive_line %q : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %n = arith.constant 40 : i64
    %amp = arith.constant 0.25 : f64
    %zero = arith.constant 0.0 : f64
    %w = pulse.square %n, %amp, %zero : i64, f64, f64 -> !pulse.waveform
    %d1, %t1 = pulse.drive %d, %w, %t : !pulse.drive_line, !pulse.waveform, !pulse.tone
        -> !pulse.drive_line, !pulse.tone
    return
  }
}
"""


@pytest.mark.parametrize("policy", POLICIES)
def test_a_module_without_calls_is_scheduled_whatever_was_parsed_before(policy):
    """What the passes do with a module depends on that module alone: a
    function that states a length and that no call runs is scheduled like
    any other, also after a module with calls was scheduled in the process."""
    scheduled(PROGRAMS[0].text("kept"), policy)
    module = native.MLIRPipeline().parse_to_module(LENGTH_ALONE)
    module.schedule(policy, **(LIMITS if "rcp" in policy else {}))
    text = module.print()
    assert "pulse.schedule_state = #pulse.schedule_state<timed>" in text
    assert "<{duration_cycles = 40 : i64, start_cycles = 0 : i64}>" in text
    for pipeline in (["pulse-schedule-asap"], ["pulse-schedule-alap"], ["pulse-schedule-rcp"]):
        again = native.MLIRPipeline().parse_to_module(LENGTH_ALONE)
        again.run_passes(pipeline)
        assert "<{duration_cycles = 40 : i64, start_cycles = 0 : i64}>" in again.print()


def _many_callers(definitions: int = 12, callers: int = 96) -> str:
    """Definitions with constants nothing reads, and functions that call
    them: what a clean-up pass rewrites while the callers are scheduled."""
    d, t = "!pulse.drive_line", "!pulse.tone"
    lines = ["module {"]
    for k in range(definitions):
        lines += [
            f"  func.func private @g{k}(%d: {d}, %t: {t}) -> ({d}, {t}) attributes"
            " {pulse.length_cycles = 40 : i64, pulse.schedule_state ="
            " #pulse.schedule_state<timed>} {",
            "    %n = arith.constant 40 : i64",
            *(f"    %dead{j} = arith.constant {j} : i64" for j in range(40)),
            "    %amp = arith.constant 0.25 : f64",
            "    %zero = arith.constant 0.0 : f64",
            "    %w = pulse.square %n, %amp, %zero : i64, f64, f64 -> !pulse.waveform",
            "    %d1, %t1 = pulse.drive %d, %w, %t <{duration_cycles = 40 : i64, start_cycles ="
            f" 0 : i64}}> : {d}, !pulse.waveform, {t} -> {d}, {t}",
            f"    return %d1, %t1 : {d}, {t}",
            "  }",
        ]
    for c in range(callers):
        lines += [
            f"  func.func @caller{c}(%q: !pulse.qudit) {{",
            f"    %a0, %t0 = pulse.get_drive_line %q : (!pulse.qudit) -> ({d}, {t})",
        ]
        for step in range(6):
            lines.append(
                f"    %a{step + 1}, %t{step + 1} = pulse.call @g{(c + step) % definitions}"
                f"(%a{step}, %t{step}) : ({d}, {t}) -> ({d}, {t})"
            )
        lines += ["    return", "  }"]
    return "\n".join([*lines, "}", ""])


def test_calls_are_placed_while_other_passes_run_on_the_functions():
    """A pass on each function may run on the module's threads before the
    schedule pass: the schedule pass places calls on the module, when no
    other pass runs, and every run gives the same module. Nested with a
    function pass it refuses the calls, on every run."""
    import shutil
    import subprocess
    from pathlib import Path

    driver = Path(pulse.__file__).parent.parent.parent / "bin" / "cudaq-pulse-opt"
    found = str(driver) if driver.exists() else shutil.which("cudaq-pulse-opt")
    if found is None:
        pytest.skip("cudaq-pulse-opt is neither in the build tree nor on PATH")
    text = _many_callers()

    def run(pipeline: str):
        return subprocess.run(
            [found, f"--pass-pipeline=builtin.module({pipeline})"],
            input=text,
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )

    outputs = set()
    for _ in range(30):
        result = run("func.func(canonicalize),pulse-schedule-asap")
        assert result.returncode == 0, result.stderr[-2000:]
        outputs.add(result.stdout)
    assert len(outputs) == 1
    placed = outputs.pop()
    assert placed.count("pulse.call @") == 96 * 6
    assert placed.count("start_cycles = 200 : i64") == 96
    # The function pass ran too: the constants nothing reads are gone.
    assert placed.split("func.func @caller0")[0].count("arith.constant") == 12 * 3
    for _ in range(30):
        result = run("func.func(canonicalize,pulse-schedule-asap)")
        assert result.returncode == 1, (result.returncode, result.stderr[-2000:])
        assert "was run on this function alone and places no pulse.call" in result.stderr


def test_the_tree_of_sites_refuses_a_module_with_calls(system):
    """The tree the idle windows and the attribute readers take has no node
    for a call: it refuses a module that holds calls, and reads it once the
    calls are written out."""
    module = scheduled_module = native.MLIRPipeline().parse_to_module(PROGRAMS[0].text("kept"))
    module.schedule("asap")
    with pytest.raises(RuntimeError, match="site_tree: the module holds pulse.call operations"):
        scheduled_module.site_tree()
    module.run_passes(["pulse-expand-calls"])
    assert "pulse.call" not in module.print()
    assert module.site_tree()


_D, _T, _R = "!pulse.drive_line", "!pulse.tone", "!pulse.readout_line"
_TIMED = "pulse.schedule_state = #pulse.schedule_state<timed>"
_DRIVES = f"{_D}, !pulse.waveform, {_T} -> {_D}, {_T}"
_SQUARE = "i64, f64, f64 -> !pulse.waveform"


def _square(name: str, cycles: int) -> str:
    return (
        f"    %n{name} = arith.constant {cycles} : i64\n"
        f"    %a{name} = arith.constant 0.25 : f64\n"
        f"    %z{name} = arith.constant 0.0 : f64\n"
        f"    %w{name} = pulse.square %n{name}, %a{name}, %z{name} : {_SQUARE}\n"
    )


def _at(start: int, cycles: int) -> str:
    return f"<{{duration_cycles = {cycles} : i64, start_cycles = {start} : i64}}>"


X40 = (
    f"  func.func private @x(%d: {_D}, %t: {_T}) -> ({_D}, {_T}) attributes"
    f" {{pulse.length_cycles = 40 : i64, {_TIMED}}} {{\n"
    + _square("", 40)
    + f"    %d1, %t1 = pulse.drive %d, %w, %t {_at(0, 40)} : {_DRIVES}\n"
    f"    return %d1, %t1 : {_D}, {_T}\n  }}\n"
)
# A function that only changes a tone: it lasts no time.
RZ = (
    f"  func.func private @rz(%d: {_D}, %t: {_T}) -> ({_D}, {_T}) attributes"
    f" {{pulse.length_cycles = 0 : i64, {_TIMED}}} {{\n"
    "    %p = arith.constant 0.5 : f64\n"
    f"    %t1 = pulse.shift_phase %t, %p {_at(0, 0)} : {_T}, f64 -> {_T}\n"
    f"    return %d, %t1 : {_D}, {_T}\n  }}\n"
)


def _rounds_of_x_and_rz(rounds: int) -> str:
    return (
        "module {\n" + X40 + RZ + "  func.func @kernel(%q: !pulse.qudit, %other: !pulse.qudit) {\n"
        f"    %a, %at = pulse.get_drive_line %q : (!pulse.qudit) -> ({_D}, {_T})\n"
        f"    %b, %bt = pulse.get_drive_line %other : (!pulse.qudit) -> ({_D}, {_T})\n"
        "    %c0 = arith.constant 0 : index\n    %c1 = arith.constant 1 : index\n"
        f"    %cn = arith.constant {rounds} : index\n"
        f"    %out:4 = scf.for %i = %c0 to %cn step %c1 iter_args(%l = %a, %lt = %at, %m = %b,"
        f" %mt = %bt) -> ({_D}, {_T}, {_D}, {_T}) {{\n"
        f"      %x:2 = pulse.call @x(%l, %lt) : ({_D}, {_T}) -> ({_D}, {_T})\n"
        f"      %z:2 = pulse.call @rz(%x#0, %x#1) : ({_D}, {_T}) -> ({_D}, {_T})\n"
        # A change on a tone whose line the loop leaves alone.
        f"      %y:2 = pulse.call @rz(%m, %mt) : ({_D}, {_T}) -> ({_D}, {_T})\n"
        f"      scf.yield %z#0, %z#1, %y#0, %y#1 : {_D}, {_T}, {_D}, {_T}\n"
        "    }\n    return\n  }\n}\n"
    )


@pytest.mark.parametrize("policy", POLICIES)
def test_a_call_that_only_changes_a_tone_waits_for_the_tone_and_the_loop_stays_rolled(policy):
    """A function that only changes a tone lasts no time. Its call starts
    where the tone is free: after the pulse before it on that tone, in every
    round; and no later than what follows it on the tone. The loop is kept
    rolled whatever its number of rounds, also with a call whose tone
    nothing in the loop drives: its change moves by the round, as written
    out."""
    sizes = []
    for rounds in (5, 4000):
        text = scheduled(_rounds_of_x_and_rz(rounds), policy)
        kernel = text[text.index("func.func @kernel(") :]
        assert kernel.count("pulse.call @") == 3
        assert kernel.count("scf.for") == 1
        calls = re.findall(r"pulse\.call @(\w+)\(.*?\) <\{(.*?)\}>", kernel)
        assert calls[0] == (
            "x",
            "duration_cycles = 40 : i64, period_cycles = array<i64: 40>, start_cycles = 0 : i64",
        )
        assert calls[1] == (
            "rz",
            "duration_cycles = 0 : i64, period_cycles = array<i64: 40>, start_cycles = 40 : i64",
        )
        assert calls[2] == (
            "rz",
            "duration_cycles = 0 : i64, period_cycles = array<i64: 40>, start_cycles = 0 : i64",
        )
        sizes.append(len(text))
    assert sizes[1] < sizes[0] + 16


_LINES = f"{_D}, {_T}, {_D}, {_T}"
# A function that changes its second tone and hands both lines on untouched.
PHASE_OF_THE_SECOND = (
    f"  func.func private @pz(%a: {_D}, %at: {_T}, %b: {_D}, %bt: {_T}) -> ({_LINES}) attributes"
    f" {{pulse.length_cycles = 0 : i64, {_TIMED}}} {{\n"
    "    %p = arith.constant 0.5 : f64\n"
    f"    %bt1 = pulse.set_phase %bt, %p {_at(0, 0)} : {_T}, f64 -> {_T}\n"
    f"    return %a, %at, %b, %bt1 : {_LINES}\n  }}\n"
)


def _rounds_that_change_an_idle_tone(rounds: int) -> str:
    """Each round changes, through a call, a tone that nothing drives on,
    drives the other line, and syncs the two lines: every line moves by the
    round, and so does the change, as written out."""
    return (
        "module {\n"
        + X40
        + PHASE_OF_THE_SECOND
        + "  func.func @kernel(%q: !pulse.qudit, %other: !pulse.qudit) {\n"
        f"    %a, %at = pulse.get_drive_line %q : (!pulse.qudit) -> ({_D}, {_T})\n"
        f"    %b, %bt = pulse.get_drive_line %other : (!pulse.qudit) -> ({_D}, {_T})\n"
        "    %c0 = arith.constant 0 : index\n    %c1 = arith.constant 1 : index\n"
        f"    %cn = arith.constant {rounds} : index\n"
        f"    %out:4 = scf.for %i = %c0 to %cn step %c1 iter_args(%l = %a, %lt = %at, %m = %b,"
        f" %mt = %bt) -> ({_LINES}) {{\n"
        f"      %z:4 = pulse.call @pz(%l, %lt, %m, %mt) : ({_LINES}) -> ({_LINES})\n"
        f"      %x:2 = pulse.call @x(%z#0, %z#1) : ({_D}, {_T}) -> ({_D}, {_T})\n"
        f"      %s:2 = pulse.sync %x#0, %z#2 : {_D}, {_D} -> {_D}, {_D}\n"
        f"      scf.yield %s#0, %x#1, %s#1, %z#3 : {_LINES}\n"
        "    }\n    return\n  }\n}\n"
    )


@pytest.mark.parametrize("policy", POLICIES)
def test_a_loop_stays_rolled_with_a_call_that_changes_an_idle_tone(policy):
    """A call that changes only a tone the rounds drive nothing on moves by
    the round, as its change written out does. The loop is kept rolled,
    with each call written once, whatever its number of rounds."""
    sizes = []
    for rounds in (7, 4000):
        text = scheduled(_rounds_that_change_an_idle_tone(rounds), policy)
        kernel = text[text.index("func.func @kernel(") :]
        assert kernel.count("pulse.call @") == 2
        assert kernel.count("scf.for") == 1
        calls = dict(re.findall(r"pulse\.call @(\w+)\(.*?\) <\{(.*?)\}>", kernel))
        assert calls["pz"] == (
            "duration_cycles = 0 : i64, period_cycles = array<i64: 40>, start_cycles = 0 : i64"
        )
        assert calls["x"] == (
            "duration_cycles = 40 : i64, period_cycles = array<i64: 40>, start_cycles = 0 : i64"
        )
        sizes.append(len(text))
    assert sizes[1] < sizes[0] + 16


def _readout_beside_a_drive(rounds: int) -> str:
    """Each round reads one line out through a call that hands two drive
    lines on untouched, and drives one of them: the two repeat apart."""
    types = f"{_R}, {_T}, {_D}, {_T}, {_D}, {_T}"
    return (
        "module {\n"
        f"  func.func private @ro(%r: {_R}, %rt: {_T}, %d: {_D}, %dt: {_T}, %e: {_D}, %et: {_T})"
        f" -> ({types}) attributes {{pulse.length_cycles = 40 : i64, {_TIMED}}} {{\n"
        + _square("", 40)
        + f"    %r1, %rt1, %m = pulse.readout %r, %w, %rt, iq {_at(0, 40)} : {_R}, !pulse.waveform,"
        f" {_T} -> {_R}, {_T}, !pulse.measurement\n"
        f"    return %r1, %rt1, %d, %dt, %e, %et : {types}\n  }}\n"
        "  func.func @kernel(%q0: !pulse.qudit, %q1: !pulse.qudit) {\n"
        f"    %a, %at = pulse.get_drive_line %q0 : (!pulse.qudit) -> ({_D}, {_T})\n"
        f"    %b, %bt = pulse.get_drive_line %q1 : (!pulse.qudit) -> ({_D}, {_T})\n"
        f"    %r, %rt = pulse.get_readout_line %q0 : (!pulse.qudit) -> ({_R}, {_T})\n"
        "    %c0 = arith.constant 0 : index\n    %c1 = arith.constant 1 : index\n"
        f"    %cn = arith.constant {rounds} : index\n"
        f"    %out:6 = scf.for %i = %c0 to %cn step %c1 iter_args(%l = %a, %lt = %at, %m = %b,"
        f" %mt = %bt, %s = %r, %st = %rt) -> ({_D}, {_T}, {_D}, {_T}, {_R}, {_T}) {{\n"
        f"      %c:6 = pulse.call @ro(%s, %st, %m, %mt, %l, %lt) : ({types}) -> ({types})\n"
        + _square("k", 24).replace("    ", "      ")
        + f"      %m1, %mt1 = pulse.drive %c#2, %wk, %c#3 : {_DRIVES}\n"
        f"      scf.yield %c#4, %c#5, %m1, %mt1, %c#0, %c#1 : {_D}, {_T}, {_D}, {_T}, {_R}, {_T}\n"
        "    }\n    return\n  }\n}\n"
    )


@pytest.mark.parametrize("policy", POLICIES)
def test_a_loop_whose_lines_repeat_apart_stays_rolled_with_a_call_in_it(policy):
    """A call hands on the lines its function does not wait for; they repeat
    at their own period, and the loop is not written out round by round."""
    for rounds in (5, 4000):
        text = scheduled(_readout_beside_a_drive(rounds), policy)
        kernel = text[text.index("func.func @kernel(") :]
        assert kernel.count("pulse.call @") == 1
        assert kernel.count("= pulse.drive ") == 1
        assert kernel.count("scf.for") == 1
        assert "pulse.call @ro(" in kernel and "period_cycles = array<i64: 40>" in kernel
        assert "period_cycles = array<i64: 24>" in kernel
        assert len(text) < 4000


PAIR = (
    f"  func.func private @pair(%a: {_D}, %at: {_T}, %b: {_D}, %bt: {_T})"
    f" -> ({_D}, {_T}, {_D}, {_T})"
    f" attributes {{pulse.length_cycles = 40 : i64, {_TIMED}}} {{\n"
    + _square("p", 40)
    + f"    %a1, %at1 = pulse.drive %a, %wp, %at {_at(0, 40)} : {_DRIVES}\n"
    f"    %b1, %bt1 = pulse.drive %b, %wp, %bt {_at(0, 40)} : {_DRIVES}\n"
    f"    return %a1, %at1, %b1, %bt1 : {_D}, {_T}, {_D}, {_T}\n  }}\n"
)
LONG_THEN_PAIR = (
    "module {\n"
    + PAIR
    + f"  func.func private @long(%d: {_D}, %t: {_T}) -> ({_D}, {_T}) attributes"
    f" {{pulse.length_cycles = 64 : i64, {_TIMED}}} {{\n"
    + _square("", 64)
    + f"    %d1, %t1 = pulse.drive %d, %w, %t {_at(0, 64)} : {_DRIVES}\n"
    f"    return %d1, %t1 : {_D}, {_T}\n  }}\n"
    "  func.func @kernel(%q0: !pulse.qudit, %q1: !pulse.qudit, %q2: !pulse.qudit) {\n"
    f"    %a, %at = pulse.get_drive_line %q0 : (!pulse.qudit) -> ({_D}, {_T})\n"
    f"    %b, %bt = pulse.get_drive_line %q1 : (!pulse.qudit) -> ({_D}, {_T})\n"
    f"    %c, %ct = pulse.get_drive_line %q2 : (!pulse.qudit) -> ({_D}, {_T})\n"
    f"    %x:2 = pulse.call @long(%a, %at) : ({_D}, {_T}) -> ({_D}, {_T})\n"
    f"    %y:4 = pulse.call @pair(%b, %bt, %c, %ct) : ({_D}, {_T}, {_D}, {_T})"
    f" -> ({_D}, {_T}, {_D}, {_T})\n"
    "    return\n  }\n}\n"
)


def _most_at_once(module, kind: str) -> int:
    """The most operations of *kind* a scheduled module without calls has
    at one instant."""
    edges = []
    for name, _, _, start, cycles in module.events():
        if name == kind and cycles > 0:
            edges += [(start, 1), (start + cycles, -1)]
    most = now = 0
    for _, step in sorted(edges):
        now += step
        most = max(most, now)
    return most


@pytest.mark.parametrize("policy", ("rcp", "alap_rcp"))
def test_a_calls_drives_take_lanes_as_written_in_place(policy):
    """With two drives at once, a call of a function that drives two lines
    together, beside a drive that holds one lane, is placed as its drives
    written in place: one takes the free lane at once, the other the lane
    the long drive frees, and the call states their starts (op_starts)
    rather than waiting for two free lanes. With one drive at once the
    call runs the function's copy under that limit, its drives one after
    the other."""
    module = native.MLIRPipeline().parse_to_module(LONG_THEN_PAIR)
    module.schedule(policy, max_drives=2, max_readouts=1)
    text = module.print()
    pair = re.search(r"pulse\.call @pair\(.*", text)
    assert pair and "op_starts" in pair.group(0)
    module.run_passes(["pulse-verify", "pulse-expand-calls"])
    assert _most_at_once(module, "drive") == 2
    copied = native.MLIRPipeline().parse_to_module(LONG_THEN_PAIR)
    copied.schedule(policy, max_drives=1, max_readouts=1)
    text = copied.print()
    assert "pulse.call @pair.limit1.1(" in text
    assert "func.func private @pair.limit1.1(" in text
    copied.run_passes(["pulse-verify", "pulse-expand-calls"])
    assert _most_at_once(copied, "drive") == 1


def _two_drives(name: str, first: str, second: str, length: int) -> str:
    """A function of two lines with one drive on each, written in the order
    given: each is (line, start, cycles)."""
    drives = ""
    for line, start, cycles in (first, second):
        drives += _square(line, cycles)
        drives += (
            f"    %{line}1, %{line}t1 = pulse.drive %{line}, %w{line}, %{line}t"
            f" {_at(start, cycles)} : {_DRIVES}\n"
        )
    return (
        f"  func.func private @{name}(%a: {_D}, %at: {_T}, %b: {_D}, %bt: {_T}) -> ({_LINES})"
        f" attributes {{pulse.length_cycles = {length} : i64, {_TIMED}}} {{\n"
        + drives
        + f"    return %a1, %at1, %b1, %bt1 : {_LINES}\n  }}\n"
    )


def _a_drive_then_a_call(cycles: int, called: str) -> str:
    """A drive of *cycles* on one line through a call, then a call of the
    function *called* on two other lines."""
    return (
        "module {\n"
        + called
        + f"  func.func private @held(%d: {_D}, %t: {_T}) -> ({_D}, {_T}) attributes"
        f" {{pulse.length_cycles = {cycles} : i64, {_TIMED}}} {{\n"
        + _square("", cycles)
        + f"    %d1, %t1 = pulse.drive %d, %w, %t {_at(0, cycles)} : {_DRIVES}\n"
        f"    return %d1, %t1 : {_D}, {_T}\n  }}\n"
        "  func.func @kernel(%q0: !pulse.qudit, %q1: !pulse.qudit, %q2: !pulse.qudit) {\n"
        f"    %a, %at = pulse.get_drive_line %q0 : (!pulse.qudit) -> ({_D}, {_T})\n"
        f"    %b, %bt = pulse.get_drive_line %q1 : (!pulse.qudit) -> ({_D}, {_T})\n"
        f"    %c, %ct = pulse.get_drive_line %q2 : (!pulse.qudit) -> ({_D}, {_T})\n"
        f"    %x:2 = pulse.call @held(%c, %ct) : ({_D}, {_T}) -> ({_D}, {_T})\n"
        f"    %y:4 = pulse.call @two(%a, %at, %b, %bt) : ({_LINES}) -> ({_LINES})\n"
        "    return\n  }\n}\n"
    )


def _starts_under_two_lanes(text: str, policy: str = "rcp") -> dict[str, int]:
    module = native.MLIRPipeline().parse_to_module(text)
    module.schedule(policy, max_drives=2, max_readouts=1)
    starts = re.findall(r"pulse\.call @(\w+)\(.*?start_cycles = (\d+)", module.print())
    module.run_passes(["pulse-verify", "pulse-expand-calls"])
    assert _most_at_once(module, "drive") == 2
    return {name: int(start) for name, start in starts}


def test_the_pulses_of_a_call_take_lanes_by_their_start():
    """A function may write its later drive first. Its call takes a lane for
    the drive that starts first, then one for the later drive: here the
    later drive starts after the lane held from before comes free, and the
    call starts at 0. Taken in the order written, the early drive would
    find that lane held and the call would wait for it."""
    late_first = _two_drives("two", ("b", 40, 10), ("a", 0, 50), 50)
    starts = _starts_under_two_lanes(_a_drive_then_a_call(30, late_first))
    assert starts == {"held": 0, "two": 0}
    # The same function with its drives written by start is placed alike.
    by_start = _two_drives("two", ("a", 0, 50), ("b", 40, 10), 50)
    assert _starts_under_two_lanes(_a_drive_then_a_call(30, by_start)) == starts


@pytest.mark.parametrize("policy", ("rcp", "alap_rcp"))
def test_a_lane_a_call_holds_itself_is_not_one_it_waits_for(policy):
    """A function whose second drive starts before its first ends needs two
    lanes at once. With one lane held from before for 1000 cycles, the
    call is placed as its drives written in place: the first takes the free
    lane, the second the same lane once the first is done, and the call
    states those starts; it does not wait for the lane held from before."""
    overlapping = _two_drives("two", ("a", 0, 50), ("b", 40, 20), 60)
    text = _a_drive_then_a_call(1000, overlapping)
    starts = _starts_under_two_lanes(text, policy)
    assert starts["two"] < 960, starts
    module = native.MLIRPipeline().parse_to_module(text)
    module.schedule(policy, max_drives=2, max_readouts=1)
    two = re.search(r"pulse\.call @two\(.*", module.print())
    assert two and "op_starts" in two.group(0)


@pytest.mark.parametrize("policy", ("rcp", "alap_rcp"))
@pytest.mark.parametrize("drives", (1, 2))
def test_kept_calls_keep_the_resource_limits(policy, drives):
    """No generated program has more drives or readouts at once than may
    run at once, with its gates as calls."""
    for program in PROGRAMS[::3]:
        module = native.MLIRPipeline().parse_to_module(program.text("kept"))
        module.schedule(policy, max_drives=drives, max_readouts=1)
        module.run_passes(["pulse-expand-calls"])
        assert _most_at_once(module, "drive") <= drives
        assert _most_at_once(module, "readout") <= 1


# Rounds of rounds with a call in each (calls_in_rounds_of_rounds): a line
# that goes through both loops untouched, so that both carry lines that do
# not move alike; an inner loop whose lines all move alike; three loops.
ROUNDS_OF_ROUNDS = {
    "a line idle through both": {},
    "inner lines move alike": {"idle_through_inner": False},
    "three loops": {"middle": 6},
    # The inner loop reads a value the round around it has before the loop,
    # so its first round is simulated apart from its last ones.
    "three loops, the inner reads from before it": {"middle": 6, "reads_before": True},
    "three loops, the inner reads from before it, lines alike": {
        "middle": 6,
        "reads_before": True,
        "idle_through_inner": False,
    },
}


@pytest.mark.parametrize("drives", (2, 3))
@pytest.mark.parametrize("outer", (3, 4, 5, 1000))
@pytest.mark.parametrize("shape", ROUNDS_OF_ROUNDS)
def test_a_call_in_rounds_of_rounds_starts_no_earlier_than_time_zero(shape, outer, drives):
    """Placed from the end under resource limits, with calls in rounds of
    rounds and after them, no operation starts before time zero, and the
    lanes are used up to the limit. (A schedule from the end that would
    start the first round before time zero, and the pass's refusal to write
    it, are in schedule_rcp_alap_nested_loops_from_time_zero.mlir.)"""
    program = calls_in_rounds_of_rounds(outer, **ROUNDS_OF_ROUNDS[shape])
    module = native.MLIRPipeline().parse_to_module(program)
    module.schedule("alap_rcp", max_drives=drives, max_readouts=1)
    assert "start_cycles = -" not in module.print()
    module.run_passes(["pulse-verify"])
    if outer <= 5:
        module.run_passes(["pulse-expand-calls"])
        assert _most_at_once(module, "drive") == drives
        assert min(start for _, _, _, start, _ in module.events()) >= 0


def test_the_operations_of_a_called_function_are_numbered_by_its_line_arguments():
    """In the tree of a module with calls an operation of a called function
    carries the place of its line among the function's line arguments,
    however many operations the line has before it: here the second line
    has two drives, the third a wait, the first the last drive."""
    module = native.MLIRPipeline().parse_to_module(calls_in_rounds_of_rounds(3))
    module.schedule("asap")
    _, definitions, qudits = module.event_tree(0)
    assert len(qudits) == 4
    assert [(node[0], node[1], node[3]) for node in definitions["three"]] == [
        ("drive", 1, 0),
        ("drive", 1, 16),
        ("wait", 2, 0),
        ("drive", 0, 0),
    ]
    assert [(node[0], node[1]) for node in definitions["one"]] == [("drive", 0)]


def _four_qudits(control_system):
    from cudaq_pulse.quantum_systems import PhysicalQudit

    qudits = {
        i: PhysicalQudit(i, 4.6e9 + 7.0e7 * i, 40.0, 20.0, anharmonicity_hz=-2.1e8)
        for i in range(4)
    }
    return pulse.quantum_system(
        name="four", qudits=qudits, clock_ghz=2.0, control_system=control_system
    )


def _controller(qudits, **options):
    return pulse.Controller(drive_lines=qudits, readout_lines=qudits, max_amplitude=1.0, **options)


@pulse.kernel
def loops_in_a_measured_arm(q0, q1, q2, q3):
    a, c, r = get_drive_line(q0), get_drive_line(q2), get_readout_line(q0)
    m = readout(r, square(16, 0.05))
    if m:
        for _ in range(3):
            for _ in range(4):
                drive(c, square(8, 0.1))
                drive(a, square(24, 0.2))


@pulse.kernel
def loops_in_an_arm_in_an_arm(q0, q1, q2, q3):
    a, d = get_drive_line(q0), get_drive_line(q3)
    r, s = get_readout_line(q0), get_readout_line(q2)
    m = readout(r, square(40, 0.05))
    if m:
        m2 = readout(s, square(24, 0.05))
        if m2:
            for _ in range(3):
                for _ in range(4):
                    readout(s, square(24, 0.05))
                sync(r, a)
    drive(d, square(24, 0.15))


def _two_controllers():
    return pulse.ControlSystem(
        controllers=[
            _controller([1, 3], feedback_latency_cycles=12),
            _controller([0, 2], peer_latency_cycles=24, clock_ghz=1.0),
        ],
        reference_clock_ghz=1.0,
    )


def _three_controllers():
    return pulse.ControlSystem(
        controllers=[
            _controller([0], feedback_latency_cycles=8, peer_latency_cycles={1: 20, 2: 60}),
            _controller(
                [1, 2], cycles_per_timestep=2, feedback_latency_cycles=0, peer_latency_cycles=36
            ),
            _controller([3], cycles_per_timestep=4, feedback_latency_cycles=24),
        ],
        reference_clock_ghz=2.0,
    )


@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize(
    "kernel, machine, late",
    [
        (loops_in_a_measured_arm, _two_controllers, ("drive", 1, 208, 8)),
        (loops_in_an_arm_in_an_arm, _three_controllers, ("drive", 1, 356, 24)),
    ],
    ids=["two controllers", "three controllers"],
)
def test_loops_in_a_measured_arm_on_several_controllers_are_scheduled_as_written_out(
    kernel, machine, late, policy
):
    """A loop in a kept loop in an arm that waits for a readout, on several
    controllers: kept, its operations start where the same rounds written
    out start. Under ``alap`` the operations of the controller that the
    answer reaches late start late, not at their earliest cycles."""
    system = _four_qudits(machine())
    events = []
    for threshold in (0, 10**6):
        lowered = pulse.compile(
            kernel, quantum_system=system, schedule=policy, passes=(), unroll_threshold=threshold
        ).lower(*system.qudits[:4])
        events.append(
            sorted((e.kind, e.line, e.start_cycles, e.duration_cycles) for e in lowered.schedule)
        )
    assert events[0] == events[1]
    if policy == "alap":
        assert late in events[0]


@pulse.kernel
def rounds_of_rounds_in_a_measured_arm(q0, q1, q2, q3):
    c, d, r = get_drive_line(q2), get_drive_line(q3), get_readout_line(q0)
    m = readout(r, square(16, 0.05))
    if m:
        for _ in range(3):
            for _ in range(3):
                drive(d, square(8, 0.15))
            wait(c, 4)


@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize(
    "machine",
    [
        lambda: None,
        lambda: pulse.ControlSystem(controllers=[_controller([0, 1, 2, 3])]),
        lambda: pulse.ControlSystem(
            controllers=[
                _controller([0, 1, 2, 3], feedback_latency_cycles=20, cycles_per_timestep=4)
            ],
            reference_clock_ghz=2.0,
        ),
    ],
    ids=["no controller", "one controller", "one controller with a feedback latency"],
)
def test_rounds_of_rounds_in_a_measured_arm_are_scheduled_as_written_out(machine, policy):
    """A loop of loops in an arm that waits for a readout, its outer round
    also on a line the inner loop leaves alone, on one controller or none:
    kept, it is scheduled as its rounds written out. Under ``alap`` the
    readout starts at 0 and the drives as late as the rounds allow; with a
    feedback latency every drive comes after the answer."""
    from cudaq_pulse.quantum_systems import PhysicalQudit

    qudits = {
        i: PhysicalQudit(i, 4.6e9 + 7.0e7 * i, 40.0, 20.0, anharmonicity_hz=-2.1e8)
        for i in range(4)
    }
    control_system = machine()
    options = {} if control_system is None else {"control_system": control_system}
    system = pulse.quantum_system(name="four", qudits=qudits, clock_ghz=2.0, **options)
    events = []
    for threshold in (0, 10**6):
        lowered = pulse.compile(
            rounds_of_rounds_in_a_measured_arm,
            quantum_system=system,
            schedule=policy,
            passes=(),
            unroll_threshold=threshold,
        ).lower(*system.qudits[:4])
        events.append(
            sorted((e.kind, e.line, e.start_cycles, e.duration_cycles) for e in lowered.schedule)
        )
    assert events[0] == events[1]
    readouts = [e for e in events[0] if e[0] == "readout"]
    assert len(readouts) == 1 and len(events[0]) == 1 + 9 + 3
    if policy in ("alap", "alap_rcp"):
        assert readouts[0][2] == 0


@pulse.kernel
def syncs_in_rounds_of_rounds_in_an_arm(q0, q1, q2, q3):
    a, b = get_drive_line(q0), get_drive_line(q1)
    c, d = get_drive_line(q2), get_drive_line(q3)
    r = get_readout_line(q0)
    drive(b, square(4, 0.15))
    m = readout(r, square(48, 0.05))
    if m:
        for _ in range(7):
            drive(d, square(4, 0.1))
            for _ in range(4):
                sync(c, r, a)
                sync(c, a)
                drive(a, square(8, 0.2))
            drive(b, square(12, 0.2))
            wait(a, 12)


@pulse.kernel
def a_loop_of_loops_whose_rounds_sync_a_line_after(q0, q1, q2, q3):
    b, c, d = get_drive_line(q1), get_drive_line(q2), get_drive_line(q3)
    r, s = get_readout_line(q0), get_readout_line(q2)
    drive(b, square(4, 0.15))
    drive(b, square(4, 0.1))
    m = readout(r, square(16, 0.05))
    if m:
        for _ in range(5):
            for _ in range(4):
                drive(d, square(8, 0.15))
            sync(s, c)
    drive(c, square(12, 0.1))


@pulse.kernel
def three_loops_deep_in_an_arm(q0, q1, q2, q3):
    b, d = get_drive_line(q1), get_drive_line(q3)
    r, s = get_readout_line(q0), get_readout_line(q2)
    m = readout(r, square(40, 0.05))
    if m:
        for _ in range(13):
            for _ in range(3):
                shift_phase(b.tone, 1.0)
                drive(d, square(12, 0.1))
                for _ in range(3):
                    readout(s, square(24, 0.05))
                    shift_phase(d.tone, 0.25)
                    drive(d, square(16, 0.2))


def _two_plain_controllers():
    return pulse.ControlSystem(controllers=[_controller([0, 1]), _controller([2, 3])])


@pytest.mark.parametrize(
    "kernel, machine",
    [
        (syncs_in_rounds_of_rounds_in_an_arm, _two_plain_controllers),
        (syncs_in_rounds_of_rounds_in_an_arm, _three_controllers),
        (a_loop_of_loops_whose_rounds_sync_a_line_after, _two_plain_controllers),
        (a_loop_of_loops_whose_rounds_sync_a_line_after, _three_controllers),
        (three_loops_deep_in_an_arm, _two_controllers),
        (three_loops_deep_in_an_arm, _three_controllers),
    ],
    ids=[
        "syncs in rounds of rounds, two controllers",
        "syncs in rounds of rounds, three controllers",
        "a sync after an inner loop, two controllers",
        "a sync after an inner loop, three controllers",
        "three loops deep, two controllers",
        "three loops deep, three controllers",
    ],
)
def test_rounds_an_inner_loop_leaves_out_start_each_controller_in_the_arm(kernel, machine):
    """Under ``alap`` on several controllers, a loop in a kept loop in a
    measured arm: the rounds the inner loop leaves out, their operations and
    their syncs, start each controller's part of the arm where the rounds
    written out start it, also two loops deep."""
    system = _four_qudits(machine())
    events = []
    for threshold in (0, 10**6):
        lowered = pulse.compile(
            kernel, quantum_system=system, schedule="alap", passes=(), unroll_threshold=threshold
        ).lower(*system.qudits[:4])
        events.append(
            sorted((e.kind, e.line, e.start_cycles, e.duration_cycles) for e in lowered.schedule)
        )
    assert events[0] == events[1]


@pulse.kernel
def loops_that_read_a_measurement_from_before_them(q0, q1, q2, q3):
    a, b = get_drive_line(q0), get_drive_line(q1)
    r, s = get_readout_line(q0), get_readout_line(q2)
    m0 = readout(r, square(16, 0.05))
    if m0:
        for _ in range(5):
            n = readout(s, square(16, 0.05))
            if n:
                wait(s, 4)
            for _ in range(5):
                for _ in range(4):
                    if n:
                        drive(a, square(4, 0.1))
            drive(b, square(12, 0.2))


def test_the_first_round_of_a_loop_simulated_apart_starts_its_controller_in_the_arm():
    """Under ``alap`` on two controllers, in a measured arm: the two inner
    loops read ``n``, measured before them, and so simulate their first round
    apart from the rest. The starts of that first round in the rounds they
    leave out keep their controller for the loop around, so each round's
    readout starts where the rounds written out start it."""
    system = _four_qudits(_two_controllers())
    events = []
    for threshold in (0, 10**6):
        lowered = pulse.compile(
            loops_that_read_a_measurement_from_before_them,
            quantum_system=system,
            schedule="alap",
            passes=(),
            unroll_threshold=threshold,
        ).lower(*system.qudits[:4])
        events.append(
            sorted((e.kind, e.line, e.start_cycles, e.duration_cycles) for e in lowered.schedule)
        )
    readouts = sorted(start for kind, _, start, _ in events[0] if kind == "readout")
    assert readouts[:5] == [0, 16, 96, 176, 256]
    assert events[0] == events[1]


def _loops_in_an_arm_after_a_wait(unroll_threshold: int):
    from tests.test_run_time_waits_across_controllers import when_it_comes

    @pulse.kernel(unroll_threshold=unroll_threshold)
    def loops_in_an_arm_after_a_wait(a, b):
        ra, da = get_readout_line(a), get_drive_line(a)
        rb, db = get_readout_line(b), get_drive_line(b)
        m = readout(ra, square(40, 0.1))
        if when_it_comes.submit([m]).result()[0]:
            drive(da, square(8, 0.1))
        n = readout(rb, square(40, 0.1))
        if n:
            for _ in range(3):
                for _ in range(4):
                    drive(db, square(8, 0.1))
                drive(da, square(8, 0.1))

    return loops_in_an_arm_after_a_wait


@pytest.mark.parametrize("policy", POLICIES)
def test_loops_in_an_arm_after_a_run_time_wait_on_another_controller_are_scheduled_as_written_out(
    policy,
):
    """An answer taken when it comes on the first of two controllers, then a
    loop of loops in an arm on the second controller's readout that drives on
    both: kept, its rounds start where the same rounds written out start, and
    the second controller's pulses start once it can know the wait ended
    (its peer latency and both start uncertainties: 11 cycles)."""
    from tests.test_run_time_waits_across_controllers import _SLOW, _device

    qpu = _device(False, **_SLOW)
    schedules = []
    for threshold in (0, 10**6):
        lowered = pulse.compile(
            _loops_in_an_arm_after_a_wait(threshold), quantum_system=qpu, schedule=policy, passes=()
        ).lower(qpu.qudits[0], qpu.qudits[2])
        assert ("scf.for" in lowered.mlir()) == (threshold == 0)
        schedules.append(lowered.schedule)
    assert schedules[0] == schedules[1]
    (answer,) = [e for e in schedules[0] if e.kind == "answer"]
    other = [e.start_cycles for e in schedules[0] if e.kind in ("drive", "readout") and e.line >= 2]
    assert len(other) == 1 + 12
    assert min(other) - (answer.start_cycles + answer.duration_cycles) >= 11


_TYPES = """!d = !pulse.drive_line
!r = !pulse.readout_line
!t = !pulse.tone
!w = !pulse.waveform
"""


def _waveform(name: str, cycles: int, amplitude: float = 0.2) -> str:
    return (
        f"%n{name} = arith.constant {cycles} : i64\n"
        f"%a{name} = arith.constant {amplitude} : f64\n"
        f"%z{name} = arith.constant 0.0 : f64\n"
        f"%w{name} = pulse.square %n{name}, %a{name}, %z{name} : i64, f64, f64 -> !w\n"
    )


def _ops(text: str) -> list[str]:
    """The kernel's operations, without value names, constants, shapes and
    the marks of the pass that places tone changes."""
    out = []
    for line in text[text.index("func.func @kernel(") :].splitlines():
        line = re.sub(r" \{pulse\.(unconsumed|carried|carried_in|exit_updates)[^}]*\}", "", line)
        line = re.sub(r"%[A-Za-z0-9_]+(#\d+)?(:\d+)?", "%", line).strip()
        if not re.match(r"% = (arith\.constant|pulse\.square|pulse\.duration_from_int)", line):
            out.append(line)
    return out


def _as_calls_and_in_place(kept: str, in_place: str, policy: str) -> tuple[str, list, list]:
    """*kept* (gates as calls) scheduled under *policy*, and the operations of
    it written out and of *in_place* (each gate written where it is applied)
    scheduled alike."""
    calls = scheduled(kept, policy)
    written = native.MLIRPipeline().parse_to_module(calls)
    written.run_passes(["pulse-expand-calls", "pulse-verify"])
    return calls, _ops(written.print()), _ops(scheduled(in_place, policy))


def _gate_loop_program(in_place: bool) -> str:
    """Three rounds of g1(q0, q2) and g1(q1, q0), then g1(q2, q1) and
    g0(q2, q1): g1 shifts the phase of its second qudit's tone and drives its
    first qudit for 24 cycles; g0 waits 32 cycles."""
    g1 = (
        "%p = arith.constant 0.5 : f64\n"
        "%u1 = pulse.shift_phase %u, %p{timing} : !t, f64 -> !t\n"
        + _waveform("g", 24)
        + "%d1, %t1 = pulse.drive %d, %wg, %t{drive} : !d, !w, !t -> !d, !t\n"
    )
    defs = ""
    if not in_place:
        defs = (
            "func.func private @g0(%d: !d, %t: !t, %e: !d, %u: !t) -> (!d, !t, !d, !t) "
            f"attributes {{pulse.length_cycles = 32 : i64, {_TIMED}}} {{\n"
            "%n = arith.constant 32 : i64\n"
            "%l = pulse.duration_from_int %n : (i64) -> !pulse.duration\n"
            "%d1 = pulse.wait %d, %l <{duration_cycles = 32 : i64, start_cycles = 0 : i64}>"
            " : (!d, !pulse.duration) -> !d\n"
            "return %d1, %t, %e, %u : !d, !t, !d, !t\n}\n"
            "func.func private @g1(%d: !d, %t: !t, %e: !d, %u: !t) -> (!d, !t, !d, !t) "
            f"attributes {{pulse.length_cycles = 24 : i64, {_TIMED}}} {{\n"
            + g1.format(
                timing=" <{duration_cycles = 0 : i64, start_cycles = 0 : i64}>",
                drive=" <{duration_cycles = 24 : i64, start_cycles = 0 : i64}>",
            )
            + "return %d1, %t1, %e, %u1 : !d, !t, !d, !t\n}\n"
        )
    names = iter(range(100))

    def gate(name: str, d: str, t: str, e: str, u: str) -> tuple[str, list[str]]:
        k = next(names)
        if not in_place:
            return (
                f"%c{k}:4 = pulse.call @{name}({d}, {t}, {e}, {u})"
                " : (!d, !t, !d, !t) -> (!d, !t, !d, !t)\n",
                [f"%c{k}#{i}" for i in range(4)],
            )
        if name == "g0":
            return (
                f"%n{k} = arith.constant 32 : i64\n"
                f"%l{k} = pulse.duration_from_int %n{k} : (i64) -> !pulse.duration\n"
                f"%x{k} = pulse.wait {d}, %l{k} : (!d, !pulse.duration) -> !d\n",
                [f"%x{k}", t, e, u],
            )
        return (
            f"%p{k} = arith.constant 0.5 : f64\n"
            f"%u{k} = pulse.shift_phase {u}, %p{k} : !t, f64 -> !t\n"
            + _waveform(str(k), 24)
            + f"%d{k}, %t{k} = pulse.drive {d}, %w{k}, {t} : !d, !w, !t -> !d, !t\n",
            [f"%d{k}", f"%t{k}", e, f"%u{k}"],
        )

    first, a = gate("g1", "%l0", "%s0", "%l2", "%s2")
    second, b = gate("g1", "%l1", "%s1", a[0], a[1])
    after, c = gate("g1", "%r#4", "%r#5", "%r#2", "%r#3")
    last, _ = gate("g0", *c)
    body = (
        "%r:6 = scf.for %i = %lo to %hi step %one iter_args("
        "%l0 = %q0d, %s0 = %q0t, %l1 = %q1d, %s1 = %q1t, %l2 = %q2d, %s2 = %q2t)"
        " -> (!d, !t, !d, !t, !d, !t) {\n"
        + first
        + second
        + f"scf.yield {b[2]}, {b[3]}, {b[0]}, {b[1]}, {a[2]}, {a[3]} : !d, !t, !d, !t, !d, !t\n}}\n"
    )
    return (
        _TYPES
        + defs
        + "func.func @kernel(%q0: !pulse.qudit, %q1: !pulse.qudit, %q2: !pulse.qudit) {\n"
        + "".join(
            f"%q{q}d, %q{q}t = pulse.get_drive_line %q{q} : (!pulse.qudit) -> (!d, !t)\n"
            for q in range(3)
        )
        + "%lo = arith.constant 0 : index\n%one = arith.constant 1 : index\n"
        + "%hi = arith.constant 3 : index\n"
        + body
        + after
        + last
        + "return\n}\n"
    )


@pytest.mark.parametrize("policy", POLICIES)
def test_a_call_whose_tone_change_a_loop_moves_apart_leaves_the_other_calls_in_place(policy):
    """Under "alap_rcp" the second call in the loop has its drive move by 48
    cycles a round and its phase change, written in place, by 32: that call's
    change keeps the place the schedule gave it beside its drive. The changes
    of every other call, in the loop's first round taken out of it and after
    the loop, are placed as written in place (at 0, 48 and 128 cycles), not
    beside their calls' drives."""
    calls, written, in_place = _as_calls_and_in_place(
        _gate_loop_program(False), _gate_loop_program(True), policy
    )
    if policy != "alap_rcp":
        assert written == in_place
        return
    outside = [
        [op for op in ops if "shift_phase" in op and "period_cycles" not in op]
        for ops in (written, in_place)
    ]
    assert outside[0] == outside[1]
    assert [re.search(r"start_cycles = (\d+)", op)[1] for op in outside[1]] == ["0", "48", "128"]
    rounds = [op for op in written if "period_cycles" in op and "shift_phase" in op]
    assert len(rounds) == 2


def _hands_on_program(in_place: bool) -> str:
    """Five rounds of: two rounds of an 8-cycle drive on q2 and g1, which
    waits 16 cycles on q2's readout line, syncs it with the drive line, and
    hands both tones on untouched; then g3, a 40-cycle drive on q2."""
    defs = ""
    if not in_place:
        defs = (
            "func.func private @g1(%d: !d, %t: !t, %r: !r, %u: !t) -> (!d, !t, !r, !t) "
            f"attributes {{pulse.length_cycles = 16 : i64, {_TIMED}}} {{\n"
            "%n = arith.constant 16 : i64\n"
            "%l = pulse.duration_from_int %n : (i64) -> !pulse.duration\n"
            "%r1 = pulse.wait %r, %l <{duration_cycles = 16 : i64, start_cycles = 0 : i64}>"
            " : (!r, !pulse.duration) -> !r\n"
            "%s:2 = pulse.sync %d, %r1 : !d, !r -> !d, !r\n"
            "return %s#0, %t, %s#1, %u : !d, !t, !r, !t\n}\n"
            "func.func private @g3(%d: !d, %t: !t) -> (!d, !t) "
            f"attributes {{pulse.length_cycles = 40 : i64, {_TIMED}}} {{\n"
            + _waveform("g", 40, 0.3)
            + "%d1, %t1 = pulse.drive %d, %wg, %t"
            " <{duration_cycles = 40 : i64, start_cycles = 0 : i64}>"
            " : !d, !w, !t -> !d, !t\n"
            "return %d1, %t1 : !d, !t\n}\n"
        )
        g1 = (
            "%c:4 = pulse.call @g1(%d1, %t1, %ir, %iu) : (!d, !t, !r, !t) -> (!d, !t, !r, !t)\n"
            "scf.yield %c#0, %c#1, %c#2, %c#3 : !d, !t, !r, !t\n"
        )
        g3 = "%e:2 = pulse.call @g3(%in#0, %in#1) : (!d, !t) -> (!d, !t)\n"
    else:
        g1 = (
            "%n = arith.constant 16 : i64\n"
            "%l = pulse.duration_from_int %n : (i64) -> !pulse.duration\n"
            "%r1 = pulse.wait %ir, %l : (!r, !pulse.duration) -> !r\n"
            "%s:2 = pulse.sync %d1, %r1 : !d, !r -> !d, !r\n"
            "scf.yield %s#0, %t1, %s#1, %iu : !d, !t, !r, !t\n"
        )
        g3 = (
            _waveform("g", 40, 0.3)
            + "%e:2 = pulse.drive %in#0, %wg, %in#1 : !d, !w, !t -> !d, !t\n"
        )
    return (
        _TYPES + defs + "func.func @kernel(%q2: !pulse.qudit) {\n"
        "%d, %t = pulse.get_drive_line %q2 : (!pulse.qudit) -> (!d, !t)\n"
        "%r, %u = pulse.get_readout_line %q2 : (!pulse.qudit) -> (!r, !t)\n"
        "%lo = arith.constant 0 : index\n%one = arith.constant 1 : index\n"
        "%two = arith.constant 2 : index\n%five = arith.constant 5 : index\n"
        "%out:4 = scf.for %i = %lo to %five step %one iter_args("
        "%od = %d, %ot = %t, %or = %r, %ou = %u) -> (!d, !t, !r, !t) {\n"
        "%in:4 = scf.for %j = %lo to %two step %one iter_args("
        "%id = %od, %it = %ot, %ir = %or, %iu = %ou) -> (!d, !t, !r, !t) {\n"
        + _waveform("k", 8, 0.15)
        + "%d1, %t1 = pulse.drive %id, %wk, %it : !d, !w, !t -> !d, !t\n"
        + g1
        + "}\n"
        + g3
        + "scf.yield %e#0, %e#1, %in#2, %in#3 : !d, !t, !r, !t\n}\n"
        "return\n}\n"
    )


@pytest.mark.parametrize("policy", POLICIES)
def test_a_call_that_hands_tones_on_through_rounds_written_out_is_placed_in_place(policy):
    """g1 hands both tones on untouched, to the next round of the inner loop
    and through it to the outer loop. The schedule passes write the inner
    loop's rounds out and take the outer loop's first round out of it: each
    call still finds the tones it takes there and is placed as written in
    place (its wait at 32 cycles into the outer loop's round), not as one
    unit at its function's timing."""
    calls, written, in_place = _as_calls_and_in_place(
        _hands_on_program(False), _hands_on_program(True), policy
    )
    assert written == in_place


def _wait_length_program(in_place: bool, cycles: int) -> str:
    """A 24-cycle drive on q1, then g(cycles): g waits the cycles it takes on
    q0 and drives q0 and q1 for 40 cycles, timed for a 16-cycle wait."""
    if in_place:
        return (
            _TYPES + "func.func @kernel(%q0: !pulse.qudit, %q1: !pulse.qudit) {\n"
            "%d, %t = pulse.get_drive_line %q0 : (!pulse.qudit) -> (!d, !t)\n"
            "%e, %u = pulse.get_drive_line %q1 : (!pulse.qudit) -> (!d, !t)\n"
            + _waveform("0", 24)
            + "%e1, %u1 = pulse.drive %e, %w0, %u : !d, !w, !t -> !d, !t\n"
            f"%k = arith.constant {cycles} : i64\n"
            "%l = pulse.duration_from_int %k : (i64) -> !pulse.duration\n"
            "%d1 = pulse.wait %d, %l : (!d, !pulse.duration) -> !d\n"
            + _waveform("1", 40)
            + "%d2, %t2 = pulse.drive %d1, %w1, %t : !d, !w, !t -> !d, !t\n"
            "%e2, %u2 = pulse.drive %e1, %w1, %u1 : !d, !w, !t -> !d, !t\n"
            "return\n}\n"
        )
    return (
        _TYPES
        + "func.func private @g(%n: i64, %d: !d, %t: !t, %e: !d, %u: !t) -> (!d, !t, !d, !t) "
        f"attributes {{pulse.length_cycles = 56 : i64, {_TIMED}}} {{\n"
        "%l = pulse.duration_from_int %n : (i64) -> !pulse.duration\n"
        "%d1 = pulse.wait %d, %l <{duration_cycles = 16 : i64, start_cycles = 0 : i64}>"
        " : (!d, !pulse.duration) -> !d\n"
        + _waveform("1", 40)
        + "%d2, %t2 = pulse.drive %d1, %w1, %t"
        " <{duration_cycles = 40 : i64, start_cycles = 16 : i64}>"
        " : !d, !w, !t -> !d, !t\n"
        "%e1, %u1 = pulse.drive %e, %w1, %u <{duration_cycles = 40 : i64, start_cycles = 0 : i64}>"
        " : !d, !w, !t -> !d, !t\n"
        "return %d2, %t2, %e1, %u1 : !d, !t, !d, !t\n}\n"
        "func.func @kernel(%q0: !pulse.qudit, %q1: !pulse.qudit) {\n"
        "%d, %t = pulse.get_drive_line %q0 : (!pulse.qudit) -> (!d, !t)\n"
        "%e, %u = pulse.get_drive_line %q1 : (!pulse.qudit) -> (!d, !t)\n"
        + _waveform("0", 24)
        + "%e1, %u1 = pulse.drive %e, %w0, %u : !d, !w, !t -> !d, !t\n"
        f"%k = arith.constant {cycles} : i64\n"
        "%c:4 = pulse.call @g(%k, %d, %t, %e1, %u1) : (i64, !d, !t, !d, !t) -> (!d, !t, !d, !t)\n"
        "return\n}\n"
    )


@pytest.mark.parametrize("policy", POLICIES)
def test_a_call_that_passes_the_length_its_function_is_timed_at_is_placed_in_place(policy):
    """g waits as long as the number it takes, and is timed for 16 cycles. A
    call that passes 16 is placed as g written in place: under "asap" its
    wait and drive on q0 start while q1's drive before the call runs, and
    its drive on q1 after that one."""
    calls, written, in_place = _as_calls_and_in_place(
        _wait_length_program(False, 16), _wait_length_program(True, 16), policy
    )
    assert written == in_place
    assert "op_starts" in calls or policy != "asap"


def test_a_call_whose_function_starts_after_a_gap_starts_at_its_first_operation():
    """g's only drive starts at its cycle 8 (a gap its writer left without a
    wait). The call follows a 40-cycle drive on the same line: written in
    place, g's drive starts at 40, and so does the call, which lasts 40
    cycles and gives the drive its start (0) rather than reaching back over
    the drive before it."""
    kept = (
        _TYPES + "func.func private @g(%d: !d, %t: !t) -> (!d, !t) "
        f"attributes {{pulse.length_cycles = 48 : i64, {_TIMED}}} {{\n"
        + _waveform("1", 40)
        + "%d1, %t1 = pulse.drive %d, %w1, %t"
        " <{duration_cycles = 40 : i64, start_cycles = 8 : i64}>"
        " : !d, !w, !t -> !d, !t\n"
        "return %d1, %t1 : !d, !t\n}\n"
        "func.func @kernel(%q0: !pulse.qudit) {\n"
        "%d, %t = pulse.get_drive_line %q0 : (!pulse.qudit) -> (!d, !t)\n"
        + _waveform("0", 40)
        + "%d1, %t1 = pulse.drive %d, %w0, %t : !d, !w, !t -> !d, !t\n"
        "%c:2 = pulse.call @g(%d1, %t1) : (!d, !t) -> (!d, !t)\n"
        "return\n}\n"
    )
    for policy in POLICIES:
        calls = scheduled(kept, policy)
        (call,) = [line for line in calls.splitlines() if "pulse.call @g" in line]
        assert (
            "duration_cycles = 40 : i64, op_starts = array<i64: 0>, start_cycles = 40 : i64" in call
        )
        # Loaded as written, the call lasts until its operation ends, less
        # than its function's own length (48).
        program = pulse.load(
            calls, entry="kernel", qudits=pulse.quantum_system("transmon_surface17").qudits[:1]
        )
        assert sorted(e.start_cycles for e in program.schedule if e.kind == "drive") == [0, 40]


_TONES_APART_CALLEE = """!d = !pulse.drive_line
!t = !pulse.tone
!w = !pulse.waveform
func.func private @g(%a: f64, %d0: !d, %t0: !t, %d1: !d, %t1: !t) -> (!d, !t, !d, !t)
    attributes {pulse.length_cycles = 72 : i64,
                pulse.schedule_state = #pulse.schedule_state<timed>} {
  %z = arith.constant 0.0 : f64
  %p = arith.constant 0.1 : f64
  %f = arith.constant 2.0e6 : f64
  %c24 = arith.constant 24 : i64
  %c8 = arith.constant 8 : i64
  %c16 = arith.constant 16 : i64
  %l24 = pulse.duration_from_int %c24 : (i64) -> !pulse.duration
  %l8 = pulse.duration_from_int %c8 : (i64) -> !pulse.duration
  %t0a = pulse.set_phase %t0, %p <{duration_cycles = 0 : i64, start_cycles = 0 : i64}>
      : !t, f64 -> !t
  %d1a = pulse.wait %d1, %l24 <{duration_cycles = 24 : i64, start_cycles = 0 : i64}>
      : (!d, !pulse.duration) -> !d
  %t0b = pulse.shift_frequency %t0a, %f <{duration_cycles = 0 : i64, start_cycles = 0 : i64}>
      : !t, f64 -> !t
  %d1b = pulse.wait %d1a, %l8 <{duration_cycles = 8 : i64, start_cycles = 24 : i64}>
      : (!d, !pulse.duration) -> !d
  %w16 = pulse.square %c16, %a, %z : i64, f64, f64 -> !w
  %d1c, %t1a = pulse.drive %d1b, %w16, %t1
      <{duration_cycles = 16 : i64, start_cycles = 32 : i64}> : !d, !w, !t -> !d, !t
  %w24 = pulse.square %c24, %a, %z : i64, f64, f64 -> !w
  %d1d, %t1b = pulse.drive %d1c, %w24, %t1a
      <{duration_cycles = 24 : i64, start_cycles = 48 : i64}> : !d, !w, !t -> !d, !t
  return %d0, %t0b, %d1d, %t1b : !d, !t, !d, !t
}
"""

_TONES_APART_ROUND = """
      %w8 = pulse.square %c8, %a, %z : i64, f64, f64 -> !w
      %dd, %td = pulse.drive %r#0, %w8, %r#1 : !d, !w, !t -> !d, !t
      %s = arith.constant 0.3 : f64
      %ts = pulse.shift_phase %td, %s : !t, f64 -> !t
      scf.yield %dd, %ts, %r#2, %r#3 : !d, !t, !d, !t
"""


def _tones_apart(in_place: bool) -> str:
    """A loop of 3 rounds of a call of @g, which changes the tone of a line
    it plays nothing on (t0), and a drive on that line with the tone the
    call returns; `in_place`: @g's operations written in the round. The
    drive's line repeats every 8 cycles, @g's other line every 72: the
    call's operations move apart."""
    if in_place:
        head = "!d = !pulse.drive_line\n!t = !pulse.tone\n!w = !pulse.waveform\n"
        round_ = """      %p = arith.constant 0.1 : f64
      %f = arith.constant 2.0e6 : f64
      %c24 = arith.constant 24 : i64
      %c16 = arith.constant 16 : i64
      %l24 = pulse.duration_from_int %c24 : (i64) -> !pulse.duration
      %l8 = pulse.duration_from_int %c8 : (i64) -> !pulse.duration
      %t0a = pulse.set_phase %t0, %p : !t, f64 -> !t
      %d1a = pulse.wait %d1, %l24 : (!d, !pulse.duration) -> !d
      %t0b = pulse.shift_frequency %t0a, %f : !t, f64 -> !t
      %d1b = pulse.wait %d1a, %l8 : (!d, !pulse.duration) -> !d
      %w16 = pulse.square %c16, %a, %z : i64, f64, f64 -> !w
      %d1c, %t1a = pulse.drive %d1b, %w16, %t1 : !d, !w, !t -> !d, !t
      %w24 = pulse.square %c24, %a, %z : i64, f64, f64 -> !w
      %d1d, %t1b = pulse.drive %d1c, %w24, %t1a : !d, !w, !t -> !d, !t
"""
        results = ("%d0", "%t0b", "%d1d", "%t1b")
    else:
        head = _TONES_APART_CALLEE
        round_ = (
            "      %r:4 = pulse.call @g(%a, %d0, %t0, %d1, %t1)"
            " : (f64, !d, !t, !d, !t) -> (!d, !t, !d, !t)\n"
        )
        results = ("%r#0", "%r#1", "%r#2", "%r#3")
    after = _TONES_APART_ROUND
    for k, value in enumerate(results):
        after = after.replace(f"%r#{k}", value)
    return (
        head
        + """func.func @kernel(%q0: !pulse.qudit, %q1: !pulse.qudit) {
  %e0, %u0 = pulse.get_drive_line %q0 : (!pulse.qudit) -> (!d, !t)
  %e1, %u1 = pulse.get_drive_line %q1 : (!pulse.qudit) -> (!d, !t)
  %a = arith.constant 0.1 : f64
  %z = arith.constant 0.0 : f64
  %c8 = arith.constant 8 : i64
  %lo = arith.constant 0 : index
  %one = arith.constant 1 : index
  %hi = arith.constant 3 : index
  %L:4 = scf.for %i = %lo to %hi step %one
      iter_args(%d0 = %e0, %t0 = %u0, %d1 = %e1, %t1 = %u1) -> (!d, !t, !d, !t) {
"""
        + round_
        + after
        + """  }
  return
}
"""
    )


@pytest.mark.parametrize("policy", POLICIES)
def test_a_call_in_a_loop_that_changes_a_tone_it_plays_nothing_on_plays_as_written_out(
    system, policy
):
    # The call's operations move apart (its drive line every 72 cycles, the
    # caller's drive on the tone's line every 8): it is written out, so its
    # tone changes are placed before that drive, as in place, and not where
    # the call would start (72 cycles a round later).
    def drives(text):
        program = pulse.load(text, entry="kernel", qudits=system.qudits[:2], schedule=policy)
        return sorted(
            (e["line"], e["start_cycles"], round(e["phase_rad"], 9), e["frequency_hz"])
            for e in program.export_to_controller()["events"]
            if e["kind"] == "drive"
        )

    kept, in_place = drives(_tones_apart(False)), drives(_tones_apart(True))
    assert kept == in_place
    if policy == "asap":
        # Placed whole, the call changed the tone at its own start, after
        # the drive that reads it: the drives on line 0 played other phases.
        assert [phase for line, _, phase, _ in kept if line == 0] == [0.1, 0.1, 0.1]


def test_loop_timings_take_a_kept_calls_start_less_its_lines_delay():
    # A call placed as written in place, on a line with a delay, starts where
    # its first operation is placed, the delay late: the loop's first round
    # starts the delay earlier, as written out.
    import random

    from tests._calls_kept_programs import Machine, machines

    base = machines(10, 2)[6]
    rng = random.Random(1006)
    machine = Machine(
        base.grids,
        base.owners,
        tuple(rng.choice([0, 0, 1, 2]) for _ in base.grids),
        tuple(rng.choice([0, 3, 5, 8, 12]) for _ in range(4)),
    )
    text = generate(10, 1)[6].text("kept", machine)
    for policy in POLICIES:
        kept = native.MLIRPipeline().parse_to_module(text)
        kept.schedule(policy)
        written = native.MLIRPipeline().parse_to_module(kept.print())
        written.run_passes(["pulse-expand-calls"])
        assert [r[:3] for r in kept.loop_timings()] == [r[:3] for r in written.loop_timings()]
    assert [r[2] for r in kept.loop_timings()] == [66]


def _stated(op_starts: str, duration: int = 32, after: int = 64) -> str:
    """@g drives d at 0 and 16 (16 cycles each) with a phase shift between,
    and e at 0; the kernel calls it at 0 with `op_starts` and drives d
    again at `after`."""
    return f"""!d = !pulse.drive_line
!t = !pulse.tone
!w = !pulse.waveform
func.func private @g(%d: !d, %t: !t, %e: !d, %u: !t) -> (!d, !t, !d, !t)
    attributes {{pulse.length_cycles = 32 : i64,
                pulse.schedule_state = #pulse.schedule_state<timed>}} {{
  %c16 = arith.constant 16 : i64
  %a = arith.constant 0.2 : f64
  %z = arith.constant 0.0 : f64
  %ph = arith.constant 0.5 : f64
  %w = pulse.square %c16, %a, %z : i64, f64, f64 -> !w
  %d1, %t1 = pulse.drive %d, %w, %t <{{duration_cycles = 16 : i64, start_cycles = 0 : i64}}>
      : !d, !w, !t -> !d, !t
  %t2 = pulse.shift_phase %t1, %ph <{{duration_cycles = 0 : i64, start_cycles = 16 : i64}}>
      : !t, f64 -> !t
  %d2, %t3 = pulse.drive %d1, %w, %t2 <{{duration_cycles = 16 : i64, start_cycles = 16 : i64}}>
      : !d, !w, !t -> !d, !t
  %e1, %u1 = pulse.drive %e, %w, %u <{{duration_cycles = 16 : i64, start_cycles = 0 : i64}}>
      : !d, !w, !t -> !d, !t
  return %d2, %t3, %e1, %u1 : !d, !t, !d, !t
}}
func.func @kernel(%q0: !pulse.qudit, %q1: !pulse.qudit)
    attributes {{pulse.schedule_state = #pulse.schedule_state<timed>}} {{
  %d, %t = pulse.get_drive_line %q0 : (!pulse.qudit) -> (!d, !t)
  %e, %u = pulse.get_drive_line %q1 : (!pulse.qudit) -> (!d, !t)
  %c:4 = pulse.call @g(%d, %t, %e, %u)
      <{{duration_cycles = {duration} : i64, op_starts = array<i64: {op_starts}>,
        start_cycles = 0 : i64}}> : (!d, !t, !d, !t) -> (!d, !t, !d, !t)
  %c16 = arith.constant 16 : i64
  %a = arith.constant 0.1 : f64
  %z = arith.constant 0.0 : f64
  %w = pulse.square %c16, %a, %z : i64, f64, f64 -> !w
  %d9, %t9 = pulse.drive %c#0, %w, %c#1
      <{{duration_cycles = 16 : i64, start_cycles = {after} : i64}}>
      : !d, !w, !t -> !d, !t
  return
}}
"""


@pytest.mark.parametrize(
    ("op_starts", "duration", "after", "message"),
    [
        ("0, 16, 16", 32, 64, "kernel calls g with 3 op_starts, and g places 4 operations"),
        ("0, 16, 16, 0, 0", 32, 64, "kernel calls g with 5 op_starts, and g places 4 operations"),
        (
            "-8, 16, 16, 0",
            32,
            64,
            "kernel calls g with an op_start of -8 cycles, outside the call's 32 cycles",
        ),
        (
            "0, 8, 8, 0",
            32,
            64,
            "kernel calls g with op_starts that start its pulse.drive at cycle 8, before the"
            " operation before it on its line ends at cycle 16",
        ),
        (
            "40, 0, 0, 0",
            56,
            80,
            "kernel calls g with op_starts that start its pulse.drive at cycle 0, before the"
            " operation before it on its line ends at cycle 56",
        ),
        (
            "0, 16, 16, 0",
            32,
            20,
            "in kernel, the pulse.drive at cycle 20 after the call of g starts before that"
            " call's operations on its line end at cycle 32",
        ),
    ],
    ids=["too_few", "too_many", "negative", "overlap", "reversed", "follower_inside"],
)
def test_a_load_names_the_call_whose_op_starts_it_refuses(
    system, op_starts, duration, after, message
):
    with pytest.raises(pulse.CompilationError) as refused:
        pulse.load(_stated(op_starts, duration, after), entry="kernel", qudits=system.qudits[:2])
    assert str(refused.value).splitlines()[0].startswith("load: " + message)


def _kept_and_in_place(program: Program, policy: str, machine=None) -> tuple:
    """*program* kept and written in place, each scheduled under *policy*."""
    out = []
    for form in ("kept", "in_place"):
        module = native.MLIRPipeline().parse_to_module(program.text(form, machine))
        module.schedule(policy, **(LIMITS if "rcp" in policy else {}))
        module.run_passes(["pulse-verify"])
        out.append(module)
    return tuple(out)


# Nine rounds of y on q2, x on q0 and dz2 on q1 and q0, then h on q1, with
# q0's lines 3 cycles late.
_DELAYED_DZ2 = Program(
    3, [(9, [("y", (2,), 2), ("x", (0,), 2), ("dz2", (1, 0), 0)]), (None, [("h", (1,), 0)])]
)


@pytest.mark.parametrize("policy", POLICIES)
def test_a_call_on_delayed_lines_lasts_until_its_operations_placed_end(policy, system):
    # The copy of dz2 for q0's delay lasts 43 cycles, its change at the end;
    # placed as written in place, the change is made as soon as q0's x is
    # done, and the call ends with its drive: h on q1 then follows the call
    # where the schedule placed it, as it follows dz2 written in place.
    from cudaq_pulse import Controller, ControlSystem
    from cudaq_pulse.controller import DriveLine

    from tests._calls_kept_programs import Machine

    machine = Machine((1, 1), (1, 0, 1, 0), (), (3, 0, 0, 0))
    kept, in_place = _kept_and_in_place(_DELAYED_DZ2, policy, machine)
    assert [r[:6] for r in kept.loop_timings()] == [r[:6] for r in in_place.loop_timings()]
    for call in re.findall(r"pulse\.call @dz2\S* .*", kept.print()):
        starts = re.search(r"op_starts = array<i64: (\d+), (\d+)>", call)
        if starts:
            drive, change = int(starts.group(1)), int(starts.group(2))
            assert f"duration_cycles = {max(drive + 40, change)} :" in call
    clock = system.clock_ghz
    control = ControlSystem(
        controllers=[
            Controller(
                clock_ghz=clock,
                drive_lines=[DriveLine(q, delay_ns=3 / clock if q == 0 else 0) for q in range(17)],
                readout_lines=list(range(17)),
            )
        ],
        max_concurrent_drives=2,
        max_concurrent_readouts=1,
    )
    loaded = {}
    for form in ("kept", "in_place"):
        program = pulse.load(
            _DELAYED_DZ2.text(form),
            entry="kernel",
            qudits=system.qudits[:3],
            schedule=policy,
            control_system=control,
        )
        loaded[form] = sorted(
            (e["kind"], e["qudit"], e["start_cycles"], e["duration_cycles"])
            for e in program.export_to_controller()["events"]
        )
    assert loaded["kept"] == loaded["in_place"]


# A loop of calls that only change tones, after gates that leave those tones
# busy: each call starts where its change is placed.
_TONES_ONLY = Program(
    3,
    [
        (None, [("pz2", (2, 1), 0), ("cx", (0, 2), 0), ("pz2", (0, 2), 0)]),
        (None, [("h", (1,), 0), ("zc", (1,), 2), ("pz2", (2, 1), 0)]),
        (3, [("fc", (0,), 0), ("pz2", (1, 0), 0), ("fc", (1,), 0)]),
    ],
)


@pytest.mark.parametrize("policy", POLICIES)
def test_a_call_that_only_changes_tones_starts_at_its_change(policy):
    kept, in_place = _kept_and_in_place(_TONES_ONLY, policy)
    printed = kept.print()
    for name in ("fc", "zc", "pz2"):
        for call in re.findall(rf"pulse\.call @{name}\(.*", printed):
            assert "op_starts" not in call and "duration_cycles = 0 :" in call
    assert [r[:6] for r in kept.loop_timings()] == [r[:6] for r in in_place.loop_timings()]


@pytest.mark.parametrize("policy", POLICIES)
def test_a_tone_change_on_a_delayed_line_is_read_as_written_in_place(policy):
    # Two rounds of zc on q1 and on q2, whose lines are 3 cycles late: no
    # pulse moves, so the changes are read where they are placed, in the
    # loop's timings, kept as written in place.
    from tests._calls_kept_programs import Machine

    machine = Machine((1, 4), (1, 0, 0, 1), (), (5, 3, 3, 0))
    program = Program(3, [(2, [("zc", (1,), 2), ("zc", (2,), 2)])])
    kept, in_place = _kept_and_in_place(program, policy, machine)
    assert [r[:6] for r in kept.loop_timings()] == [r[:6] for r in in_place.loop_timings()]
