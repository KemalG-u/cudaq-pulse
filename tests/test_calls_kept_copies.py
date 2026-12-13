# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Under resource limits a function a ``pulse.call`` runs may have more
pulses at once than may run at once. The schedule passes then schedule a
copy of it under the limits, and the calls of it run the copy.

The copy is a private function directly after the function it was made of,
named after it and the limits (``@layer.limit4.2``: four drives and two
readouts at once), stating ``pulse.scheduled_from`` and ``pulse.lane_limits``.
Every call of the function shares it; the function itself stays as it is
written. A function that keeps the limits, and every function under
``asap`` and ``alap``, runs as it is written.
"""

from __future__ import annotations

import dataclasses
import itertools
import os
import re
import subprocess
import sys

import cudaq_pulse as pulse
import numpy as np
import pytest
from cudaq_pulse._call_schedule import CallSchedule
from cudaq_pulse._loops import schedule_of
from cudaq_pulse._native import _cudaq_pulse_native as native
from cudaq_pulse.compiler import ScheduledEvent

POLICIES = ("asap", "alap", "rcp", "alap_rcp")
_D, _T, _R = "!pulse.drive_line", "!pulse.tone", "!pulse.readout_line"
_TIMED = "pulse.schedule_state = #pulse.schedule_state<timed>"
_WAVE = "    %w = pulse.square %n, %amp, %zero : i64, f64, f64 -> !pulse.waveform\n"


def _at(start: int, cycles: int) -> str:
    return f"<{{duration_cycles = {cycles} : i64, start_cycles = {start} : i64}}>"


def _numbers(cycles: int, amplitude: float = 0.25) -> str:
    return (
        f"    %n = arith.constant {cycles} : i64\n"
        f"    %amp = arith.constant {amplitude} : f64\n"
        "    %zero = arith.constant 0.0 : f64\n" + _WAVE
    )


def drives(name: str, count: int, cycles: int, amplitude: float = 0.25) -> str:
    """A function of *count* drive lines, each with its tone, that drives
    them all at once from its cycle 0 for *cycles*."""
    params = ", ".join(f"%l{k}: {_D}, %t{k}: {_T}" for k in range(count))
    types = ", ".join([_D, _T] * count)
    body = "".join(
        f"    %l{k}x, %t{k}x = pulse.drive %l{k}, %w, %t{k} {_at(0, cycles)}"
        f" : {_D}, !pulse.waveform, {_T} -> {_D}, {_T}\n"
        for k in range(count)
    )
    results = ", ".join(f"%l{k}x, %t{k}x" for k in range(count))
    return (
        f"  func.func private @{name}({params}) -> ({types}) attributes"
        f" {{pulse.length_cycles = {cycles} : i64, {_TIMED}}} {{\n"
        + _numbers(cycles, amplitude)
        + body
        + f"    return {results} : {types}\n  }}\n"
    )


def readouts(name: str, count: int, cycles: int, hold: bool = False, records: bool = False) -> str:
    """A readout gate of *count* qudits. It takes both lines of each qudit:
    the drive line meets the readout line in a sync, so the readout comes
    after the qudit's gates, and then the readout line reads out from
    cycle 0. With *hold*, a second sync after the readout holds the drive
    line until the readout ends. With *records*, it returns the
    measurements after the lines, in the order of the qudits."""
    params = ", ".join(
        f"%d{k}: {_D}, %dt{k}: {_T}, %r{k}: {_R}, %rt{k}: {_T}" for k in range(count)
    )
    types = ", ".join([_D, _T, _R, _T] * count)
    out_types = types + "".join(", !pulse.measurement" for _ in range(count) if records)
    body = "".join(
        f"    %s{k}:2 = pulse.sync %d{k}, %r{k} : {_D}, {_R} -> {_D}, {_R}\n"
        f"    %r{k}x, %rt{k}x, %m{k} = pulse.readout %s{k}#1, %w, %rt{k}, iq {_at(0, cycles)}"
        f" : {_R}, !pulse.waveform, {_T} -> {_R}, {_T}, !pulse.measurement\n"
        + (f"    %e{k}:2 = pulse.sync %s{k}#0, %r{k}x : {_D}, {_R} -> {_D}, {_R}\n" if hold else "")
        for k in range(count)
    )
    results = ", ".join(
        f"%e{k}#0, %dt{k}, %e{k}#1, %rt{k}x" if hold else f"%s{k}#0, %dt{k}, %r{k}x, %rt{k}x"
        for k in range(count)
    )
    if records:
        results += "".join(f", %m{k}" for k in range(count))
    return (
        f"  func.func private @{name}({params}) -> ({out_types}) attributes"
        f" {{pulse.length_cycles = {cycles} : i64, {_TIMED}}} {{\n"
        + _numbers(cycles, 0.1)
        + body
        + f"    return {results} : {out_types}\n  }}\n"
    )


class _Writer:
    """Writes the body of a function of qudits whose lines are threaded
    through calls: ``lines`` holds the value each line and tone is now."""

    def __init__(self) -> None:
        self.text: list[str] = []
        self.lines: dict[tuple[str, int], str] = {}
        self.calls = 0

    def call(self, name: str, keys: list[tuple[str, int]]) -> None:
        types = ", ".join(_type(key) for key in keys)
        result = f"%c{self.calls}"
        self.calls += 1
        args = ", ".join(self.lines[key] for key in keys)
        self.text.append(
            f"    {result}:{len(keys)} = pulse.call @{name}({args}) : ({types}) -> ({types})\n"
        )
        for index, key in enumerate(keys):
            self.lines[key] = f"{result}#{index}"


def _type(key: tuple[str, int]) -> str:
    return {"d": _D, "dt": _T, "r": _R, "rt": _T}[key[0]]


DATA = range(9)
ANCILLAS = range(9, 17)


def surface_shot(rounds: int) -> str:
    """A shot of a distance-3 surface code on 17 qudits written as unplaced
    calls of gates: the nine data qudits prepared by one gate, then a kept
    loop of *rounds* rounds, each a layer on the eight ancillas, four steps
    of two-qudit gates (two calls a step, four pairs each), the ancilla layer
    again and a readout of the eight ancillas. Every gate drives or reads
    out more lines at once than four drives and two readouts allow."""
    out = _Writer()
    head = ["  func.func @shot(" + ", ".join(f"%q{i}: !pulse.qudit" for i in range(17)) + ") {\n"]
    for i in range(17):
        head.append(
            f"    %d{i}, %dt{i} = pulse.get_drive_line %q{i} : (!pulse.qudit) -> ({_D}, {_T})\n"
        )
        out.lines[("d", i)], out.lines[("dt", i)] = f"%d{i}", f"%dt{i}"
    for j in ANCILLAS:
        head.append(
            f"    %r{j}, %rt{j} = pulse.get_readout_line %q{j} : (!pulse.qudit) -> ({_R}, {_T})\n"
        )
        out.lines[("r", j)], out.lines[("rt", j)] = f"%r{j}", f"%rt{j}"
    out.text = head
    out.call("prepare", [key for i in DATA for key in (("d", i), ("dt", i))])
    carried = [key for i in range(17) for key in (("d", i), ("dt", i))]
    carried += [key for j in ANCILLAS for key in (("r", j), ("rt", j))]
    inits = ", ".join(f"%a{k} = {out.lines[key]}" for k, key in enumerate(carried))
    types = ", ".join(_type(key) for key in carried)
    out.text.append(
        "    %c0i = arith.constant 0 : index\n    %c1i = arith.constant 1 : index\n"
        f"    %cni = arith.constant {rounds} : index\n"
        f"    %out:{len(carried)} = scf.for %i = %c0i to %cni step %c1i iter_args({inits})"
        f" -> ({types}) {{\n"
    )
    for k, key in enumerate(carried):
        out.lines[key] = f"%a{k}"
    ancilla_lines = [key for j in ANCILLAS for key in (("d", j), ("dt", j))]
    out.call("layer", ancilla_lines)
    for step in range(4):
        for group in (range(9, 13), range(13, 17)):
            pairs = []
            for j in group:
                data = (j - 9 + step) % 9
                pairs += [("d", data), ("dt", data), ("d", j), ("dt", j)]
            out.call("pairs", pairs)
    out.call("layer", ancilla_lines)
    out.call(
        "measure", [key for j in ANCILLAS for key in (("d", j), ("dt", j), ("r", j), ("rt", j))]
    )
    yielded = ", ".join(out.lines[key] for key in carried)
    out.text.append(f"      scf.yield {yielded} : {types}\n    }}\n    return\n  }}\n")
    return (
        "module {\n"
        + drives("prepare", 9, 32)
        + drives("layer", 8, 16, 0.5)
        + drives("pairs", 8, 24, 0.2)
        + readouts("measure", 8, 64, hold=True)
        + "".join(out.text)
        + "}\n"
    )


SURFACE_COPIES = {
    "prepare.limit4.2": "prepare",
    "layer.limit4.2": "layer",
    "pairs.limit4.2": "pairs",
    "measure.limit4.2": "measure",
}


@pytest.fixture(scope="module")
def system():
    return pulse.quantum_system("transmon_surface17")


def scheduled(text: str, policy: str, **limits) -> str:
    """The module *text* scheduled under *policy*, verified, as text."""
    module = native.MLIRPipeline().parse_to_module(text)
    module.schedule(policy, **limits)
    module.run_passes(["pulse-verify"])
    return module.print()


def most_at_once(events, kind: str) -> int:
    edges = sorted(
        edge
        for event in events
        if event.kind == kind and event.duration_cycles
        for edge in ((event.start_cycles, 1), (event.start_cycles + event.duration_cycles, -1))
    )
    most = now = 0
    for _, step in edges:
        now += step
        most = max(most, now)
    return most


def functions(text: str) -> list[str]:
    return re.findall(r"func\.func (?:private )?@([\w.]+)\(", text)


@pytest.mark.parametrize("policy", POLICIES)
def test_a_surface_code_shot_of_gates_over_the_lane_limits_loads(policy, system):
    """The shot's gates each drive nine or eight lines, or read out eight,
    at once; four drives and two readouts may run at once. Each gate is run
    as its copy under the limits, so the shot loads under every policy
    (asap and alap place it past the limits and are placed as rcp and
    alap_rcp, as compile does), no more than four drives and two readouts
    run at once, and every ancilla is read out after its gates."""
    text = surface_shot(3)
    # One controller on the system's clock of 2 GHz.
    machine = pulse.ControlSystem(
        controllers=[pulse.Controller(clock_ghz=2.0)],
        max_concurrent_drives=4,
        max_concurrent_readouts=2,
    )
    loaded = pulse.load(
        text, entry="shot", qudits=system.qudits, control_system=machine, schedule=policy
    )
    assert loaded.options.schedule == ("alap_rcp" if "alap" in policy else "rcp")
    events = list(loaded.schedule)
    assert len(events) == 9 + 3 * (8 + 64 + 8 + 8)
    assert most_at_once(events, "drive") == 4
    assert most_at_once(events, "readout") == 2
    # Placed from the end under the limits, as written in place, the shot
    # may begin a few cycles after 0; never before.
    assert min(event.start_cycles for event in events) >= 0
    # On each ancilla a round is a layer drive, four two-qudit gates, a layer
    # drive, then its readout: the readout gate holds the drive line from
    # the drives before it to the readout's end.
    for j in ANCILLAS:
        own = sorted((e for e in events if e.qudit == j), key=lambda e: e.start_cycles)
        kinds = [e.kind for e in own]
        assert kinds == (["drive"] * 6 + ["readout"]) * 3
        for drive, after in itertools.pairwise(own):
            assert after.start_cycles >= drive.start_cycles + drive.duration_cycles


def test_a_copy_for_lines_on_a_grid_is_scheduled_on_the_grid(system):
    """A controller of 1 GHz starts operations every 2 cycles of the
    system's 2 GHz clock: the copy under the limits is scheduled for that
    grid too, and every operation starts on it."""
    machine = pulse.ControlSystem(
        controllers=[pulse.Controller(clock_ghz=1.0)],
        max_concurrent_drives=4,
        max_concurrent_readouts=2,
    )
    program = pulse.load(
        surface_shot(1),
        entry="shot",
        qudits=system.qudits,
        control_system=machine,
        schedule="rcp",
    )
    assert program.schedule
    assert all(event.start_cycles % 2 == 0 for event in program.schedule)


@pytest.mark.level0
def test_main_refused_the_surface_code_shot_and_the_copies_are_shared():
    """The message main gave for this shot is gone: the module keeps its
    calls, each gate has one copy that all its calls run (eight calls of the
    two-qudit gate share one), and the gates themselves are as written."""
    text = surface_shot(3)
    kept = scheduled(text, "rcp")
    assert "has 9 drives at once" not in kept
    assert functions(kept) == [
        "prepare",
        "prepare.limit4.2",
        "layer",
        "layer.limit4.2",
        "pairs",
        "pairs.limit4.2",
        "measure",
        "measure.limit4.2",
        "shot",
    ]
    shot = kept[kept.index("func.func @shot(") :]
    called = re.findall(r"pulse\.call @([\w.]+)\(", shot)
    # The preparation, and the round's eleven gates: in the loop, and once
    # more before it where the loop's first round is placed apart from the
    # rest (as written in place).
    rounds, rest = divmod(len(called) - 1, 11)
    assert rest == 0 and rounds in (1, 2), called
    assert set(called) == set(SURFACE_COPIES)
    assert called.count("pairs.limit4.2") == 8 * rounds
    for name in ("prepare", "layer", "pairs", "measure"):
        written = re.search(rf"func\.func private @{name}\(.*?\n  \}}\n", text, re.S)
        assert written is not None
        assert kept.count(f"func.func private @{name}(") == 1
        # Each start of the function as written is still there.
        assert re.findall(r"start_cycles = (\d+)", written.group(0)) == re.findall(
            r"start_cycles = (\d+)",
            re.search(rf"func\.func private @{name}\(.*?\n  \}}\n", kept, re.S).group(0),
        )


@pytest.mark.parametrize("policy", ("rcp", "alap_rcp"))
def test_a_kept_loop_of_copied_gates_stays_rolled(policy):
    """The loop of rounds stays one loop with one call per gate, whatever
    its number of rounds (its first round may be placed apart, before it,
    as written in place): the module grows by no call per round."""
    sizes, counts = [], []
    for rounds in (3, 1000):
        kept = scheduled(surface_shot(rounds), policy)
        shot = kept[kept.index("func.func @shot(") :]
        assert shot.count("scf.for") == 1
        counts.append(shot.count("pulse.call @"))
        sizes.append(len(kept))
    assert counts[0] == counts[1] and counts[0] in (12, 23), counts
    assert abs(sizes[1] - sizes[0]) < 16


def test_a_copy_keeps_each_lines_order_and_only_moves_operations():
    """A copy holds the operations of its function in the same order, with
    the same lines, waveforms and tones; only the starts differ. On each line
    the operations follow each other as in the function."""
    kept = scheduled(surface_shot(3), "rcp")

    def body(name: str) -> list[str]:
        found = re.search(rf"func\.func private @{re.escape(name)}\(.*?\n  \}}\n", kept, re.S)
        assert found is not None
        return found.group(0).splitlines()[1:]

    for copy, source in SURFACE_COPIES.items():
        mine, theirs = body(copy), body(source)
        assert len(mine) == len(theirs)
        strip = re.compile(r"start_cycles = \d+")
        assert [strip.sub("", line) for line in mine] == [strip.sub("", line) for line in theirs]
        starts = [int(s) for s in re.findall(r"start_cycles = (\d+)", "\n".join(mine))]
        assert starts and starts != [0] * len(starts)
    # The readout gate syncs each qudit's two lines before and after its
    # readout.
    measure = "\n".join(body("measure.limit4.2"))
    assert measure.count("pulse.sync") == 16
    assert re.findall(r"start_cycles = (\d+)", measure) == [
        "0",
        "0",
        "64",
        "64",
        "128",
        "128",
        "192",
        "192",
    ]


@pytest.mark.level0
def test_copy_names_and_text_are_the_same_in_every_process(tmp_path):
    """The scheduled module, copies included, is the same text in this
    process and in two others with different hash seeds."""
    source = tmp_path / "shot.mlir"
    source.write_text(surface_shot(3))
    here = scheduled(source.read_text(), "rcp")
    script = (
        "import sys\n"
        "from cudaq_pulse._native import _cudaq_pulse_native as native\n"
        "module = native.MLIRPipeline().parse_to_module(open(sys.argv[1]).read())\n"
        "module.schedule('rcp')\n"
        "module.run_passes(['pulse-verify'])\n"
        "sys.stdout.write(module.print())\n"
    )
    for seed in ("0", "12345"):
        env = dict(os.environ, PYTHONHASHSEED=seed)
        result = subprocess.run(
            [sys.executable, "-c", script, str(source)],
            capture_output=True,
            text=True,
            env=env,
            check=True,
            timeout=300,
        )
        assert result.stdout == here
    for name in SURFACE_COPIES:
        assert f"func.func private @{name}(" in here


_DRIVES = f"{_D}, !pulse.waveform, {_T} -> {_D}, {_T}"
PAIR = (
    f"  func.func private @pair(%a: {_D}, %at: {_T}, %b: {_D}, %bt: {_T})"
    f" -> ({_D}, {_T}, {_D}, {_T}) attributes {{pulse.length_cycles = 40 : i64, {_TIMED}}} {{\n"
    + _numbers(40, 0.3)
    + "    %half = arith.constant 0.5 : f64\n"
    f"    %a1, %at1 = pulse.drive %a, %w, %at {_at(0, 40)} : {_DRIVES}\n"
    f"    %b1, %bt1 = pulse.drive %b, %w, %bt {_at(0, 40)} : {_DRIVES}\n"
    f"    %bt2 = pulse.shift_phase %bt1, %half {_at(40, 0)} : {_T}, f64 -> {_T}\n"
    f"    return %a1, %at1, %b1, %bt2 : {_D}, {_T}, {_D}, {_T}\n  }}\n"
)


def _pair_shot(calls: int = 2) -> str:
    """Two qudits: a drive on the second, then *calls* calls of @pair, then a
    drive on the second qudit's tone after the phase change."""
    body = [
        "  func.func @shot(%q0: !pulse.qudit, %q1: !pulse.qudit) {\n",
        f"    %a, %at = pulse.get_drive_line %q0 : (!pulse.qudit) -> ({_D}, {_T})\n",
        f"    %b0, %bt0 = pulse.get_drive_line %q1 : (!pulse.qudit) -> ({_D}, {_T})\n",
        _numbers(24, 0.2),
        f"    %b, %bt = pulse.drive %b0, %w, %bt0 : {_D}, !pulse.waveform, {_T} -> {_D}, {_T}\n",
    ]
    a, at, b, bt = "%a", "%at", "%b", "%bt"
    for k in range(calls):
        body.append(
            f"    %p{k}:4 = pulse.call @pair({a}, {at}, {b}, {bt})"
            f" : ({_D}, {_T}, {_D}, {_T}) -> ({_D}, {_T}, {_D}, {_T})\n"
        )
        a, at, b, bt = (f"%p{k}#{i}" for i in range(4))
    body.append(
        f"    %e, %et = pulse.drive {b}, %w, {bt} : {_D}, !pulse.waveform, {_T} -> {_D}, {_T}\n"
    )
    body.append("    return\n  }\n")
    return "module {\n" + PAIR + "".join(body) + "}\n"


def _written_in_place(starts: list[tuple[str, int, int]]) -> str:
    """The pair shot with the copy's schedule written in place: each drive
    and phase change at the start given, (what, start, cycles) in order."""
    lines = [
        "module {\n  func.func @shot(%q0: !pulse.qudit, %q1: !pulse.qudit) attributes {"
        + _TIMED
        + "} {\n",
        f"    %a, %at = pulse.get_drive_line %q0 : (!pulse.qudit) -> ({_D}, {_T})\n",
        f"    %b, %bt = pulse.get_drive_line %q1 : (!pulse.qudit) -> ({_D}, {_T})\n",
        "    %n24 = arith.constant 24 : i64\n    %n40 = arith.constant 40 : i64\n"
        "    %a2 = arith.constant 0.2 : f64\n    %a3 = arith.constant 0.3 : f64\n"
        "    %zero = arith.constant 0.0 : f64\n    %half = arith.constant 0.5 : f64\n"
        "    %w24 = pulse.square %n24, %a2, %zero : i64, f64, f64 -> !pulse.waveform\n"
        "    %w40 = pulse.square %n40, %a3, %zero : i64, f64, f64 -> !pulse.waveform\n",
    ]
    now = {"a": ("%a", "%at"), "b": ("%b", "%bt")}
    for k, (what, start, cycles) in enumerate(starts):
        if what == "phase":
            line, tone = now["b"]
            lines.append(
                f"    %v{k} = pulse.shift_phase {tone}, %half {_at(start, 0)} : {_T}, f64 -> {_T}\n"
            )
            now["b"] = (line, f"%v{k}")
            continue
        line, tone = now[what[0]]
        wave = "%w24" if what.endswith("24") else "%w40"
        lines.append(
            f"    %x{k}, %y{k} = pulse.drive {line}, {wave}, {tone} {_at(start, cycles)}"
            f" : {_D}, !pulse.waveform, {_T} -> {_D}, {_T}\n"
        )
        now[what[0]] = (f"%x{k}", f"%y{k}")
    lines.append("    return\n  }\n}\n")
    return "".join(lines)


def test_a_copy_simulates_as_its_schedule_written_in_place(system):
    """Under one drive at once the calls of @pair run @pair.limit1.1: its
    first drive at its cycle 0, its second at 40 and the phase change at 80.
    The loaded program has the events, and simulates to the state, of the
    same program with that schedule written in place."""
    machine = pulse.ControlSystem(max_concurrent_drives=1, max_concurrent_readouts=1)
    qudits = system.qudits[:2]
    loaded = pulse.load(
        _pair_shot(), entry="shot", qudits=qudits, control_system=machine, schedule="rcp"
    )
    in_place = pulse.load(
        _written_in_place(
            [
                ("b24", 0, 24),
                ("a40", 24, 40),
                ("b40", 64, 40),
                ("phase", 104, 0),
                ("a40", 104, 40),
                ("b40", 144, 40),
                ("phase", 184, 0),
                ("b24", 184, 24),
            ]
        ),
        entry="shot",
        qudits=qudits,
        control_system=machine,
    )
    assert list(loaded.schedule) == list(in_place.schedule)
    assert loaded.export_to_controller()["events"] == in_place.export_to_controller()["events"]
    rho = pulse.simulate(loaded, levels=2).density_matrix
    assert np.abs(rho - pulse.simulate(in_place, levels=2).density_matrix).max() <= 1e-12


def test_a_phase_change_of_a_copy_is_placed_by_the_copys_own_schedule():
    """The phase change of @pair follows its second drive, at 40 in @pair
    and at 80 in the copy; the drive after the call on that tone takes it,
    starting where the copy ends."""
    kept = scheduled(_pair_shot(1), "rcp", max_drives=1, max_readouts=1)
    copy = re.search(r"func\.func private @pair\.limit1\.1\(.*?\n  \}\n", kept, re.S).group(0)
    assert re.findall(r"pulse\.(\w+) .*start_cycles = (\d+)", copy) == [
        ("drive", "0"),
        ("drive", "40"),
        ("shift_phase", "80"),
    ]
    assert "pulse.length_cycles = 80 : i64" in copy
    shot = kept[kept.index("func.func @shot(") :]
    assert "pulse.call @pair.limit1.1(" in shot
    assert "<{duration_cycles = 80 : i64, start_cycles = 24 : i64}>" in shot
    assert "<{duration_cycles = 24 : i64, start_cycles = 104 : i64}>" in shot


@pytest.mark.parametrize("policy", POLICIES)
def test_each_policy_places_the_calls_as_their_functions_written_out(policy, system):
    """Through ``load`` and through the passes on the module, under every
    policy: with no limit the calls run @pair itself; under one drive at
    once they run its copy. Either way the loaded schedule is the module's
    with its calls written out."""
    machine = pulse.ControlSystem(max_concurrent_drives=1, max_concurrent_readouts=1)
    limits = {"max_drives": 1, "max_readouts": 1} if "rcp" in policy else {}
    kept = scheduled(_pair_shot(), policy, **limits)
    copies = [name for name in functions(kept) if ".limit" in name]
    assert copies == (["pair.limit1.1"] if "rcp" in policy else [])
    module = native.MLIRPipeline().parse_to_module(kept)
    runs = "pair.limit1.1" if "rcp" in policy else "pair"
    assert [(name, made_of) for name, made_of, _ in module.call_operands()] == [(runs, "pair")] * 2
    assert list(module.scheduled_definitions()) == copies
    module.run_passes(["pulse-expand-calls", "pulse-verify"])
    assert functions(module.print()) == ["shot"]
    written = [(kind, start, cycles) for kind, _, _, start, cycles in module.events()]
    if "rcp" in policy:
        loaded = pulse.load(
            _pair_shot(),
            entry="shot",
            qudits=system.qudits[:2],
            control_system=machine,
            schedule=policy,
        )
        assert [(e.kind, e.start_cycles, e.duration_cycles) for e in loaded.schedule] == written
        assert most_at_once(loaded.schedule, "drive") == 1
    else:
        loaded = pulse.load(_pair_shot(), entry="shot", qudits=system.qudits[:2], schedule=policy)
        assert [(e.kind, e.start_cycles, e.duration_cycles) for e in loaded.schedule] == written
        assert most_at_once(loaded.schedule, "drive") == 2


def test_two_limits_give_two_copies_and_one_limit_shares_its_copy():
    """Scheduled under one drive at once and under two (with three readouts
    and a switch penalty), the same module gets two copies of different
    names and schedules. A module that already holds the copy for its
    limits runs that copy, and one that holds another key's gets a second
    copy beside the first, in name order."""
    three = (
        "module {\n"
        + drives("three", 3, 40)
        + "  func.func @shot(%q0: !pulse.qudit, %q1: !pulse.qudit, %q2: !pulse.qudit) {\n"
    )
    for i in range(3):
        three += f"    %d{i}, %t{i} = pulse.get_drive_line %q{i} : (!pulse.qudit) -> ({_D}, {_T})\n"
    three += (
        f"    %r:6 = pulse.call @three(%d0, %t0, %d1, %t1, %d2, %t2) : ({', '.join([_D, _T] * 3)})"
        f" -> ({', '.join([_D, _T] * 3)})\n    return\n  }}\n}}\n"
    )
    one = scheduled(three, "rcp", max_drives=1, max_readouts=2)
    two = scheduled(three, "rcp", max_drives=2, max_readouts=3, switch_penalty=8)
    assert functions(one) == ["three", "three.limit1.2", "shot"]
    assert functions(two) == ["three", "three.limit2.3.8", "shot"]
    assert "pulse.lane_limits = array<i64: 2, 3, 8, 0>, pulse.length_cycles = 88 : i64" in two
    first = re.search(r"  func\.func private @three\.limit1\.2\(.*?\n  \}\n", one, re.S).group(0)
    # The first copy kept in the module: scheduled again under two drives,
    # the module gets the second beside it; under one drive, it is run.
    with_first = three.replace("  func.func @shot(", first + "  func.func @shot(")
    again = scheduled(with_first, "rcp", max_drives=2, max_readouts=2)
    assert functions(again) == ["three", "three.limit1.2", "three.limit2.2", "shot"]
    assert "pulse.call @three.limit2.2(" in again
    reused = scheduled(with_first, "rcp", max_drives=1, max_readouts=2)
    assert functions(reused) == ["three", "three.limit1.2", "shot"]
    assert "pulse.call @three.limit1.2(" in reused
    module = native.MLIRPipeline().parse_to_module(again)
    assert module.scheduled_definitions() == {
        "three.limit1.2": ("three", {"lane_limits": (1, 2, 0, 0)}),
        "three.limit2.2": ("three", {"lane_limits": (2, 2, 0, 0)}),
    }


def test_a_backend_sees_the_copy_each_call_runs(system):
    """The native readers a backend's walk takes: each call with the
    function it runs and the definition that was made of, and its operands;
    the copies with what they were scheduled under; the event tree with the
    copy as a definition, read back to the schedule of the module with its
    calls written out."""
    kept = scheduled(_pair_shot(), "rcp", max_drives=1, max_readouts=1)
    module = native.MLIRPipeline().parse_to_module(kept)
    assert module.call_operands() == [
        ("pair.limit1.1", "pair", (("line", 0), ("tone", 0), ("line", 1), ("tone", 1))),
        ("pair.limit1.1", "pair", (("line", 0), ("tone", 0), ("line", 1), ("tone", 1))),
    ]
    assert module.scheduled_definitions() == {
        "pair.limit1.1": ("pair", {"lane_limits": (1, 1, 0, 0)})
    }
    nodes, definitions, _ = tree = module.event_tree(10_000)
    assert set(definitions) == {"pair", "pair.limit1.1"}
    assert [node[1] for node in nodes if node[0] == "call"] == ["pair.limit1.1", "pair.limit1.1"]
    assert [(node[0], node[3]) for node in definitions["pair.limit1.1"]] == [
        ("drive", 0),
        ("drive", 40),
    ]
    kept_schedule = schedule_of(tree, ScheduledEvent)
    assert type(kept_schedule) is CallSchedule
    loaded = pulse.load(kept, entry="shot", qudits=system.qudits[:2])
    written = [dataclasses.replace(event, qudit=-1) for event in loaded.schedule]
    assert list(kept_schedule) == written
    # Without copies the two names are the same.
    plain = native.MLIRPipeline().parse_to_module(scheduled(_pair_shot(), "asap"))
    assert [(runs, made_of) for runs, made_of, _ in plain.call_operands()] == [("pair", "pair")] * 2
    assert plain.scheduled_definitions() == {}


def measure_shot() -> str:
    """A readout gate of two qudits called once, then a drive on each
    qudit's drive line."""
    text = (
        "module {\n"
        + readouts("measure", 2, 64)
        + "  func.func @shot(%q0: !pulse.qudit, %q1: !pulse.qudit) {\n"
    )
    for i in range(2):
        text += f"    %d{i}, %dt{i} = pulse.get_drive_line %q{i} : (!pulse.qudit) -> ({_D}, {_T})\n"
        text += (
            f"    %r{i}, %rt{i} = pulse.get_readout_line %q{i} : (!pulse.qudit) -> ({_R}, {_T})\n"
        )
    types = ", ".join([_D, _T, _R, _T] * 2)
    text += (
        "    %m:8 = pulse.call @measure(%d0, %dt0, %r0, %rt0, %d1, %dt1, %r1, %rt1)"
        f" : ({types}) -> ({types})\n"
        + _numbers(16)
        + f"    %x0, %xt0 = pulse.drive %m#0, %w, %m#1 : {_DRIVES}\n"
        f"    %x1, %xt1 = pulse.drive %m#4, %w, %m#5 : {_DRIVES}\n"
        "    return\n  }\n}\n"
    )
    return text


def test_a_readout_gate_copied_hands_each_drive_line_on_at_its_sync():
    """A readout gate of two qudits under one readout at once: its copy
    reads the second qudit out after the first. The call is placed as the
    gate written in place: each qudit's drive line meets its readout line
    in a sync at the gate's start and is handed on there, so a drive after
    the call on either line starts at 0, as written in place."""
    kept = scheduled(measure_shot(), "rcp", max_drives=4, max_readouts=1)
    copy = re.search(r"func\.func private @measure\.limit4\.1\(.*?\n  \}\n", kept, re.S).group(0)
    assert re.findall(r"start_cycles = (\d+)", copy) == ["0", "64"]
    shot = kept[kept.index("func.func @shot(") :]
    starts = [int(s) for s in re.findall(r"pulse\.drive .*start_cycles = (\d+)", shot)]
    assert starts == [0, 0]


def _rr_shot(kept: bool) -> str:
    """Drives a and b at once, reads r out, syncs a with r and drives a
    again: as one call of @rr (*kept*), or the same operations written in
    place."""
    ops = (
        f"    %a1, %at1 = pulse.drive %a, %w, %at{{at0}} : {_DRIVES}\n"
        f"    %b1, %bt1 = pulse.drive %b, %w, %bt{{at0}} : {_DRIVES}\n"
        f"    %r1, %rt1, %m = pulse.readout %r, %wr, %rt, iq{{read}}"
        f" : {_R}, !pulse.waveform, {_T} -> {_R}, {_T}, !pulse.measurement\n"
        f"    %s:2 = pulse.sync %a1, %r1 : {_D}, {_R} -> {_D}, {_R}\n"
        f"    %a2, %at2 = pulse.drive %s#0, %w, %at1{{at100}} : {_DRIVES}\n"
    )
    waves = (
        _numbers(40)
        + "    %nr = arith.constant 100 : i64\n"
        + "    %wr = pulse.square %nr, %amp, %zero : i64, f64, f64 -> !pulse.waveform\n"
    )
    lines = (
        f"    %a, %at = pulse.get_drive_line %qa : (!pulse.qudit) -> ({_D}, {_T})\n"
        f"    %b, %bt = pulse.get_drive_line %qb : (!pulse.qudit) -> ({_D}, {_T})\n"
        f"    %r, %rt = pulse.get_readout_line %qa : (!pulse.qudit) -> ({_R}, {_T})\n"
    )
    head = "  func.func @shot(%qa: !pulse.qudit, %qb: !pulse.qudit) {\n"
    if not kept:
        return (
            "module {\n"
            + head
            + lines
            + waves
            + ops.format(at0="", read="", at100="")
            + "    return\n  }\n}\n"
        )
    types = ", ".join([_D, _T, _D, _T, _R, _T])
    rr = (
        f"  func.func private @rr(%a: {_D}, %at: {_T}, %b: {_D}, %bt: {_T}, %r: {_R},"
        f" %rt: {_T}) -> ({types}) attributes {{pulse.length_cycles = 140 : i64, {_TIMED}}} {{\n"
        + waves
        + ops.format(at0=" " + _at(0, 40), read=" " + _at(0, 100), at100=" " + _at(100, 40))
        + f"    return %a2, %at2, %b1, %bt1, %s#1, %rt1 : {types}\n  }}\n"
    )
    return (
        "module {\n"
        + rr
        + head
        + lines
        + f"    %c:6 = pulse.call @rr(%a, %at, %b, %bt, %r, %rt) : ({types}) -> ({types})\n"
        + "    return\n  }\n}\n"
    )


@pytest.mark.parametrize("latency", (0, 50))
@pytest.mark.parametrize("policy", ("rcp", "alap_rcp"))
def test_a_copy_holds_a_readout_line_for_the_latency_as_in_place(policy, latency):
    """@rr drives two lines at once, over one drive at once, so its call
    runs a copy. The copy's readout holds its line for the feedback latency
    as the same operations written in place do: the drive after the sync
    with the readout line starts at the readout's end plus the latency. The
    copy's name and limits state the latency. Under both policies the
    program is the one written in place (as soon as possible, the drives
    below)."""
    limits = {"max_drives": 1, "max_readouts": 1, "readout_latency": latency}
    kept = native.MLIRPipeline().parse_to_module(scheduled(_rr_shot(True), policy, **limits))
    name = "rr.limit1.1" + (f".lat{latency}" if latency else "")
    assert kept.scheduled_definitions() == {name: ("rr", {"lane_limits": (1, 1, 0, latency)})}
    kept.run_passes(["pulse-expand-calls", "pulse-verify"])
    written = sorted((kind, start, cycles) for kind, _, _, start, cycles in kept.events())
    if policy == "rcp":
        assert written == [
            ("drive", 0, 40),
            ("drive", 40, 40),
            ("drive", 100 + latency, 40),
            ("readout", 0, 100),
        ]
    in_place = native.MLIRPipeline().parse_to_module(_rr_shot(False))
    in_place.schedule(policy, **limits)
    assert written == sorted(
        (kind, start, cycles) for kind, _, _, start, cycles in in_place.events()
    )


def test_a_copy_of_a_definition_without_readouts_is_the_same_for_every_latency():
    """The latency changes nothing in a copy that reads nothing out: one
    name, one copy, whatever the latency."""
    for latency in (0, 30):
        kept = scheduled(_pair_shot(), "rcp", max_drives=1, max_readouts=1, readout_latency=latency)
        assert [name for name in functions(kept) if ".limit" in name] == ["pair.limit1.1"]
        assert "pulse.lane_limits = array<i64: 1, 1, 0, 0>" in kept


def test_a_copy_made_of_a_function_not_in_the_module_is_refused():
    """A copy whose pulse.scheduled_from names no function of the module is
    not copied again from itself."""
    text = (
        _pair_shot()
        .replace("func.func private @pair(", "func.func private @pair.limit2.1(")
        .replace("pulse.call @pair(", "pulse.call @pair.limit2.1(")
    )
    text = re.sub(
        r"(func\.func private @pair\.limit2\.1\(.*?attributes \{)",
        r"\1pulse.lane_limits = array<i64: 2, 1, 0, 0>, pulse.scheduled_from = @pair, ",
        text,
        count=1,
        flags=re.S,
    )
    module = native.MLIRPipeline().parse_to_module(text)
    with pytest.raises(Exception, match="a copy made of @pair, which has no body"):
        module.schedule("rcp", max_drives=1, max_readouts=1)
    assert ".limit2.1.limit" not in module.print()


def test_measurements_a_copy_returns_reach_a_decoder_after_its_readouts():
    """Eight ancillas read out by one call that returns their eight
    measurements, sent in one message to a decoder. Under two readouts at
    once the call runs a copy whose readouts follow each other in pairs;
    the message leaves once the copy's last readout is known, not where the
    definition's readouts, all at once, would end."""
    from tests.test_calls_kept_records import LINKED, SYNDROMES, _links

    count = 8
    types = ", ".join([_D, _T, _R, _T] * count)
    records = ", ".join(["!pulse.measurement"] * count)
    args = ", ".join(f"%d{k}, %dt{k}, %r{k}, %rt{k}" for k in range(count))
    shot = [f"module{LINKED} {{\n", SYNDROMES, readouts("measure", count, 64, records=True)]
    shot.append(
        "  func.func @shot(" + ", ".join(f"%q{k}: !pulse.qudit" for k in range(count)) + ") {\n"
    )
    for k in range(count):
        shot.append(
            f"    %d{k}, %dt{k} = pulse.get_drive_line %q{k} : (!pulse.qudit) -> ({_D}, {_T})\n"
            f"    %r{k}, %rt{k} = pulse.get_readout_line %q{k} : (!pulse.qudit) -> ({_R}, {_T})\n"
        )
    measured = ", ".join(f"%m#{4 * count + k}" for k in range(count))
    shot.append(
        f"    %m:{5 * count} = pulse.call @measure({args}) : ({types}) -> ({types}, {records})\n"
        "    %link = classical.get_link {device = 0 : i64} : !classical.link\n"
        f"    %sent:2 = classical.submit %link, @syndromes({measured})"
        f" : ({records}) -> (!classical.link, !classical.future)\n"
        "    return\n  }\n}\n"
    )
    system = pulse.quantum_system("transmon_surface17")
    program = pulse.load(
        "".join(shot),
        entry="shot",
        qudits=system.qudits[:count],
        control_system=_links(),
        schedule="rcp",
    )
    exported = program.export_to_controller()
    readouts_ = [e for e in exported["events"] if e["kind"] == "readout"]
    assert len(readouts_) == count
    assert most_at_once(program.schedule, "readout") == 2
    last = max(e["end_cycles"] for e in readouts_)
    assert last == 4 * 64
    (call,) = exported["calls"]
    assert call["submit_cycles"] >= last
    assert call["due_cycles"] > call["submit_cycles"]
