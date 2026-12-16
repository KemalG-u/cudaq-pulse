# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck --strict-whitespace %s

# Modules of pulse.call over lane limits, scheduled by the passes: a
# distance-3 surface code shot of gates, a pair of drives with a phase change,
# a readout gate of two qudits and a gate of three drives. The calls run
# copies scheduled under the limits. The modules are written as in
# tests/test_calls_kept_copies.py. Replaces, from that file:
#   test_main_refused_the_surface_code_shot_and_the_copies_are_shared
#   test_a_copy_keeps_each_lines_order_and_only_moves_operations
#   test_a_phase_change_of_a_copy_is_placed_by_the_copys_own_schedule
#   test_a_readout_gate_copied_hands_each_drive_line_on_at_its_sync
#   test_a_copy_of_a_definition_without_readouts_is_the_same_for_every_latency
# and the IR checks of:
#   test_a_kept_loop_of_copied_gates_stays_rolled
#   test_copy_names_and_text_are_the_same_in_every_process
#   test_two_limits_give_two_copies_and_one_limit_shares_its_copy
#   test_a_copy_made_of_a_function_not_in_the_module_is_refused

import difflib
import re

from cudaq_pulse._native import _cudaq_pulse_native as native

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


def scheduled(text: str, policy: str, **limits) -> str:
    """The module *text* scheduled under *policy*, verified, as text."""
    module = native.MLIRPipeline().parse_to_module(text)
    module.schedule(policy, **limits)
    module.run_passes(["pulse-verify"])
    return module.print()


def function(text: str, name: str) -> str:
    """The text of the private function @name in *text*."""
    return re.search(rf"func\.func private @{re.escape(name)}\(.*?\n  \}}\n", text, re.S).group(0)


def case(name, text):
    print(f"// CASE: {name}")
    print(text)


# ── The surface code shot under four drives and two readouts at once ─────

text = surface_shot(3)
kept = scheduled(text, "rcp")
shot = kept[kept.index("func.func @shot(") :]
case("surface written", text)
case("surface kept no message", kept)
case("surface kept functions", kept)
called = re.findall(r"pulse\.call @([\w.]+)\(", shot)
rounds_placed, rest = divmod(len(called) - 1, 11)
print("// CASE: surface shot calls")
print(f"the preparation and eleven calls a round: {rest == 0}")
print(f"rounds placed: {rounds_placed}")
print(f"each call runs a copy: {all(name.endswith('.limit4.2') for name in called)}")
print(
    f"the two-qudit gate eight times a round: {called.count('pairs.limit4.2') == 8 * rounds_placed}"
)
case("surface shot each copy called", shot)
for name in ("prepare", "layer", "pairs", "measure"):
    case(f"surface kept {name} once", kept)
    case(f"surface kept {name} zeros", function(kept, name))
    case(f"surface kept {name} no other starts", function(kept, name))

# The functions as written.
# CHECK-LABEL: // CASE: surface written{{$}}
# CHECK-DAG:   func.func private @prepare(
# CHECK-DAG:   func.func private @layer(
# CHECK-DAG:   func.func private @pairs(
# CHECK-DAG:   func.func private @measure(

# CHECK-LABEL: // CASE: surface kept no message{{$}}
# CHECK-NOT:   has 9 drives at once

# Each function, then its copy, then the shot.
# CHECK-LABEL: // CASE: surface kept functions{{$}}
# CHECK-NOT:   {{func\.func (private )?@[a-zA-Z0-9_.]+\(}}
# CHECK:       {{func\.func (private )?@prepare\(}}
# CHECK-NOT:   {{func\.func (private )?@[a-zA-Z0-9_.]+\(}}
# CHECK:       {{func\.func (private )?@prepare\.limit4\.2\(}}
# CHECK-NOT:   {{func\.func (private )?@[a-zA-Z0-9_.]+\(}}
# CHECK:       {{func\.func (private )?@layer\(}}
# CHECK-NOT:   {{func\.func (private )?@[a-zA-Z0-9_.]+\(}}
# CHECK:       {{func\.func (private )?@layer\.limit4\.2\(}}
# CHECK-NOT:   {{func\.func (private )?@[a-zA-Z0-9_.]+\(}}
# CHECK:       {{func\.func (private )?@pairs\(}}
# CHECK-NOT:   {{func\.func (private )?@[a-zA-Z0-9_.]+\(}}
# CHECK:       {{func\.func (private )?@pairs\.limit4\.2\(}}
# CHECK-NOT:   {{func\.func (private )?@[a-zA-Z0-9_.]+\(}}
# CHECK:       {{func\.func (private )?@measure\(}}
# CHECK-NOT:   {{func\.func (private )?@[a-zA-Z0-9_.]+\(}}
# CHECK:       {{func\.func (private )?@measure\.limit4\.2\(}}
# CHECK-NOT:   {{func\.func (private )?@[a-zA-Z0-9_.]+\(}}
# CHECK:       {{func\.func (private )?@shot\(}}
# CHECK-NOT:   {{func\.func (private )?@[a-zA-Z0-9_.]+\(}}

# The preparation, and the round's eleven gates: in the loop, and once more
# before it where the loop's first round is placed apart from the rest (as
# written in place). Every call runs one of the four copies, each copy is
# called, the copy of the two-qudit gate eight times a round.
# CHECK-LABEL: // CASE: surface shot calls{{$}}
# CHECK-NEXT:  the preparation and eleven calls a round: True
# CHECK-NEXT:  {{^rounds placed: [12]$}}
# CHECK-NEXT:  each call runs a copy: True
# CHECK-NEXT:  the two-qudit gate eight times a round: True
# CHECK-LABEL: // CASE: surface shot each copy called{{$}}
# CHECK-DAG:   pulse.call @prepare.limit4.2(
# CHECK-DAG:   pulse.call @layer.limit4.2(
# CHECK-DAG:   pulse.call @pairs.limit4.2(
# CHECK-DAG:   pulse.call @measure.limit4.2(

# Each function as written is kept once, with its starts as written: all
# at cycle 0, nine drives of @prepare, eight of @layer and @pairs, eight
# readouts of @measure.
# CHECK-LABEL: // CASE: surface kept prepare once{{$}}
# CHECK:       func.func private @prepare(
# CHECK-NOT:   func.func private @prepare(
# CHECK-LABEL: // CASE: surface kept prepare zeros{{$}}
# CHECK-COUNT-9: start_cycles = 0{{[^0-9]}}
# CHECK-NOT:   start_cycles = 0{{[^0-9]}}
# CHECK-LABEL: // CASE: surface kept prepare no other starts{{$}}
# CHECK-NOT:   start_cycles = {{[1-9]}}
# CHECK-LABEL: // CASE: surface kept layer once{{$}}
# CHECK:       func.func private @layer(
# CHECK-NOT:   func.func private @layer(
# CHECK-LABEL: // CASE: surface kept layer zeros{{$}}
# CHECK-COUNT-8: start_cycles = 0{{[^0-9]}}
# CHECK-NOT:   start_cycles = 0{{[^0-9]}}
# CHECK-LABEL: // CASE: surface kept layer no other starts{{$}}
# CHECK-NOT:   start_cycles = {{[1-9]}}
# CHECK-LABEL: // CASE: surface kept pairs once{{$}}
# CHECK:       func.func private @pairs(
# CHECK-NOT:   func.func private @pairs(
# CHECK-LABEL: // CASE: surface kept pairs zeros{{$}}
# CHECK-COUNT-8: start_cycles = 0{{[^0-9]}}
# CHECK-NOT:   start_cycles = 0{{[^0-9]}}
# CHECK-LABEL: // CASE: surface kept pairs no other starts{{$}}
# CHECK-NOT:   start_cycles = {{[1-9]}}
# CHECK-LABEL: // CASE: surface kept measure once{{$}}
# CHECK:       func.func private @measure(
# CHECK-NOT:   func.func private @measure(
# CHECK-LABEL: // CASE: surface kept measure zeros{{$}}
# CHECK-COUNT-8: start_cycles = 0{{[^0-9]}}
# CHECK-NOT:   start_cycles = 0{{[^0-9]}}
# CHECK-LABEL: // CASE: surface kept measure no other starts{{$}}
# CHECK-NOT:   start_cycles = {{[1-9]}}


# ── A copy holds its function's operations; only the starts move ─────────
#
# Per copy: the lines of its body that differ from its function's, starts
# taken out (none), and a start other than 0.


def body(name: str) -> list[str]:
    return function(kept, name).splitlines()[1:]


strip = re.compile(r"start_cycles = \d+")
for copy, source in SURFACE_COPIES.items():
    mine = [strip.sub("", line) for line in body(copy)]
    theirs = [strip.sub("", line) for line in body(source)]
    print(f"// CASE: {copy} as {source}")
    for line in difflib.unified_diff(theirs, mine, lineterm=""):
        print(line)
    print(f"// END: {copy} as {source}")
    case(f"{copy} body", "\n".join(body(copy)))
measure = "\n".join(body("measure.limit4.2"))
case("measure.limit4.2 syncs", measure)
case("measure.limit4.2 starts", measure)

# CHECK-LABEL: // CASE: prepare.limit4.2 as prepare{{$}}
# CHECK-NEXT:  // END: prepare.limit4.2 as prepare{{$}}
# CHECK-LABEL: // CASE: prepare.limit4.2 body{{$}}
# CHECK:       start_cycles = {{[1-9]}}
# CHECK-LABEL: // CASE: layer.limit4.2 as layer{{$}}
# CHECK-NEXT:  // END: layer.limit4.2 as layer{{$}}
# CHECK-LABEL: // CASE: layer.limit4.2 body{{$}}
# CHECK:       start_cycles = {{[1-9]}}
# CHECK-LABEL: // CASE: pairs.limit4.2 as pairs{{$}}
# CHECK-NEXT:  // END: pairs.limit4.2 as pairs{{$}}
# CHECK-LABEL: // CASE: pairs.limit4.2 body{{$}}
# CHECK:       start_cycles = {{[1-9]}}
# CHECK-LABEL: // CASE: measure.limit4.2 as measure{{$}}
# CHECK-NEXT:  // END: measure.limit4.2 as measure{{$}}
# CHECK-LABEL: // CASE: measure.limit4.2 body{{$}}
# CHECK:       start_cycles = {{[1-9]}}

# The readout gate syncs each qudit's two lines before and after its
# readout; the readouts go two at a time.
# CHECK-LABEL: // CASE: measure.limit4.2 syncs{{$}}
# CHECK-COUNT-16: pulse.sync
# CHECK-NOT:   pulse.sync
# CHECK-LABEL: // CASE: measure.limit4.2 starts{{$}}
# CHECK-NOT:   start_cycles = {{[0-9]}}
# CHECK:       start_cycles = 0{{[^0-9]}}
# CHECK-NOT:   start_cycles = {{[0-9]}}
# CHECK:       start_cycles = 0{{[^0-9]}}
# CHECK-NOT:   start_cycles = {{[0-9]}}
# CHECK:       start_cycles = 64{{[^0-9]}}
# CHECK-NOT:   start_cycles = {{[0-9]}}
# CHECK:       start_cycles = 64{{[^0-9]}}
# CHECK-NOT:   start_cycles = {{[0-9]}}
# CHECK:       start_cycles = 128{{[^0-9]}}
# CHECK-NOT:   start_cycles = {{[0-9]}}
# CHECK:       start_cycles = 128{{[^0-9]}}
# CHECK-NOT:   start_cycles = {{[0-9]}}
# CHECK:       start_cycles = 192{{[^0-9]}}
# CHECK-NOT:   start_cycles = {{[0-9]}}
# CHECK:       start_cycles = 192{{[^0-9]}}
# CHECK-NOT:   start_cycles = {{[0-9]}}


# ── The kept loop of rounds stays one loop with one call per gate ────────

# Its first round may be placed apart, before it, as written in place: 12
# calls or 23, as many for 3 rounds as for 1000.
for policy in ("rcp", "alap_rcp"):
    counts = []
    for rounds in (3, 1000):
        kept_loop = scheduled(surface_shot(rounds), policy)
        shot_loop = kept_loop[kept_loop.index("func.func @shot(") :]
        counts.append(len(re.findall(r"pulse\.call @", shot_loop)))
        case(f"rolled {policy} {rounds} loops", shot_loop)
    print(f"// CASE: rolled {policy} calls")
    print(f"calls: {counts[0]}, as many for 1000 rounds: {counts[0] == counts[1]}")

# CHECK-LABEL: // CASE: rolled rcp 3 loops{{$}}
# CHECK:       scf.for
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: rolled rcp 1000 loops{{$}}
# CHECK:       scf.for
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: rolled rcp calls{{$}}
# CHECK-NEXT:  {{^calls: (12|23), as many for 1000 rounds: True$}}
# CHECK-LABEL: // CASE: rolled alap_rcp 3 loops{{$}}
# CHECK:       scf.for
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: rolled alap_rcp 1000 loops{{$}}
# CHECK:       scf.for
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: rolled alap_rcp calls{{$}}
# CHECK-NEXT:  {{^calls: (12|23), as many for 1000 rounds: True$}}


# ── The copies, by name, in the module scheduled under rcp ───────────────

case("copies named", scheduled(surface_shot(3), "rcp"))

# CHECK-LABEL: // CASE: copies named{{$}}
# CHECK-DAG:   func.func private @prepare.limit4.2(
# CHECK-DAG:   func.func private @layer.limit4.2(
# CHECK-DAG:   func.func private @pairs.limit4.2(
# CHECK-DAG:   func.func private @measure.limit4.2(


# ── A phase change placed by the copy's own schedule ─────────────────────

kept_pair = scheduled(_pair_shot(1), "rcp", max_drives=1, max_readouts=1)
copy_pair = function(kept_pair, "pair.limit1.1")
case("pair copy starts", copy_pair)
case("pair copy length", copy_pair)
case("pair shot", kept_pair[kept_pair.index("func.func @shot(") :])

# The copy's drives at 0 and 40, its phase change at 80; it lasts 80.
# CHECK-LABEL: // CASE: pair copy starts{{$}}
# CHECK-NOT:   start_cycles
# CHECK:       pulse.drive {{.*}}start_cycles = 0{{[^0-9]}}
# CHECK-NOT:   start_cycles
# CHECK:       pulse.drive {{.*}}start_cycles = 40{{[^0-9]}}
# CHECK-NOT:   start_cycles
# CHECK:       pulse.shift_phase {{.*}}start_cycles = 80{{[^0-9]}}
# CHECK-NOT:   start_cycles
# CHECK-LABEL: // CASE: pair copy length{{$}}
# CHECK:       pulse.length_cycles = 80 : i64
# CHECK-LABEL: // CASE: pair shot{{$}}
# CHECK-DAG:   pulse.call @pair.limit1.1(
# CHECK-DAG:   <{duration_cycles = 80 : i64, start_cycles = 24 : i64}>
# CHECK-DAG:   <{duration_cycles = 24 : i64, start_cycles = 104 : i64}>


# ── Two limits give two copies; one limit shares its copy ────────────────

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
first = re.search(r"  func\.func private @three\.limit1\.2\(.*?\n  \}\n", one, re.S).group(0)
with_first = three.replace("  func.func @shot(", first + "  func.func @shot(")
again = scheduled(with_first, "rcp", max_drives=2, max_readouts=2)
reused = scheduled(with_first, "rcp", max_drives=1, max_readouts=2)
case("three one functions", one)
case("three two functions", two)
case("three two limits", two)
case("three again functions", again)
case("three again call", again)
case("three reused functions", reused)
case("three reused call", reused)

# CHECK-LABEL: // CASE: three one functions{{$}}
# CHECK-NOT:   {{func\.func (private )?@[a-zA-Z0-9_.]+\(}}
# CHECK:       {{func\.func (private )?@three\(}}
# CHECK-NOT:   {{func\.func (private )?@[a-zA-Z0-9_.]+\(}}
# CHECK:       {{func\.func (private )?@three\.limit1\.2\(}}
# CHECK-NOT:   {{func\.func (private )?@[a-zA-Z0-9_.]+\(}}
# CHECK:       {{func\.func (private )?@shot\(}}
# CHECK-NOT:   {{func\.func (private )?@[a-zA-Z0-9_.]+\(}}

# CHECK-LABEL: // CASE: three two functions{{$}}
# CHECK-NOT:   {{func\.func (private )?@[a-zA-Z0-9_.]+\(}}
# CHECK:       {{func\.func (private )?@three\(}}
# CHECK-NOT:   {{func\.func (private )?@[a-zA-Z0-9_.]+\(}}
# CHECK:       {{func\.func (private )?@three\.limit2\.3\.8\(}}
# CHECK-NOT:   {{func\.func (private )?@[a-zA-Z0-9_.]+\(}}
# CHECK:       {{func\.func (private )?@shot\(}}
# CHECK-NOT:   {{func\.func (private )?@[a-zA-Z0-9_.]+\(}}

# CHECK-LABEL: // CASE: three two limits{{$}}
# CHECK:       pulse.lane_limits = array<i64: 2, 3, 8, 0>, pulse.length_cycles = 88 : i64

# CHECK-LABEL: // CASE: three again functions{{$}}
# CHECK-NOT:   {{func\.func (private )?@[a-zA-Z0-9_.]+\(}}
# CHECK:       {{func\.func (private )?@three\(}}
# CHECK-NOT:   {{func\.func (private )?@[a-zA-Z0-9_.]+\(}}
# CHECK:       {{func\.func (private )?@three\.limit1\.2\(}}
# CHECK-NOT:   {{func\.func (private )?@[a-zA-Z0-9_.]+\(}}
# CHECK:       {{func\.func (private )?@three\.limit2\.2\(}}
# CHECK-NOT:   {{func\.func (private )?@[a-zA-Z0-9_.]+\(}}
# CHECK:       {{func\.func (private )?@shot\(}}
# CHECK-NOT:   {{func\.func (private )?@[a-zA-Z0-9_.]+\(}}

# CHECK-LABEL: // CASE: three again call{{$}}
# CHECK:       pulse.call @three.limit2.2(

# CHECK-LABEL: // CASE: three reused functions{{$}}
# CHECK-NOT:   {{func\.func (private )?@[a-zA-Z0-9_.]+\(}}
# CHECK:       {{func\.func (private )?@three\(}}
# CHECK-NOT:   {{func\.func (private )?@[a-zA-Z0-9_.]+\(}}
# CHECK:       {{func\.func (private )?@three\.limit1\.2\(}}
# CHECK-NOT:   {{func\.func (private )?@[a-zA-Z0-9_.]+\(}}
# CHECK:       {{func\.func (private )?@shot\(}}
# CHECK-NOT:   {{func\.func (private )?@[a-zA-Z0-9_.]+\(}}

# CHECK-LABEL: // CASE: three reused call{{$}}
# CHECK:       pulse.call @three.limit1.2(


# ── A readout gate copied hands each drive line on at its sync ─────────

kept_measure = scheduled(measure_shot(), "rcp", max_drives=4, max_readouts=1)
case("measure copy starts", function(kept_measure, "measure.limit4.1"))
case("measure shot drives", kept_measure[kept_measure.index("func.func @shot(") :])

# CHECK-LABEL: // CASE: measure copy starts{{$}}
# CHECK-NOT:   start_cycles = {{[0-9]}}
# CHECK:       start_cycles = 0{{[^0-9]}}
# CHECK-NOT:   start_cycles = {{[0-9]}}
# CHECK:       start_cycles = 64{{[^0-9]}}
# CHECK-NOT:   start_cycles = {{[0-9]}}
# CHECK-LABEL: // CASE: measure shot drives{{$}}
# CHECK-NOT:   pulse.drive {{.*}}start_cycles = {{[0-9]}}
# CHECK:       pulse.drive {{.*}}start_cycles = 0{{[^0-9]}}
# CHECK-NOT:   pulse.drive {{.*}}start_cycles = {{[0-9]}}
# CHECK:       pulse.drive {{.*}}start_cycles = 0{{[^0-9]}}
# CHECK-NOT:   pulse.drive {{.*}}start_cycles = {{[0-9]}}


# ── A definition without readouts: one copy for every latency ────────────

for latency in (0, 30):
    kept_latency = scheduled(
        _pair_shot(), "rcp", max_drives=1, max_readouts=1, readout_latency=latency
    )
    case(f"latency {latency} copies", kept_latency)
    case(f"latency {latency} limits", kept_latency)

# CHECK-LABEL: // CASE: latency 0 copies{{$}}
# CHECK-NOT:   {{func\.func (private )?@[a-zA-Z0-9_.]*\.limit[a-zA-Z0-9_.]*\(}}
# CHECK:       {{func\.func (private )?@pair\.limit1\.1\(}}
# CHECK-NOT:   {{func\.func (private )?@[a-zA-Z0-9_.]*\.limit[a-zA-Z0-9_.]*\(}}
# CHECK-LABEL: // CASE: latency 0 limits{{$}}
# CHECK:       pulse.lane_limits = array<i64: 1, 1, 0, 0>
# CHECK-LABEL: // CASE: latency 30 copies{{$}}
# CHECK-NOT:   {{func\.func (private )?@[a-zA-Z0-9_.]*\.limit[a-zA-Z0-9_.]*\(}}
# CHECK:       {{func\.func (private )?@pair\.limit1\.1\(}}
# CHECK-NOT:   {{func\.func (private )?@[a-zA-Z0-9_.]*\.limit[a-zA-Z0-9_.]*\(}}
# CHECK-LABEL: // CASE: latency 30 limits{{$}}
# CHECK:       pulse.lane_limits = array<i64: 1, 1, 0, 0>


# ── A copy whose function is not in the module is not copied again ───────

missing = (
    _pair_shot()
    .replace("func.func private @pair(", "func.func private @pair.limit2.1(")
    .replace("pulse.call @pair(", "pulse.call @pair.limit2.1(")
)
missing = re.sub(
    r"(func\.func private @pair\.limit2\.1\(.*?attributes \{)",
    r"\1pulse.lane_limits = array<i64: 2, 1, 0, 0>, pulse.scheduled_from = @pair, ",
    missing,
    count=1,
    flags=re.S,
)
module = native.MLIRPipeline().parse_to_module(missing)
try:
    module.schedule("rcp", max_drives=1, max_readouts=1)
except Exception:
    pass
case("missing function", module.print())

# CHECK-LABEL: // CASE: missing function{{$}}
# CHECK-NOT:   .limit2.1.limit
