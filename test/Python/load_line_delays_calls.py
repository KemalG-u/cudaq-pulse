# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck --strict-whitespace %s

# pulse.load on a control system with line delays: a function scheduled on
# load has its calls written out, and a tone's frequency change moves with
# its line's delay. Replaces, from tests/test_load_line_delays.py:
#   test_a_function_scheduled_on_load_is_the_compiled_program
#   test_a_change_of_a_tone_moves_with_the_line_it_was_fetched_with

import os
import re
import sys
import types
from pathlib import Path

import cudaq_pulse as pulse
from cudaq_pulse.controller import DriveLine, ReadoutLine
from cudaq_pulse.ops import (
    drive,
    get_drive_line,
    get_readout_line,
    readout,
    shift_frequency,
    square,
    sync,
)
from cudaq_pulse.quantum_systems._registry import ENV_VAR, register_quantum_system

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tests._handles import ladder_target  # noqa: E402

# As tests/conftest.py does.
register_quantum_system("ladder", lambda arg: ladder_target(int(arg) if arg else 64))
os.environ[ENV_VAR] = "ladder:8192"
os.environ.setdefault("CUDAQ_PULSE_VERIFY", "1")


def case(name, text):
    print(f"// CASE: {name}")
    print(text)


# From tests/test_load_schedule.py.
POLICIES = ("asap", "alap", "rcp", "alap_rcp")
T = "!pulse.drive_line, !pulse.tone"


def module_of(lowered, link):
    text = lowered.mlir()
    allocated = re.findall(r"(%\w+) = pulse\.qudit_alloc \{qudit = (\d+) : i64\}", text)
    assert allocated
    text = re.sub(r"^ *%\w+ = pulse\.qudit_alloc .*\n", "", text, flags=re.M)
    arguments = ", ".join(f"{name}: !pulse.qudit" for name, _ in allocated)
    assert "func.func @main()" in text
    text = text.replace("func.func @main()", f"func.func @main({arguments})")
    text = re.sub(r" \{frequency_hz = [^}]*\}", "", text)
    assert link is None
    return text, [int(index) for _, index in allocated]


def unscheduled(text):
    assert "pulse.schedule_state = #pulse.schedule_state<timed>" in text
    text = text.replace("pulse.schedule_state = #pulse.schedule_state<timed>", "")
    text = re.sub(r"attributes \{\s*,?\s*\}", "", text)
    text = re.sub(r"duration_cycles = \d+ : i64, ", "", text)
    text = re.sub(r"period_cycles = array<i64: [^>]*>, ", "", text)
    text = re.sub(r",? ?start_cycles = \d+ : i64", "", text)
    text = text.replace(" <{}>", "")
    assert "start_cycles" not in text and "duration_cycles" not in text
    return text


GATE = f"""
  func.func private @gate16(%d: !pulse.drive_line, %t: !pulse.tone) -> ({T}) attributes
      {{pulse.length_cycles = 16 : i64, pulse.schedule_state = #pulse.schedule_state<timed>}} {{
    %n = arith.constant 16 : i64
    %amp = arith.constant 0.5 : f64
    %zero = arith.constant 0.0 : f64
    %w = pulse.square %n, %amp, %zero : i64, f64, f64 -> !pulse.waveform
    %d1, %t1 = pulse.drive %d, %w, %t <{{duration_cycles = 16 : i64, start_cycles = 0 : i64}}> :
          !pulse.drive_line, !pulse.waveform, !pulse.tone -> {T}
    return %d1, %t1 : {T}
  }}
"""


def with_calls(text):
    text, found = re.subn(
        r"= pulse\.drive (%[\w#]+), %[\w#]+, (%[\w#]+) : "
        r"!pulse\.drive_line, !pulse\.waveform, !pulse\.tone -> !pulse\.drive_line, !pulse\.tone",
        rf"= pulse.call @gate16(\1, \2) : ({T}) -> ({T})",
        text,
    )
    assert found
    assert text.count("  func.func @main(") == 1
    return text.replace("  func.func @main(", GATE + "  func.func @main(", 1)


# From tests/test_load_line_delays.py.
@pulse.kernel
def measured_round(a, c):
    da = get_drive_line(a)
    ro = get_readout_line(a)
    dc = get_drive_line(c)
    drive(da, square(16, 0.5))
    shift_frequency(da.tone, 2.0e6)
    drive(da, square(16, 0.5))
    drive(dc, square(16, 0.5))
    sync(da, ro, dc)
    m = readout(ro, square(100, 0.05))
    sync(da, ro, dc)
    if m:
        drive(dc, square(16, 0.5))
    drive(da, square(16, 0.5))


@pulse.kernel
def unread_round(a, c):
    da = get_drive_line(a)
    ro = get_readout_line(a)
    dc = get_drive_line(c)
    drive(da, square(16, 0.5))
    shift_frequency(da.tone, 2.0e6)
    drive(da, square(16, 0.5))
    drive(dc, square(16, 0.5))
    sync(da, ro, dc)
    readout(ro, square(100, 0.05))
    sync(da, ro, dc)
    drive(dc, square(16, 0.5))
    drive(da, square(16, 0.5))


def delayed(drive_ns, readout_ns, **controller):
    return pulse.ControlSystem(
        controllers=[
            pulse.Controller(
                drive_lines=[DriveLine(0, delay_ns=drive_ns), DriveLine(1)],
                readout_lines=[ReadoutLine(0, delay_ns=readout_ns), ReadoutLine(1)],
                **controller,
            )
        ]
    )


MACHINES = {
    "cycles": ((1.5, 2.5), {}),
    "fine": ((2.3, 3.0), {"clock_ghz": 1.0, "max_fine_delay_ns": 1.0}),
}


def machines(name):
    delays, fields = MACHINES[name]
    return delayed(*delays, **fields), delayed(0.0, 0.0, **fields)


def compiled_on(kernel, machine, policy):
    system = pulse.quantum_system("transmon_surface17")
    return pulse.compile(
        kernel, quantum_system=system, control_system=machine, schedule=policy
    ).lower(system.qudits[0], system.qudits[1])


def as_written(lowered):
    text = lowered.mlir().replace("schedule_state<placed>", "schedule_state<timed>")
    text, indices = module_of(types.SimpleNamespace(mlir=lambda: text), None)
    system = pulse.quantum_system("transmon_surface17")
    return text, [system.qudits[i] for i in indices]


# test_a_function_scheduled_on_load_is_the_compiled_program: no call is left.
for machine in MACHINES:
    for calls in (False, True):
        for policy in POLICIES:
            control, _ = machines(machine)
            compiled = compiled_on(measured_round, control, policy)
            text, qudits = as_written(compiled)
            bare = unscheduled(text)
            if calls:
                bare = with_calls(bare)
            loaded = pulse.load(
                bare, entry="main", qudits=qudits, control_system=control, schedule=policy
            )
            ids = "as_calls" if calls else "in_place"
            case(f"scheduled_on_load_{machine}_{ids}_{policy}", loaded.mlir())
# CHECK-LABEL: // CASE: scheduled_on_load_cycles_in_place_asap{{$}}
# CHECK-NOT:   pulse.call
# CHECK-LABEL: // CASE: scheduled_on_load_cycles_in_place_alap{{$}}
# CHECK-NOT:   pulse.call
# CHECK-LABEL: // CASE: scheduled_on_load_cycles_in_place_rcp{{$}}
# CHECK-NOT:   pulse.call
# CHECK-LABEL: // CASE: scheduled_on_load_cycles_in_place_alap_rcp{{$}}
# CHECK-NOT:   pulse.call
# CHECK-LABEL: // CASE: scheduled_on_load_cycles_as_calls_asap{{$}}
# CHECK-NOT:   pulse.call
# CHECK-LABEL: // CASE: scheduled_on_load_cycles_as_calls_alap{{$}}
# CHECK-NOT:   pulse.call
# CHECK-LABEL: // CASE: scheduled_on_load_cycles_as_calls_rcp{{$}}
# CHECK-NOT:   pulse.call
# CHECK-LABEL: // CASE: scheduled_on_load_cycles_as_calls_alap_rcp{{$}}
# CHECK-NOT:   pulse.call
# CHECK-LABEL: // CASE: scheduled_on_load_fine_in_place_asap{{$}}
# CHECK-NOT:   pulse.call
# CHECK-LABEL: // CASE: scheduled_on_load_fine_in_place_alap{{$}}
# CHECK-NOT:   pulse.call
# CHECK-LABEL: // CASE: scheduled_on_load_fine_in_place_rcp{{$}}
# CHECK-NOT:   pulse.call
# CHECK-LABEL: // CASE: scheduled_on_load_fine_in_place_alap_rcp{{$}}
# CHECK-NOT:   pulse.call
# CHECK-LABEL: // CASE: scheduled_on_load_fine_as_calls_asap{{$}}
# CHECK-NOT:   pulse.call
# CHECK-LABEL: // CASE: scheduled_on_load_fine_as_calls_alap{{$}}
# CHECK-NOT:   pulse.call
# CHECK-LABEL: // CASE: scheduled_on_load_fine_as_calls_rcp{{$}}
# CHECK-NOT:   pulse.call
# CHECK-LABEL: // CASE: scheduled_on_load_fine_as_calls_alap_rcp{{$}}
# CHECK-NOT:   pulse.call

# test_a_change_of_a_tone_moves_with_the_line_it_was_fetched_with: the
# first frequency change starts 3 cycles later once loaded on the line
# delayed by 1.5 ns.
control = delayed(1.5, 0.0)
text, qudits = as_written(compiled_on(unread_round, delayed(0.0, 0.0), "asap"))
case("tone_written", text)
loaded = pulse.load(text, entry="main", qudits=qudits, control_system=control)
case("tone_loaded", loaded.mlir())
# CHECK-LABEL: // CASE: tone_written{{$}}
# CHECK:       pulse.shift_frequency {{.*}}start_cycles = [[#%u,WRITTEN:]]
# CHECK-LABEL: // CASE: tone_loaded{{$}}
# CHECK-NOT:   pulse.shift_frequency {{.*}}start_cycles = {{[0-9]}}
# CHECK:       pulse.shift_frequency {{.*}}start_cycles = [[#WRITTEN+3]]{{([^0-9]|$)}}
