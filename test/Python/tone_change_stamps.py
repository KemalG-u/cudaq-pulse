# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck --strict-whitespace %s

# Phase and frequency changes of a tone on the timeline: their stamps, and
# the changes no operation takes. Where a test pulled values out of the
# module with a regex, the script prints what that regex finds. Replaces,
# from tests/test_frames.py, the module checks of:
#   test_a_frequency_change_after_a_wait_is_made_at_its_end
#   test_frame_changes_are_stamped_on_the_timeline_with_no_duration
#   test_a_frame_change_no_operation_takes_is_kept_as_a_frame_update
#   test_a_program_whose_frame_changes_are_all_taken_has_no_frame_update
#   test_a_change_a_loop_carries_through_a_branch_is_a_frame_update_at_each_execution
#   test_a_change_in_a_loop_on_a_tone_it_does_not_play_keeps_the_loop_rolled
#   test_frames_that_persist_keep_the_last_changes_and_export_the_final_frame

import os
import re
import sys
from pathlib import Path

import cudaq_pulse as pulse
from cudaq_pulse import Controller, ControlSystem
from cudaq_pulse.quantum_systems import PhysicalQudit
from cudaq_pulse.quantum_systems._registry import ENV_VAR, register_quantum_system

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tests._handles import ladder_target  # noqa: E402

# As the suite does, the process quantum system is the ladder of 8192 qudits.
register_quantum_system("ladder", lambda arg: ladder_target(int(arg) if arg else 64))
os.environ[ENV_VAR] = "ladder:8192"
os.environ.setdefault("CUDAQ_PULSE_VERIFY", "1")

_FREQUENCY_HZ = 5.0e9
_CLOCK_GHZ = 2.0
_DEV = pulse.quantum_system(
    name="frames",
    clock_ghz=_CLOCK_GHZ,
    qudits={
        i: PhysicalQudit(i, _FREQUENCY_HZ + 1.0e7 * i, 50.0, 30.0, anharmonicity_hz=-2.0e8)
        for i in range(2)
    },
)
Q = _DEV.qudits
_PERSISTENT = ControlSystem(controllers=[Controller(persistent_frames=True)])


@pulse.kernel
def straight(q):
    d = get_drive_line(q)
    shift_phase(d.tone, 0.3)
    drive(d, square(16, 0.1))
    shift_frequency(d.tone, 2.0e6)
    drive(d, square(16, 0.1))
    wait(d, 40)
    drive(d, square(16, 0.1))
    set_phase(d.tone, 1.0)
    drive(d, square(16, 0.1))
    set_frequency(d.tone, 5.001e9)
    drive(d, square(16, 0.1))


@pulse.kernel
def looped(q):
    d = get_drive_line(q)
    shift_frequency(d.tone, 1.0e6)
    for _ in range(6):
        drive(d, square(16, 0.1))
        shift_phase(d.tone, 0.25)
        wait(d, 8)


@pulse.kernel
def trailing(q):
    d = get_drive_line(q)
    shift_frequency(d.tone, 3.0e6)
    drive(d, square(16, 0.1))
    wait(d, 40)
    shift_phase(d.tone, 0.4)
    set_frequency(d.tone, 5.002e9)


@pulse.kernel
def excursion(q):
    d = get_drive_line(q)
    drive(d, square(16, 0.1))
    shift_frequency(d.tone, 1.0e6)
    wait(d, 500)
    shift_frequency(d.tone, -1.0e6)
    drive(d, square(16, 0.1))
    wait(d, 40)
    set_frequency(d.tone, _FREQUENCY_HZ + 2.0e6)
    drive(d, square(16, 0.1))


@pulse.kernel
def untrailed(q):
    d = get_drive_line(q)
    shift_frequency(d.tone, 3.0e6)
    drive(d, square(16, 0.1))
    wait(d, 40)


@pulse.kernel
def branched_loop(q):
    d = get_drive_line(q)
    ro = get_readout_line(q)
    for _ in range(3):
        shift_phase(d.tone, 0.3)
        m = readout(ro, square(100, 0.05))
        sync(d, ro)
        if m:
            drive(d, square(16, 0.1))


@pulse.kernel
def idle(q, r):
    d = get_drive_line(q)
    e = get_drive_line(r)
    drive(d, square(16, 0.1))
    for _ in range(4):
        drive(e, square(16, 0.1))
        shift_phase(d.tone, 0.25)


def _compile(kernel, **options):
    return pulse.compile(kernel, quantum_system=_DEV, **options).lower(Q[0])


def case(name, text):
    print(f"// CASE: {name}")
    print(text)


# A frequency change after a wait is made at its end.
text = _compile(excursion).mlir()
case("excursion_stamps", repr(re.findall(r"pulse\.(\w+_frequency) .*start_cycles = (\d+)", text)))

# CHECK-LABEL: // CASE: excursion_stamps{{$}}
# CHECK-NEXT:  {{^}}[('shift_frequency', '16'), ('shift_frequency', '516'), ('set_frequency', '572')]{{$}}

# Changes are stamped on the timeline with no duration.
text = _compile(looped, unroll_threshold=0).mlir()
case("looped_shift_frequency", repr(re.findall(r"pulse\.shift_frequency [^<]*(<\{.*?\}>)", text)))
case("looped_shift_phase", repr(re.findall(r"pulse\.shift_phase [^<]*(<\{.*?\}> \{.*?\})", text)))
case("looped_exit_updates", text)
text = _compile(straight).mlir()
case("straight_stamps", repr(re.findall(r"pulse\.(\w+_\w+) .*start_cycles = (\d+)", text)))

# CHECK-LABEL: // CASE: looped_shift_frequency{{$}}
# CHECK-NEXT:  {{^}}['<{duration_cycles = 0 : i64, start_cycles = 0 : i64}>']{{$}}
# CHECK-LABEL: // CASE: looped_shift_phase{{$}}
# CHECK-NEXT:  {{^}}['<{duration_cycles = 0 : i64, period_cycles = array<i64: 24>, start_cycles = 16 : i64}> {pulse.carried = 0 : i64}']{{$}}
# CHECK-LABEL: // CASE: looped_exit_updates{{$}}
# CHECK:       pulse.exit_updates = array<i64: 0>
# CHECK-LABEL: // CASE: straight_stamps{{$}}
# CHECK-NEXT:  {{^}}[('shift_frequency', '16'), ('set_phase', '88'), ('set_frequency', '104')]{{$}}

# A change no operation takes is marked unconsumed.
text = pulse.compile(trailing, quantum_system=_DEV).lower(Q[0]).mlir()
case("trailing_shift_phase", text)
case("trailing_set_frequency", text)

# CHECK-LABEL: // CASE: trailing_shift_phase{{$}}
# CHECK:       {{pulse\.shift_phase .*pulse\.unconsumed}}
# CHECK-LABEL: // CASE: trailing_set_frequency{{$}}
# CHECK:       {{pulse\.set_frequency .*pulse\.unconsumed}}

# A program whose changes are all taken marks none.
for name, kernel in (("straight", straight), ("untrailed", untrailed)):
    case(f"all_taken_{name}", _compile(kernel, unroll_threshold=0).mlir())

# CHECK-LABEL: // CASE: all_taken_straight{{$}}
# CHECK-NOT:   pulse.unconsumed
# CHECK-NOT:   pulse.carried
# CHECK-LABEL: // CASE: all_taken_untrailed{{$}}
# CHECK-NOT:   pulse.unconsumed
# CHECK-NOT:   pulse.carried

# A change a loop carries through a branch (each outcome of the test).
for outcome in (0, 1):
    case(f"branched_loop_{outcome}", _compile(branched_loop, unroll_threshold=0).mlir())

# CHECK-LABEL: // CASE: branched_loop_0{{$}}
# CHECK:       pulse.unconsumed
# CHECK-LABEL: // CASE: branched_loop_1{{$}}
# CHECK:       pulse.unconsumed

# A change in a loop on a tone it does not drive keeps the loop rolled: each
# round changes the tone once the drive on it written before the loop ends
# (48 to 64), all at one cycle, so the four are one shift by their sum there,
# after the loop.
text = pulse.compile(idle, quantum_system=_DEV, unroll_threshold=0).lower(Q[0], Q[1]).mlir()
case("idle_shift_phase", repr(re.findall(r"pulse\.shift_phase [^<]*(<\{.*?\}> \{.*?\})", text)))

# CHECK-LABEL: // CASE: idle_shift_phase{{$}}
# CHECK-NEXT:  {{^}}['<{duration_cycles = 0 : i64, start_cycles = 64 : i64}> {pulse.unconsumed}']{{$}}

# With tones that persist, the last changes stay in the program.
text = pulse.compile(trailing, quantum_system=_DEV, control_system=_PERSISTENT).lower(Q[0]).mlir()
case("persistent", text)

# CHECK-LABEL: // CASE: persistent{{$}}
# CHECK:       pulse.shift_phase
