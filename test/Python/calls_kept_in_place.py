# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck %s

# Calls placed as their operations written in place, and the op_starts a
# call states where those operations do not start at its own start. The
# programs are those of tests/test_calls_kept.py and
# tests/test_calls_kept_controllers.py, imported from the source tree.
# Replaces, from tests/test_calls_kept.py, the module checks of:
#   test_a_call_whose_tone_change_a_loop_moves_apart_leaves_the_other_calls_in_place
#   test_a_call_whose_function_starts_after_a_gap_starts_at_its_first_operation
#   test_a_call_on_delayed_lines_lasts_until_its_operations_placed_end
#   test_a_call_that_only_changes_tones_starts_at_its_change
# and from tests/test_calls_kept_controllers.py, those of:
#   test_a_change_written_beside_calls_in_a_loop_is_made_as_in_place
#   test_the_event_tree_of_calls_on_coupling_lines_is_the_one_written_out
#   test_the_readers_of_coupling_lines_take_a_calls_op_starts

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tests._calls_kept_programs import Machine, Program  # noqa: E402
from tests.test_calls_kept import (  # noqa: E402
    _DELAYED_DZ2,
    _TIMED,
    _TONES_ONLY,
    _TYPES,
    DELAYED_DZ2_MACHINE,
    POLICIES,
    _as_calls_and_in_place,
    _gate_loop_program,
    _kept_and_in_place,
    _waveform,
    scheduled,
)
from tests.test_calls_kept_controllers import (  # noqa: E402
    _COUPLED_CALL,
    BESIDE_CALLS,
    _coupling_first,
)
from tests.test_calls_kept_controllers import scheduled as scheduled_on  # noqa: E402

# Under "alap_rcp" the second call in the loop of _gate_loop_program has its
# drive move by 48 cycles a round and its phase change, written in place, by
# 32: that call's change keeps the place the schedule gave it beside its
# drive (two changes in the rounds). The changes of every other call, in the
# loop's first round taken out of it and after the loop, are placed as
# written in place, at 0, 48 and 128 cycles.
_, written, in_place = _as_calls_and_in_place(
    _gate_loop_program(False), _gate_loop_program(True), "alap_rcp"
)
outside = [
    [op for op in ops if "shift_phase" in op and "period_cycles" not in op]
    for ops in (written, in_place)
]
print("// CASE: a tone change a loop moves apart")
print(f"changes outside the rounds as written in place: {outside[0] == outside[1]}")
starts = [re.search(r"start_cycles = (\d+)", op)[1] for op in outside[1]]
print(f"their starts: {starts}")
rounds = [op for op in written if "period_cycles" in op and "shift_phase" in op]
print(f"changes in the rounds: {len(rounds)}")
# CHECK-LABEL: // CASE: a tone change a loop moves apart
# CHECK-NEXT:  changes outside the rounds as written in place: True
# CHECK-NEXT:  their starts: ['0', '48', '128']
# CHECK-NEXT:  changes in the rounds: 2

# g's only drive starts at its cycle 8 (a gap its writer left without a
# wait). The call follows a 40-cycle drive on the same line: written in
# place, g's drive starts at 40, and so does the call, which lasts 40 cycles
# and gives the drive its start (0) rather than reaching back over the drive
# before it.
GAP_FIRST = (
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
    print(f"// CASE: a function that starts after a gap policy={policy}")
    print(scheduled(GAP_FIRST, policy))
# CHECK-LABEL: // CASE: a function that starts after a gap policy=asap
# CHECK:       pulse.call @g({{[^)]*}}) <{duration_cycles = 40 : i64, op_starts = array<i64: 0>, start_cycles = 40 : i64}>
# CHECK-LABEL: // CASE: a function that starts after a gap policy=alap
# CHECK:       pulse.call @g({{[^)]*}}) <{duration_cycles = 40 : i64, op_starts = array<i64: 0>, start_cycles = 40 : i64}>
# CHECK-LABEL: // CASE: a function that starts after a gap policy=rcp
# CHECK:       pulse.call @g({{[^)]*}}) <{duration_cycles = 40 : i64, op_starts = array<i64: 0>, start_cycles = 40 : i64}>
# CHECK-LABEL: // CASE: a function that starts after a gap policy=alap_rcp
# CHECK:       pulse.call @g({{[^)]*}}) <{duration_cycles = 40 : i64, op_starts = array<i64: 0>, start_cycles = 40 : i64}>

# The copy of dz2 for q0's delay lasts 43 cycles, its change at the end;
# placed as written in place, the change is made as soon as q0's x is done,
# and the call ends with its operations: a call of dz2 that states op_starts
# (its drive's, then its change's) lasts until the later of its drive's end
# (40 cycles) and its change.
for policy in POLICIES:
    kept, _ = _kept_and_in_place(_DELAYED_DZ2, policy, DELAYED_DZ2_MACHINE)
    ends = True
    for call in re.findall(r"pulse\.call @dz2\S* .*", kept.print()):
        starts = re.search(r"op_starts = array<i64: (\d+), (\d+)>", call)
        if starts:
            drive, change = int(starts.group(1)), int(starts.group(2))
            ends &= f"duration_cycles = {max(drive + 40, change)} :" in call
    print(f"// CASE: dz2 on delayed lines policy={policy}")
    print(f"each call ends with its operations: {ends}")
# CHECK-LABEL: // CASE: dz2 on delayed lines policy=asap
# CHECK-NEXT:  each call ends with its operations: True
# CHECK-LABEL: // CASE: dz2 on delayed lines policy=alap
# CHECK-NEXT:  each call ends with its operations: True
# CHECK-LABEL: // CASE: dz2 on delayed lines policy=rcp
# CHECK-NEXT:  each call ends with its operations: True
# CHECK-LABEL: // CASE: dz2 on delayed lines policy=alap_rcp
# CHECK-NEXT:  each call ends with its operations: True

# A call of a function that only changes tones (fc, zc, pz2) starts at its
# change: it lasts no time and states no op_starts.
for policy in POLICIES:
    kept, _ = _kept_and_in_place(_TONES_ONLY, policy)
    printed = kept.print()
    calls = [
        call
        for name in ("fc", "zc", "pz2")
        for call in re.findall(rf"pulse\.call @{name}\(.*", printed)
    ]
    print(f"// CASE: calls that only change tones policy={policy}")
    print(f"none states op_starts: {all('op_starts' not in call for call in calls)}")
    print(f"each lasts no time: {all('duration_cycles = 0 :' in call for call in calls)}")
# CHECK-LABEL: // CASE: calls that only change tones policy=asap
# CHECK-NEXT:  none states op_starts: True
# CHECK-NEXT:  each lasts no time: True
# CHECK-LABEL: // CASE: calls that only change tones policy=alap
# CHECK-NEXT:  none states op_starts: True
# CHECK-NEXT:  each lasts no time: True
# CHECK-LABEL: // CASE: calls that only change tones policy=rcp
# CHECK-NEXT:  none states op_starts: True
# CHECK-NEXT:  each lasts no time: True
# CHECK-LABEL: // CASE: calls that only change tones policy=alap_rcp
# CHECK-NEXT:  none states op_starts: True
# CHECK-NEXT:  each lasts no time: True

# Tone changes written between calls in a loop (rz), on two controllers
# whose lines have different delays: the loop is kept.
for delays in ((3, 0, 0, 0), (0, 5, 0, 0)):
    machine = Machine((1, 1), (0, 1, 0, 1), delays=delays)
    for policy in POLICIES:
        kept = scheduled_on(Program(2, [(5, BESIDE_CALLS)]).text("kept", machine), policy)
        print(f"// CASE: changes beside calls delays={delays} policy={policy}")
        print(f"loops: {kept.print().count('scf.for')}")
# CHECK-COUNT-8: {{^loops: [1-9]}}

# A call that takes a coupling line states op_starts, as soon as possible;
# so does one that follows the caller's pulse on the coupling line, under
# every policy.
print("// CASE: a call on a coupling line policy=asap")
print(scheduled_on(_COUPLED_CALL.read_text(), "asap").print())
# CHECK-LABEL: // CASE: a call on a coupling line policy=asap
# CHECK:       pulse.call @flux(
# CHECK-SAME:  op_starts
for policy in POLICIES:
    print(f"// CASE: a call after a pulse on its coupling line policy={policy}")
    print(scheduled_on(_coupling_first(), policy).print())
# CHECK-LABEL: // CASE: a call after a pulse on its coupling line policy=asap
# CHECK:       pulse.call @flux(
# CHECK-SAME:  op_starts
# CHECK-LABEL: // CASE: a call after a pulse on its coupling line policy=alap
# CHECK:       pulse.call @flux(
# CHECK-SAME:  op_starts
# CHECK-LABEL: // CASE: a call after a pulse on its coupling line policy=rcp
# CHECK:       pulse.call @flux(
# CHECK-SAME:  op_starts
# CHECK-LABEL: // CASE: a call after a pulse on its coupling line policy=alap_rcp
# CHECK:       pulse.call @flux(
# CHECK-SAME:  op_starts
