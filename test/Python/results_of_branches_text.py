# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck --strict-whitespace %s

# Kernels that branch on what an earlier branch gave: the loops their kept
# form holds, and the errors the simulation names an operation in.
# Replaces, from tests/runtime/test_results_of_branches.py:
#   test_a_branch_skipped_in_a_round_gives_nothing_an_earlier_round_gave
#   test_a_carried_result_a_skipped_branch_gave_is_not_the_one_of_the_round_before
#   test_a_kept_loop_is_a_loop_in_these_programs
#   test_a_round_behind_a_pending_result_of_a_left_loop_is_not_listed
#   test_a_condition_that_divides_by_zero_is_an_execution_error_in_every_run
#   test_a_number_a_branch_gives_is_a_result_the_simulation_does_not_compute

import math

import cudaq_pulse as pulse
from cudaq_pulse.classical import Link
from cudaq_pulse.ops import drive, get_drive_line, get_readout_line, readout, sync
from cudaq_pulse.quantum_systems import MicrowaveDrive, PhysicalQudit

_HALF_PI = math.pi / 40.0

_TARGET = pulse.quantum_system(
    name="branch-results",
    qudits={
        0: PhysicalQudit(
            index=0,
            frequency_hz=5.0e9,
            anharmonicity_hz=-200.0e6,
            t1_us=0.0,
            t2_star_us=0.0,
            drive=MicrowaveDrive(amplitude_scale_rad_per_ns=1.0),
        )
    },
)

_HEAD = "def k(q):\n    d = get_drive_line(q)\n    r = get_readout_line(q)\n"

_READ = "readout(r, square(200, 0.05))"

_TURN = f"drive(d, square(40, {_HALF_PI!r}))"

_MARK = "drive(d, square(40, 0.03))"


KERNELS = {
    "another result decides whether it is read again, every round": f"""
    m = {_READ}
    sync(d, r)
    {_TURN}
    sync(d, r)
    n = {_READ}
    for i in range(3):
        sync(d, r)
        if n:
            {_TURN}
            sync(d, r)
            m = {_READ}
        sync(d, r)
        if m:
            {_MARK}
        sync(d, r)
        {_TURN}
        sync(d, r)
        n = {_READ}
        sync(d, r)
""",
    "handed to the next round by an arm": f"""
    {_TURN}
    sync(d, r)
    n = {_READ}
    for i in range(3):
        sync(d, r)
        if n:
            {_MARK}
        sync(d, r)
        {_TURN}
        sync(d, r)
        x = {_READ}
        sync(d, r)
        if x:
            {_TURN}
            sync(d, r)
            n = {_READ}
""",
    "read by a loop in an arm": f"""
    m = {_READ}
    sync(d, r)
    {_TURN}
    sync(d, r)
    f = {_READ}
    sync(d, r)
    if f:
        for i in range(2):
            {_TURN}
            sync(d, r)
            m = {_READ}
            sync(d, r)
    sync(d, r)
    if m:
        {_MARK}
""",
    "read again in an arm, every round": f"""
    m = {_READ}
    for i in range(3):
        sync(d, r)
        if m:
            {_TURN}
            sync(d, r)
            m = {_READ}
    sync(d, r)
    if m:
        {_MARK}
""",
}


def _lowered(source: str, unroll_threshold: int):
    scope = dict(vars(pulse.ops))
    exec(_HEAD + source, scope)
    compiled = pulse.compile(
        pulse.kernel(scope["k"]), quantum_system=_TARGET, unroll_threshold=unroll_threshold
    )
    return compiled.lower(_TARGET.qudits[0])


QS = pulse.quantum_system("transmon_surface17")

Q0 = QS.qudits[0]

CS = pulse.ControlSystem(links={"controller": Link(fixed_ns=4, feedback_ns=8, slots=4)})


@pulse.kernel(loop_exit="run_out")
def left_on_a_result(qudit, tries: int):
    d = get_drive_line(qudit)
    r = get_readout_line(qudit)
    half = d.get_calibration(pulse.gates.X90)
    ro = r.get_calibration(pulse.gates.READOUT)
    for _ in range(tries):
        drive(d, half)
        sync(d, r)
        m = readout(r, ro)
        sync(d, r)
        if not m:
            break


@pulse.classical(max_latency_ns=200, link="controller")
def count(syndrome: pulse.Bits) -> int:
    return int(syndrome[0])


@pulse.kernel
def a_division_by_an_answer(qudit):
    d = get_drive_line(qudit)
    r = get_readout_line(qudit)
    half = d.get_calibration(pulse.gates.X90)
    ro = r.get_calibration(pulse.gates.READOUT)
    drive(d, half)
    sync(d, r)
    m = readout(r, ro)
    sync(d, r)
    a = count.submit([m]).result()
    b = count.submit([m]).result()
    if a // b > 0:
        drive(d, half)


_TEXT_HEAD = """
module {
  func.func private @odd(%q: !pulse.qudit) attributes {pulse.schedule_state =
        #pulse.schedule_state<timed>} {
    %d, %t = pulse.get_drive_line %q : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %n = arith.constant 16 : i64
    %amp = arith.constant 0.5 : f64
    %zero = arith.constant 0.0 : f64
    %w = pulse.square %n, %amp, %zero : i64, f64, f64 -> !pulse.waveform
    %one = arith.constant 1 : i64
    %two = arith.constant 2 : i64
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c3 = arith.constant 3 : index
    %yes = arith.constant true
    %no = arith.constant false
    %shifted = arith.shli %one, %one : i64
    %even = arith.cmpi eq, %shifted, %two : i64
"""

_TEXT_DRIVE = """\
      %d1, %t1 = pulse.drive %d, %w, %t <{duration_cycles = 16 : i64, start_cycles = 0 : i64}> :
            !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
"""

_TEXT_TAIL = "    return\n  }\n}\n"


def _excited(body: str) -> float:
    program = pulse.load(_TEXT_HEAD + body + _TEXT_TAIL, entry="odd", qudits=[Q0])
    return float(pulse.simulate(program, levels=2).density_matrix[1, 1].real)


def case(name, text):
    print(f"// CASE: {name}")
    print(text)


# test_a_branch_skipped_in_a_round_gives_nothing_an_earlier_round_gave
case(
    "skipped",
    _lowered(KERNELS["another result decides whether it is read again, every round"], 0).mlir(),
)
# CHECK-LABEL: // CASE: skipped{{$}}
# CHECK:       scf.for
# CHECK-NOT:   scf.for

# test_a_carried_result_a_skipped_branch_gave_is_not_the_one_of_the_round_before
case("carried", _lowered(KERNELS["handed to the next round by an arm"], 0).mlir())
# CHECK-LABEL: // CASE: carried{{$}}
# CHECK:       scf.for
# CHECK-NOT:   scf.for

# test_a_kept_loop_is_a_loop_in_these_programs
for label, name in (
    ("again_every_round", "read again in an arm, every round"),
    ("loop_in_an_arm", "read by a loop in an arm"),
):
    case(f"{label}_kept", _lowered(KERNELS[name], 0).mlir())
    case(f"{label}_written_out", _lowered(KERNELS[name], 10**6).mlir())
# CHECK-LABEL: // CASE: again_every_round_kept{{$}}
# CHECK:       scf.for
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: again_every_round_written_out{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: loop_in_an_arm_kept{{$}}
# CHECK:       scf.for
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: loop_in_an_arm_written_out{{$}}
# CHECK-NOT:   scf.for

# test_a_round_behind_a_pending_result_of_a_left_loop_is_not_listed
case("left_loop", pulse.compile(left_on_a_result, control_system=CS).lower(Q0, 4).mlir())
# CHECK-LABEL: // CASE: left_loop{{$}}
# CHECK:       scf.for
# CHECK-NOT:   scf.for

# test_a_condition_that_divides_by_zero_is_an_execution_error_in_every_run:
# the divisor is an answer, and the message says what stands for one that
# is not given yet.
program = pulse.compile(a_division_by_an_answer, control_system=CS).lower(Q0)
try:
    pulse.simulate(program, levels=2)
except pulse.ExecutionError as error:
    case("division", str(error))
# CHECK-LABEL: // CASE: division{{$}}
# CHECK:       (`arith.floordivsi` divides by zero; an answer `pulse.simulate` does not have yet counts as 0)

# test_a_number_a_branch_gives_is_a_result_the_simulation_does_not_compute
body = (
    "    %v = scf.if %yes -> (i64) {\n      scf.yield %one : i64\n    } else {\n"
    "      scf.yield %two : i64\n    }\n    %is = arith.cmpi eq, %v, %one : i64\n"
    "    scf.if %is {\n" + _TEXT_DRIVE + "    }\n"
)
try:
    _excited(body)
except pulse.ExecutionError as error:
    case("number_of_a_branch", str(error))
# CHECK-LABEL: // CASE: number_of_a_branch{{$}}
# CHECK:       (it reads a result of `scf.if`, which the simulation does not compute)
