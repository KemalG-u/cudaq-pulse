# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck --strict-whitespace %s

# Kernels whose loop is left while the program runs, compiled with
# loop_exit="run_out": the loop is kept as one loop that runs its budget.
# Replaces, from tests/test_loop_exit_run_out.py:
#   test_the_four_kernels_compile_to_one_loop_that_runs_its_budget
#   test_a_reset_inside_rounds_compiles_to_two_loops_of_fixed_length
#   test_a_left_loop_that_carries_a_result_reads_what_python_reads
#   test_the_compilation_says_what_to_do
#   test_a_kernel_of_any_placement_has_its_choice
#   test_idle_replacement_keeps_the_choice_and_issues_no_unit_warnings
#   test_a_short_loop_is_kept_and_left_too
#   test_another_unroll_threshold_with_the_choice_is_refused
#   test_short_loops_kept_as_loops_are_the_same_program
#   test_compile_with_the_choice_compiles_a_twin_of_the_kernel
#   test_the_choice_is_the_compilation_s_not_a_called_kernel_s
#   test_the_kernel_called_has_its_choice
#   test_the_compilation_s_choice_is_taken_before_the_kernel_s
#   test_unit_warnings_are_issued_with_the_choice

import pickle

import cudaq_pulse as pulse
from cudaq_pulse.classical import Link

QS = pulse.quantum_system("transmon_surface17")
Q0 = QS.qudits[0]
CS = pulse.ControlSystem(links={"controller": Link(fixed_ns=4, feedback_ns=8, slots=4)})


def case(name, text):
    print(f"// CASE: {name}")
    print(text)


@pulse.classical(max_latency_ns=200, link="controller")
def stop(syndrome: pulse.Bits) -> bool:
    return bool(syndrome[0])


@pulse.classical(max_latency_ns=200, link="controller")
def released() -> bool:
    return False


@pulse.kernel(loop_exit="run_out")
def prepare_until_heralded(qudit, tries: int):
    d = get_drive_line(qudit)
    r = get_readout_line(qudit)
    half = d.get_calibration(pulse.gates.X90)
    ro = r.get_calibration(pulse.gates.READOUT)
    for _ in range(tries):
        drive(d, half)
        sync(d, r)
        herald = readout(r, ro)
        sync(d, r)
        if not herald:
            break


@pulse.kernel(loop_exit="run_out")
def reset_until_zero(qudit, tries: int):
    d = get_drive_line(qudit)
    r = get_readout_line(qudit)
    flip = d.get_calibration(pulse.gates.X)
    ro = r.get_calibration(pulse.gates.READOUT)
    for _ in range(tries):
        m = readout(r, ro)
        sync(d, r)
        if not m:
            break
        drive(d, flip)
        sync(d, r)


@pulse.kernel(loop_exit="run_out")
def rounds_until_released(qudit, budget: int):
    d = get_drive_line(qudit)
    r = get_readout_line(qudit)
    flip = d.get_calibration(pulse.gates.X)
    ro = r.get_calibration(pulse.gates.READOUT)
    for _ in range(budget):
        drive(d, flip)
        sync(d, r)
        readout(r, ro)
        sync(d, r)
        if released.submit().result():
            break
    drive(d, flip)


@pulse.kernel(loop_exit="run_out")
def rounds_until_decoder_stops(qudit, budget: int):
    d = get_drive_line(qudit)
    r = get_readout_line(qudit)
    flip = d.get_calibration(pulse.gates.X)
    ro = r.get_calibration(pulse.gates.READOUT)
    for _ in range(budget):
        drive(d, flip)
        sync(d, r)
        s = readout(r, ro)
        sync(d, r)
        if stop.submit([s]).result():
            break


FOUR = [
    prepare_until_heralded,
    reset_until_zero,
    rounds_until_released,
    rounds_until_decoder_stops,
]

# Every kernel at every budget: one scf.for, no pulse.leave_if, a pulse.run_out.
for kernel in FOUR:
    for budget in (1, 2, 16):
        text = pulse.compile(kernel, control_system=CS).lower(Q0, budget).mlir()
        name = f"four_{kernel.__name__}_{budget}"
        case(f"{name}_for", text)
        case(f"{name}_not", text)
        case(name, text)

# CHECK-LABEL: // CASE: four_prepare_until_heralded_1_for{{$}}
# CHECK-COUNT-1: scf.for
# CHECK-NOT:     scf.for
# CHECK-LABEL: // CASE: four_prepare_until_heralded_1_not{{$}}
# CHECK-NOT:     pulse.leave_if
# CHECK-LABEL: // CASE: four_prepare_until_heralded_1{{$}}
# CHECK:         pulse.run_out
# CHECK-LABEL: // CASE: four_prepare_until_heralded_2_for{{$}}
# CHECK-COUNT-1: scf.for
# CHECK-NOT:     scf.for
# CHECK-LABEL: // CASE: four_prepare_until_heralded_2_not{{$}}
# CHECK-NOT:     pulse.leave_if
# CHECK-LABEL: // CASE: four_prepare_until_heralded_2{{$}}
# CHECK:         pulse.run_out
# CHECK-LABEL: // CASE: four_prepare_until_heralded_16_for{{$}}
# CHECK-COUNT-1: scf.for
# CHECK-NOT:     scf.for
# CHECK-LABEL: // CASE: four_prepare_until_heralded_16_not{{$}}
# CHECK-NOT:     pulse.leave_if
# CHECK-LABEL: // CASE: four_prepare_until_heralded_16{{$}}
# CHECK:         pulse.run_out
# CHECK-LABEL: // CASE: four_reset_until_zero_1_for{{$}}
# CHECK-COUNT-1: scf.for
# CHECK-NOT:     scf.for
# CHECK-LABEL: // CASE: four_reset_until_zero_1_not{{$}}
# CHECK-NOT:     pulse.leave_if
# CHECK-LABEL: // CASE: four_reset_until_zero_1{{$}}
# CHECK:         pulse.run_out
# CHECK-LABEL: // CASE: four_reset_until_zero_2_for{{$}}
# CHECK-COUNT-1: scf.for
# CHECK-NOT:     scf.for
# CHECK-LABEL: // CASE: four_reset_until_zero_2_not{{$}}
# CHECK-NOT:     pulse.leave_if
# CHECK-LABEL: // CASE: four_reset_until_zero_2{{$}}
# CHECK:         pulse.run_out
# CHECK-LABEL: // CASE: four_reset_until_zero_16_for{{$}}
# CHECK-COUNT-1: scf.for
# CHECK-NOT:     scf.for
# CHECK-LABEL: // CASE: four_reset_until_zero_16_not{{$}}
# CHECK-NOT:     pulse.leave_if
# CHECK-LABEL: // CASE: four_reset_until_zero_16{{$}}
# CHECK:         pulse.run_out
# CHECK-LABEL: // CASE: four_rounds_until_released_1_for{{$}}
# CHECK-COUNT-1: scf.for
# CHECK-NOT:     scf.for
# CHECK-LABEL: // CASE: four_rounds_until_released_1_not{{$}}
# CHECK-NOT:     pulse.leave_if
# CHECK-LABEL: // CASE: four_rounds_until_released_1{{$}}
# CHECK:         pulse.run_out
# CHECK-LABEL: // CASE: four_rounds_until_released_2_for{{$}}
# CHECK-COUNT-1: scf.for
# CHECK-NOT:     scf.for
# CHECK-LABEL: // CASE: four_rounds_until_released_2_not{{$}}
# CHECK-NOT:     pulse.leave_if
# CHECK-LABEL: // CASE: four_rounds_until_released_2{{$}}
# CHECK:         pulse.run_out
# CHECK-LABEL: // CASE: four_rounds_until_released_16_for{{$}}
# CHECK-COUNT-1: scf.for
# CHECK-NOT:     scf.for
# CHECK-LABEL: // CASE: four_rounds_until_released_16_not{{$}}
# CHECK-NOT:     pulse.leave_if
# CHECK-LABEL: // CASE: four_rounds_until_released_16{{$}}
# CHECK:         pulse.run_out
# CHECK-LABEL: // CASE: four_rounds_until_decoder_stops_1_for{{$}}
# CHECK-COUNT-1: scf.for
# CHECK-NOT:     scf.for
# CHECK-LABEL: // CASE: four_rounds_until_decoder_stops_1_not{{$}}
# CHECK-NOT:     pulse.leave_if
# CHECK-LABEL: // CASE: four_rounds_until_decoder_stops_1{{$}}
# CHECK:         pulse.run_out
# CHECK-LABEL: // CASE: four_rounds_until_decoder_stops_2_for{{$}}
# CHECK-COUNT-1: scf.for
# CHECK-NOT:     scf.for
# CHECK-LABEL: // CASE: four_rounds_until_decoder_stops_2_not{{$}}
# CHECK-NOT:     pulse.leave_if
# CHECK-LABEL: // CASE: four_rounds_until_decoder_stops_2{{$}}
# CHECK:         pulse.run_out
# CHECK-LABEL: // CASE: four_rounds_until_decoder_stops_16_for{{$}}
# CHECK-COUNT-1: scf.for
# CHECK-NOT:     scf.for
# CHECK-LABEL: // CASE: four_rounds_until_decoder_stops_16_not{{$}}
# CHECK-NOT:     pulse.leave_if
# CHECK-LABEL: // CASE: four_rounds_until_decoder_stops_16{{$}}
# CHECK:         pulse.run_out


@pulse.kernel(loop_exit="run_out")
def reset_in_rounds(qudit, rounds: int, tries: int):
    """A conditional reset inside the rounds: the reset loop is the last
    statement of its round."""
    d = get_drive_line(qudit)
    r = get_readout_line(qudit)
    flip = d.get_calibration(pulse.gates.X)
    ro = r.get_calibration(pulse.gates.READOUT)
    for _ in range(rounds):
        drive(d, flip)
        sync(d, r)
        for _ in range(tries):
            m = readout(r, ro)
            sync(d, r)
            if not m:
                break
            drive(d, flip)
            sync(d, r)


text = pulse.compile(reset_in_rounds, control_system=CS).lower(Q0, 3, 4).mlir()
case("in_rounds_for", text)
case("in_rounds_not", text)
case("in_rounds_run_out", text)

# CHECK-LABEL: // CASE: in_rounds_for{{$}}
# CHECK-COUNT-2: scf.for
# CHECK-NOT:     scf.for
# CHECK-LABEL: // CASE: in_rounds_not{{$}}
# CHECK-NOT:     pulse.leave_if
# CHECK-LABEL: // CASE: in_rounds_run_out{{$}}
# CHECK:         pulse.run_out
# CHECK-NOT:     pulse.run_out

# A result carried into the next round, or held elsewhere too.
_CARRIED_HEAD = (
    "def k(qudit, tries: int):\n"
    "    d = get_drive_line(qudit)\n"
    "    r = get_readout_line(qudit)\n"
    "    flip = d.get_calibration(pulse.gates.X)\n"
    "    ro = r.get_calibration(pulse.gates.READOUT)\n"
    "    drive(d, flip)\n"
    "    sync(d, r)\n"
    "    m = readout(r, ro)\n"
    "    sync(d, r)\n"
)
_CARRIED_LOOP = (
    "    for _ in range(tries):\n"
    "        if not m:\n"
    "            break\n"
    "        drive(d, flip)\n"
    "        sync(d, r)\n"
    "        m = readout(r, ro)\n"
    "        sync(d, r)\n"
)
_CARRIED_TAIL = "        drive(d, flip)\n        sync(d, r)\n    readout(r, ro)\n"
# By label: the kernel's source.
CARRIED = {
    "carried_last_result": _CARRIED_HEAD + _CARRIED_LOOP,
    "carried_held_under_another_name": (
        _CARRIED_HEAD + "    first = m\n" + _CARRIED_LOOP + "    if first:\n" + _CARRIED_TAIL
    ),
    "carried_held_in_a_list": (
        _CARRIED_HEAD + "    kept = [m]\n" + _CARRIED_LOOP + "    if kept[0]:\n" + _CARRIED_TAIL
    ),
    "carried_read_after_the_loop": (_CARRIED_HEAD + _CARRIED_LOOP + "    if m:\n" + _CARRIED_TAIL),
    "carried_condition_kept_in_the_round": (
        _CARRIED_HEAD + "    for _ in range(tries):\n"
        "        stop = not m\n"
        "        if stop:\n"
        "            break\n"
        "        drive(d, flip)\n"
        "        sync(d, r)\n"
        "        m = readout(r, ro)\n"
        "        sync(d, r)\n"
    ),
    "carried_condition_kept_before_the_loop": (
        _CARRIED_HEAD + "    c = not m\n"
        "    for _ in range(tries):\n"
        "        if c:\n"
        "            break\n"
        "        drive(d, flip)\n"
        "        sync(d, r)\n"
        "        m = readout(r, ro)\n"
        "        sync(d, r)\n"
    ),
    "carried_two_results_and": (
        _CARRIED_HEAD + "    for _ in range(tries):\n"
        "        m0 = readout(r, ro)\n"
        "        sync(d, r)\n"
        "        drive(d, flip)\n"
        "        sync(d, r)\n"
        "        m1 = readout(r, ro)\n"
        "        sync(d, r)\n"
        "        c = m1 and m0\n"
        "        if c:\n"
        "            break\n"
        "        drive(d, flip)\n"
        "        sync(d, r)\n"
    ),
    "carried_two_results_or": (
        _CARRIED_HEAD + "    for _ in range(tries):\n"
        "        m0 = readout(r, ro)\n"
        "        sync(d, r)\n"
        "        m1 = readout(r, ro)\n"
        "        sync(d, r)\n"
        "        c = m1 or m0\n"
        "        if not c:\n"
        "            break\n"
        "        drive(d, flip)\n"
        "        sync(d, r)\n"
    ),
}

for name, source in CARRIED.items():
    scope = dict(vars(pulse.ops)) | {"pulse": pulse}
    exec(source, scope)
    kernel = pulse.kernel(scope["k"], loop_exit="run_out")
    text = pulse.compile(kernel, control_system=CS).lower(Q0, 4).mlir()
    case(f"{name}_for", text)
    case(name, text)

# CHECK-LABEL: // CASE: carried_last_result_for{{$}}
# CHECK-COUNT-1: scf.for
# CHECK-NOT:     scf.for
# CHECK-LABEL: // CASE: carried_last_result{{$}}
# CHECK:         pulse.run_out
# CHECK-LABEL: // CASE: carried_held_under_another_name_for{{$}}
# CHECK-COUNT-1: scf.for
# CHECK-NOT:     scf.for
# CHECK-LABEL: // CASE: carried_held_under_another_name{{$}}
# CHECK:         pulse.run_out
# CHECK-LABEL: // CASE: carried_held_in_a_list_for{{$}}
# CHECK-COUNT-1: scf.for
# CHECK-NOT:     scf.for
# CHECK-LABEL: // CASE: carried_held_in_a_list{{$}}
# CHECK:         pulse.run_out
# CHECK-LABEL: // CASE: carried_read_after_the_loop_for{{$}}
# CHECK-COUNT-1: scf.for
# CHECK-NOT:     scf.for
# CHECK-LABEL: // CASE: carried_read_after_the_loop{{$}}
# CHECK:         pulse.run_out
# CHECK-LABEL: // CASE: carried_condition_kept_in_the_round_for{{$}}
# CHECK-COUNT-1: scf.for
# CHECK-NOT:     scf.for
# CHECK-LABEL: // CASE: carried_condition_kept_in_the_round{{$}}
# CHECK:         pulse.run_out
# CHECK-LABEL: // CASE: carried_condition_kept_before_the_loop_for{{$}}
# CHECK-COUNT-1: scf.for
# CHECK-NOT:     scf.for
# CHECK-LABEL: // CASE: carried_condition_kept_before_the_loop{{$}}
# CHECK:         pulse.run_out
# CHECK-LABEL: // CASE: carried_two_results_and_for{{$}}
# CHECK-COUNT-1: scf.for
# CHECK-NOT:     scf.for
# CHECK-LABEL: // CASE: carried_two_results_and{{$}}
# CHECK:         pulse.run_out
# CHECK-LABEL: // CASE: carried_two_results_or_for{{$}}
# CHECK-COUNT-1: scf.for
# CHECK-NOT:     scf.for
# CHECK-LABEL: // CASE: carried_two_results_or{{$}}
# CHECK:         pulse.run_out


@pulse.kernel
def left_without_a_choice(qudit, tries: int):
    d = get_drive_line(qudit)
    r = get_readout_line(qudit)
    for _ in range(tries):
        m = readout(r, square(64, 0.05))
        sync(d, r)
        if not m:
            break
        drive(d, square(16, 0.1))
        sync(d, r)


# The compilation's choice, on a kernel that says nothing.
said = pulse.compile(left_without_a_choice, control_system=CS, loop_exit="run_out")
case("compilation_says", said.lower(Q0, 16).mlir())

# CHECK-LABEL: // CASE: compilation_says{{$}}
# CHECK:         pulse.run_out


# A kernel of any placement has its choice.
@pulse.kernel(loop_exit="run_out")
def anywhere(qudit: pulse.Qudit, tries: int):
    d = get_drive_line(qudit)
    r = get_readout_line(qudit)
    for _ in range(tries):
        m = readout(r, square(64, 0.05))
        sync(d, r)
        if not m:
            break
        drive(d, square(16, 0.1))
        sync(d, r)


case("anywhere_lowered", anywhere.lower(Q0, 8).mlir())
case("anywhere_compiled", pulse.compile(anywhere, control_system=CS).lower(Q0, 8).mlir())

# CHECK-LABEL: // CASE: anywhere_lowered{{$}}
# CHECK:         pulse.run_out
# CHECK-LABEL: // CASE: anywhere_compiled{{$}}
# CHECK:         pulse.run_out


@pulse.kernel
def echo(qudit, window):
    line = get_drive_line(qudit)
    lead = (window - 40) // 2
    wait(line, lead)
    drive(line, square(40, 0.1))
    wait(line, window - 40 - lead)


# Idle replacement keeps the choice, given on the compilation or on the kernel.
for on in ("compile", "kernel"):
    if on == "compile":
        compiled = pulse.compile(left_without_a_choice, control_system=CS, loop_exit="run_out")
    else:
        compiled = pulse.compile(reset_until_zero, control_system=CS)
    rule = pulse.IdleReplacement(echo, threshold=100 * pulse.ns)
    idled = compiled.replace_idle(rule)
    case(f"idle_{on}", idled.lower(Q0, 16).mlir())
    again = pickle.loads(pickle.dumps(idled))
    case(f"idle_{on}_unpickled", again.lower(Q0, 16).mlir())

# CHECK-LABEL: // CASE: idle_compile{{$}}
# CHECK:         pulse.run_out
# CHECK-LABEL: // CASE: idle_compile_unpickled{{$}}
# CHECK:         pulse.run_out
# CHECK-LABEL: // CASE: idle_kernel{{$}}
# CHECK:         pulse.run_out
# CHECK-LABEL: // CASE: idle_kernel_unpickled{{$}}
# CHECK:         pulse.run_out


@pulse.kernel
def one_call_a_round(qudit, tries: int):
    r = get_readout_line(qudit)
    pulse_ = square(64, 0.05)
    for _ in range(tries):
        m = readout(r, pulse_)
        if not m:
            break


# A short loop is kept and left too, at any budget.
for budget in (1, 2, 8, 9):
    text = pulse.compile(one_call_a_round, loop_exit="run_out").lower(Q0, budget).mlir()
    case(f"short_{budget}", text)
    case(f"short_{budget}_for", text)

# CHECK-LABEL: // CASE: short_1{{$}}
# CHECK:         pulse.run_out
# CHECK-LABEL: // CASE: short_1_for{{$}}
# CHECK-COUNT-1: scf.for
# CHECK-NOT:     scf.for
# CHECK-LABEL: // CASE: short_2{{$}}
# CHECK:         pulse.run_out
# CHECK-LABEL: // CASE: short_2_for{{$}}
# CHECK-COUNT-1: scf.for
# CHECK-NOT:     scf.for
# CHECK-LABEL: // CASE: short_8{{$}}
# CHECK:         pulse.run_out
# CHECK-LABEL: // CASE: short_8_for{{$}}
# CHECK-COUNT-1: scf.for
# CHECK-NOT:     scf.for
# CHECK-LABEL: // CASE: short_9{{$}}
# CHECK:         pulse.run_out
# CHECK-LABEL: // CASE: short_9_for{{$}}
# CHECK-COUNT-1: scf.for
# CHECK-NOT:     scf.for

# unroll_threshold=0 with the choice, on a kernel of threshold 5.
five = pulse.kernel(one_call_a_round.__wrapped__, unroll_threshold=5)
text = pulse.compile(five, loop_exit="run_out", unroll_threshold=0).lower(Q0, 2).mlir()
case("threshold_zero", text)

# CHECK-LABEL: // CASE: threshold_zero{{$}}
# CHECK:         pulse.run_out


@pulse.kernel
def short_loops(qudit, other):
    """Loops short enough to be written out: drives, and a readout with a
    conditional pulse."""
    d = get_drive_line(qudit)
    r = get_readout_line(qudit)
    e = get_drive_line(other)
    short, long, flip, ro = square(16, 0.1), square(24, 0.2), square(16, 0.3), square(64, 0.05)
    for _ in range(3):
        drive(d, short)
        drive(e, long)
    sync(d, e, r)
    for _ in range(2):
        m = readout(r, ro)
        sync(d, r)
        if m:
            drive(d, flip)
        sync(d, r)


q1 = QS.qudits[1]
out = pulse.compile(short_loops, control_system=CS).lower(Q0, q1)
kept = pulse.compile(short_loops, control_system=CS, loop_exit="run_out").lower(Q0, q1)
case("short_loops_out", out.mlir())
case("short_loops_kept", kept.mlir())

# CHECK-LABEL: // CASE: short_loops_out{{$}}
# CHECK-NOT:     scf.for
# CHECK-LABEL: // CASE: short_loops_kept{{$}}
# CHECK-COUNT-2: scf.for
# CHECK-NOT:     scf.for

# The twin of the kernel that compile with the choice makes.
twin = pulse.compile(left_without_a_choice, loop_exit="run_out").kernel
case("twin", twin.lower(Q0, 16).mlir())

# CHECK-LABEL: // CASE: twin{{$}}
# CHECK:         pulse.run_out


# The choice is the compilation's, not a called kernel's.
@pulse.kernel
def says_nothing(qudit, tries: int):
    reset_until_zero(qudit, tries)


@pulse.kernel(loop_exit="run_out")
def says_it(qudit, tries: int):
    left_without_a_choice(qudit, tries)


case("caller_says_it", pulse.compile(says_it, control_system=CS).lower(Q0, 16).mlir())
with_it = pulse.compile(says_nothing, control_system=CS, loop_exit="run_out")
case("compilation_says_it", with_it.lower(Q0, 16).mlir())

# CHECK-LABEL: // CASE: caller_says_it{{$}}
# CHECK:         pulse.run_out
# CHECK-LABEL: // CASE: compilation_says_it{{$}}
# CHECK:         pulse.run_out

# The kernel called by itself has its choice.
case("called_kernel", reset_until_zero.lower(Q0, 8).mlir())

# CHECK-LABEL: // CASE: called_kernel{{$}}
# CHECK:         pulse.run_out

# The compilation's choice is taken before the kernel's.
host = pulse.kernel(left_without_a_choice.__wrapped__, loop_exit="host")
case("before_the_kernel", pulse.compile(host, loop_exit="run_out").lower(Q0, 16).mlir())

# CHECK-LABEL: // CASE: before_the_kernel{{$}}
# CHECK:         pulse.run_out


@pulse.kernel
def bare(qudit, tries: int):
    d = get_drive_line(qudit)
    r = get_readout_line(qudit)
    wait(d, 40)
    for _ in range(tries):
        m = readout(r, square(64 * pulse.ns, 0.05))
        sync(d, r)
        if not m:
            break


# With unit warnings asked for (the pytest checks they are issued).
program = pulse.compile(bare, unit_warnings=True, loop_exit="run_out").lower(Q0, 16)
case("unit_warnings", program.mlir())

# CHECK-LABEL: // CASE: unit_warnings{{$}}
# CHECK:         pulse.run_out
