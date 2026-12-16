# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck --strict-whitespace %s

# Kernels whose calls go over a link with one instance per controller, on a
# ladder of four qudits with two controllers of lines and a third one: the
# loops kept and written out, and a refused call's message.
# Replaces, from tests/test_per_controller_links.py, the IR checks of:
#   test_a_call_across_controllers_names_the_function_as_written_whatever_the_values
#   test_a_loop_keeps_each_controller_s_instance_however_the_answer_is_used
#   test_a_sync_with_a_line_that_waited_for_an_answer_is_no_use_of_the_answer
#   test_a_kept_loop_is_refused_only_when_the_loop_written_out_is
#   test_a_kept_loop_of_no_rounds_takes_an_answer_nowhere
#   test_a_loop_whose_controllers_repeat_with_periods_of_their_own_stays_rolled

import sys
from pathlib import Path

import cudaq_pulse as pulse
from cudaq_pulse.classical import Link

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tests._handles import ladder_target  # noqa: E402


def _decode(m: pulse.Length[pulse.Bits, 1]) -> float:
    if m[0]:
        return 0.1
    return 0.0


decode = pulse.classical(_decode, max_latency_ns=200, link="decoder")


@pulse.classical(max_latency_ns=200, link="decoder")
def flagged(m: pulse.Length[pulse.Bits, 1]) -> pulse.Length[pulse.Bits, 1]:
    return [m[0]]


@pulse.classical(max_latency_ns=200, link="decoder", latency_mode="blocking")
def flagged_when_it_comes(m: pulse.Length[pulse.Bits, 1]) -> pulse.Length[pulse.Bits, 1]:
    return [m[0]]


@pulse.classical(max_latency_ns=200, link="decoder")
def decode_any(m: pulse.Bits) -> float:
    return 0.1 if m[0] else 0.0


def _controllers():
    return [
        pulse.Controller(drive_lines=[0, 1], readout_lines=[0, 1], processors=[]),
        pulse.Controller(drive_lines=[2, 3], readout_lines=[2, 3], processors=[]),
        pulse.Controller(),
    ]


def _device(per_controller, reference_clock_ghz=None):
    link = Link(fixed_ns=10, slots=1, per_controller=per_controller)
    system = pulse.ControlSystem(
        controllers=_controllers(),
        links={"decoder": link},
        reference_clock_ghz=reference_clock_ghz,
    )
    return ladder_target(4, control_system=system)


def _lower(kernel, qpu, schedule="asap"):
    return pulse.compile(kernel, quantum_system=qpu, schedule=schedule).lower(
        qpu.qudits[0], qpu.qudits[2]
    )


def case(name, text):
    print(f"// CASE: {name}")
    print(text)


# ── A call across controllers: the message ───────────────────────────────


@pulse.kernel
def crossing_with(a, b, amplitude: float):
    ra = get_readout_line(a)
    db = get_drive_line(b)
    m = readout(ra, square(40, amplitude))
    drive(db, square(8, decode_any.submit([m]).result()))


qpu = _device(True)
try:
    pulse.compile(crossing_with, quantum_system=qpu).lower(qpu.qudits[0], qpu.qudits[2], 0.1)
except pulse.CompilationError as caught:
    case("crossing message", str(caught))

# CHECK-LABEL: // CASE: crossing message{{$}}
# CHECK-NOT:   note:
# CHECK-NOT:   classical.submit


# ── Loops kept and written out, however the answer is used ───────────────


def _rounds(form: str, unroll_threshold: int):
    @pulse.kernel(unroll_threshold=unroll_threshold)
    def rounds(a, b):
        ra = get_readout_line(a)
        da = get_drive_line(a)
        rb = get_readout_line(b)
        db = get_drive_line(b)
        if form == "before":
            ma = readout(ra, square(40, 0.1))
            mb = readout(rb, square(40, 0.1))
            if flagged.submit([ma]).result()[0]:
                drive(da, square(8, 0.1))
            if flagged.submit([mb]).result()[0]:
                drive(db, square(8, 0.1))
        for _ in range(2):
            if form == "before":
                drive(da, gaussian(8, 0.1, 2.0))
                drive(db, gaussian(8, 0.1, 2.0))
            else:
                if form.endswith("of a tone driven before"):
                    drive(da, square(8, 0.1))
                    drive(db, square(8, 0.1))
                ma = readout(ra, square(40, 0.1))
                mb = readout(rb, square(40, 0.1))
                if form == "branch":
                    if flagged.submit([ma]).result()[0]:
                        drive(da, square(8, 0.1))
                    if flagged.submit([mb]).result()[0]:
                        drive(db, square(8, 0.1))
                elif form == "phase":
                    shift_phase(da.tone, decode.submit([ma]).result())
                    drive(da, square(8, 0.1))
                    shift_phase(db.tone, decode.submit([mb]).result())
                    drive(db, square(8, 0.1))
                elif form == "phase of a tone driven before":
                    shift_phase(da.tone, decode.submit([ma]).result())
                    shift_phase(db.tone, decode.submit([mb]).result())
                elif form == "frequency of a tone driven before":
                    shift_frequency(da.tone, 1.0e6 * decode.submit([ma]).result())
                    shift_frequency(db.tone, 1.0e6 * decode.submit([mb]).result())
                elif form == "phase of the readout tone":
                    shift_phase(ra.tone, decode.submit([ma]).result())
                    shift_phase(rb.tone, decode.submit([mb]).result())
                else:
                    drive(da, square(8, decode.submit([ma]).result()))
                    drive(db, square(8, decode.submit([mb]).result()))

    return rounds


FORMS = (
    "branch",
    "phase",
    "phase of a tone driven before",
    "frequency of a tone driven before",
    "phase of the readout tone",
    "amplitude",
    "before",
)
for schedule in ("asap", "alap", "rcp"):
    for form in FORMS:
        case(
            f"rounds {form} {schedule} kept",
            _lower(_rounds(form, 0), _device(True), schedule).mlir(),
        )
        case(
            f"rounds {form} {schedule} written out",
            _lower(_rounds(form, 10**6), _device(True), schedule).mlir(),
        )

# CHECK-LABEL: // CASE: rounds branch asap kept{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: rounds branch asap written out{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: rounds phase asap kept{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: rounds phase asap written out{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: rounds phase of a tone driven before asap kept{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: rounds phase of a tone driven before asap written out{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: rounds frequency of a tone driven before asap kept{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: rounds frequency of a tone driven before asap written out{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: rounds phase of the readout tone asap kept{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: rounds phase of the readout tone asap written out{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: rounds amplitude asap kept{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: rounds amplitude asap written out{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: rounds before asap kept{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: rounds before asap written out{{$}}
# CHECK-NOT:   scf.for

# CHECK-LABEL: // CASE: rounds branch alap kept{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: rounds branch alap written out{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: rounds phase alap kept{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: rounds phase alap written out{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: rounds phase of a tone driven before alap kept{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: rounds phase of a tone driven before alap written out{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: rounds frequency of a tone driven before alap kept{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: rounds frequency of a tone driven before alap written out{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: rounds phase of the readout tone alap kept{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: rounds phase of the readout tone alap written out{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: rounds amplitude alap kept{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: rounds amplitude alap written out{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: rounds before alap kept{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: rounds before alap written out{{$}}
# CHECK-NOT:   scf.for

# CHECK-LABEL: // CASE: rounds branch rcp kept{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: rounds branch rcp written out{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: rounds phase rcp kept{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: rounds phase rcp written out{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: rounds phase of a tone driven before rcp kept{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: rounds phase of a tone driven before rcp written out{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: rounds frequency of a tone driven before rcp kept{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: rounds frequency of a tone driven before rcp written out{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: rounds phase of the readout tone rcp kept{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: rounds phase of the readout tone rcp written out{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: rounds amplitude rcp kept{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: rounds amplitude rcp written out{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: rounds before rcp kept{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: rounds before rcp written out{{$}}
# CHECK-NOT:   scf.for


# ── A sync with a line that waited for an answer ─────────────────────────


def _synced_rounds(form: str, unroll_threshold: int):
    @pulse.kernel(unroll_threshold=unroll_threshold)
    def synced(a, b):
        ra = get_readout_line(a)
        da = get_drive_line(a)
        rb = get_readout_line(b)
        db = get_drive_line(b)
        if form == "a branch before the rounds":
            if flagged.submit([readout(ra, square(40, 0.1))]).result()[0]:
                drive(da, square(8, 0.1))
        for _ in range(2):
            if form == "a branch per controller":
                ma = readout(ra, square(40, 0.1))
                mb = readout(rb, square(40, 0.1))
                if flagged.submit([ma]).result()[0]:
                    drive(da, square(8, 0.1))
                if flagged.submit([mb]).result()[0]:
                    drive(db, square(8, 0.1))
                sync(ra, da, rb, db)
                continue
            if form == "a branch on one controller":
                if flagged.submit([readout(ra, square(40, 0.1))]).result()[0]:
                    drive(da, square(8, 0.1))
            elif form == "an answer taken when it comes":
                if flagged_when_it_comes.submit([readout(ra, square(40, 0.1))]).result()[0]:
                    drive(da, square(8, 0.1))
            sync(da, db)
            drive(db, square(8, 0.1))

    return synced


qpu = _device(True, reference_clock_ghz=0.25)
for form in ("a branch per controller", "a branch on one controller", "a branch before the rounds"):
    case(f"synced {form}", _lower(_synced_rounds(form, 0), qpu).mlir())

# CHECK-LABEL: // CASE: synced a branch per controller{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: synced a branch on one controller{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: synced a branch before the rounds{{$}}
# CHECK:       scf.for


# ── A loop whose answer reaches the other controller in the next round ───


def _late_crossing(trips: int, unroll_threshold: int):
    @pulse.kernel(unroll_threshold=unroll_threshold)
    def late(a, b):
        ra = get_readout_line(a)
        da = get_drive_line(a)
        db = get_drive_line(b)
        for _ in range(trips):
            drive(db, square(8, 0.1), tone=da.tone)
            shift_phase(da.tone, decode.submit([readout(ra, square(40, 0.1))]).result())

    return late


case("late crossing kept", _lower(_late_crossing(1, 0), qpu).mlir())

# CHECK-LABEL: // CASE: late crossing kept{{$}}
# CHECK:       scf.for


# ── A kept loop of no rounds ─────────────────────────────────────────────


def _before(unroll_threshold: int):
    @pulse.kernel(unroll_threshold=unroll_threshold)
    def unused(a, b):
        ra = get_readout_line(a)
        da = get_drive_line(a)
        db = get_drive_line(b)
        flag = flagged.submit([readout(ra, square(40, 0.1))]).result()[0]
        if flag:
            drive(da, square(8, 0.1))
        for _ in range(0):
            if flag:
                drive(db, square(8, 0.1))

    return unused


case("no rounds kept", _lower(_before(0), qpu).mlir())
case("no rounds written out", _lower(_before(10**6), qpu).mlir())

# CHECK-LABEL: // CASE: no rounds kept{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: no rounds written out{{$}}
# CHECK-NOT:   scf.for


# ── Controllers that repeat with periods of their own ────────────────────


def _paired_rounds(unroll_threshold: int = 0):
    @pulse.kernel(unroll_threshold=unroll_threshold)
    def rounds(a, b, n: int):
        ra = get_readout_line(a)
        da = get_drive_line(a)
        rb = get_readout_line(b)
        db = get_drive_line(b)
        for _ in range(n):
            ma = readout(ra, square(40, 0.1))
            mb = readout(rb, square(40, 0.1))
            drive(da, square(8, decode.submit([ma]).result()))
            drive(db, square(24, decode.submit([mb]).result()))
            sync(ra, da)
            sync(rb, db)

    return rounds


qpu = _device(True)
for schedule in ("asap", "alap", "rcp", "alap_rcp"):
    for name, threshold in (("kept", 0), ("written out", 10**6)):
        lowered = pulse.compile(_paired_rounds(threshold), quantum_system=qpu, schedule=schedule)
        case(f"paired {schedule} {name}", lowered.lower(qpu.qudits[0], qpu.qudits[2], 40).mlir())

# CHECK-LABEL: // CASE: paired asap kept{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: paired asap written out{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: paired alap kept{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: paired alap written out{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: paired rcp kept{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: paired rcp written out{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: paired alap_rcp kept{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: paired alap_rcp written out{{$}}
# CHECK-NOT:   scf.for
