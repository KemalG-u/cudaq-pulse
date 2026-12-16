# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck --strict-whitespace %s

# pulse.load of scheduled functions another compiler built, on
# transmon_surface17: a round of drives and a readout, calls with a stated
# start (in place and in a loop), classical calls and their answers, waits
# whose length is an answer, CUDA-Q QEC decoder messages, a change of a
# tone nothing takes, and a function that is not scheduled. The modules
# compile writes are given as another compiler would write them. Replaces
# the text checks of, from tests/test_load.py:
#   test_foreign_attributes_and_results_are_dropped
#   test_a_phase_folded_into_a_drive_is_kept_as_in_the_compiled_kernel
#   test_a_called_function_is_not_in_the_loaded_module
#   test_calls_in_a_loop_keep_the_loop_and_state_its_period
#   test_every_submission_is_seen_by_the_check
#   test_answers_a_module_states_for_a_call_are_not_the_programs
#   test_a_compiled_wait_whose_length_is_an_answer_loads_with_its_mark
#   test_a_wait_whose_length_is_an_answer_reserves_its_lowest_length
#   test_the_mark_of_a_run_time_wait_is_kept_on_such_a_wait_only
#   test_a_modules_decoder_messages_are_read_as_cudaq_qecs
#   test_a_decoder_message_loads_as_compile_sends_it
#   test_a_loaded_frame_change_stays_where_the_module_places_it
#   test_what_a_module_says_of_a_frame_change_nothing_takes_is_not_read
#   test_only_the_entry_is_scheduled

import os
import re
import sys
from pathlib import Path

import cudaq_pulse as pulse

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

os.environ.setdefault("CUDAQ_PULSE_VERIFY", "1")

system = pulse.quantum_system("transmon_surface17")


def case(name, text):
    print(f"// CASE: {name}")
    print(text)


MODULE = """
module {
  func.func private @other(%q: !pulse.qudit) attributes {pulse.schedule_state =
        #pulse.schedule_state<timed>} {
    return
  }
  func.func private @round(%a: !pulse.qudit, %b: !pulse.qudit) -> i1 attributes {made.by =
        "elsewhere", pulse.schedule_state = #pulse.schedule_state<timed>} {
    %da, %ta = pulse.get_drive_line %a {made.channel = 3 : i64} : (!pulse.qudit) ->
          (!pulse.drive_line, !pulse.tone)
    %db, %tb = pulse.get_drive_line %b : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %rb, %rt = pulse.get_readout_line %b : (!pulse.qudit) -> (!pulse.readout_line, !pulse.tone)
    %n = arith.constant 16 : i64
    %amp = arith.constant 0.5 : f64
    %zero = arith.constant 0.0 : f64
    %w = pulse.square %n, %amp, %zero : i64, f64, f64 -> !pulse.waveform
    %da1, %ta1 = pulse.drive %da, %w, %ta <{duration_cycles = 16 : i64, start_cycles = 0 : i64}> :
          !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    %db1, %tb1 = pulse.drive %db, %w, %tb <{duration_cycles = 16 : i64, start_cycles = 16 : i64}>
          : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    %m = arith.constant 64 : i64
    %r = pulse.square %m, %amp, %zero : i64, f64, f64 -> !pulse.waveform
    %rb1, %rt1, %out = pulse.readout %rb, %r, %rt, iq <{duration_cycles = 64 : i64, start_cycles =
          32 : i64}> : !pulse.readout_line, !pulse.waveform, !pulse.tone -> !pulse.readout_line,
          !pulse.tone, !pulse.measurement
    %bit = pulse.is_set %out : !pulse.measurement -> i1
    return %bit : i1
  }
}
"""


@pulse.kernel
def _phase_folded_into_a_drive(q):
    d = get_drive_line(q)
    shift_frequency(d.tone, 3.0e6)
    drive(d, square(16, 0.1))
    shift_phase(d.tone, 0.3)
    drive(d, square(16, 0.1))


@pulse.kernel
def _phase_folded_into_fused_drives(q):
    d = get_drive_line(q)
    shift_phase(d.tone, 0.3)
    drive(d, square(16, 0.1))
    drive(d, square(16, 0.1))
    wait(d, 8)
    drive(d, gaussian(16, 0.1, 4.0))


@pulse.kernel
def _phase_folded_in_a_loop(q):
    d = get_drive_line(q)
    for _ in range(6):
        shift_phase(d.tone, 0.25)
        drive(d, square(16, 0.1))
        wait(d, 8)


@pulse.kernel
def _phase_folded_in_an_arm(q):
    d = get_drive_line(q)
    ro = get_readout_line(q)
    m = readout(ro, square(100, 0.05))
    sync(d, ro)
    if m:
        shift_phase(d.tone, 0.5)
        drive(d, square(16, 0.1))
    drive(d, square(16, 0.1))


def _scheduled_text(lowered):
    """The scheduled assembly of a lowered kernel as a function of its
    qudits, which ``load`` takes, and the qudits in argument order."""
    text = lowered.mlir()
    allocated = re.findall(r"(%\w+) = pulse\.qudit_alloc \{qudit = (\d+) : i64\}", text)
    assert allocated
    text = re.sub(r"^ *%\w+ = pulse\.qudit_alloc .*\n", "", text, flags=re.M)
    for name, index in allocated:
        text, found = re.subn(
            rf"(pulse\.get_\w+_line) {re.escape(name)} \{{frequency_hz = [^}}]*\}}",
            rf"\1 %q{index}",
            text,
        )
        assert found
    arguments = ", ".join(f"%q{index}: !pulse.qudit" for _, index in allocated)
    assert "func.func @main()" in text and "pulse.qudit_alloc" not in text
    text = text.replace("func.func @main()", f"func.func @main({arguments})")
    text = re.sub(r"^module @\w+ attributes \{.*\} \{$", "module {", text, count=1, flags=re.M)
    return text, [int(index) for _, index in allocated]


T = "!pulse.drive_line, !pulse.tone"


TIMED = "attributes {pulse.schedule_state = #pulse.schedule_state<timed>}"


def _long(cycles):
    """The attributes of a function a call runs: its length and its schedule."""
    return f"attributes {{pulse.length_cycles = {cycles} : i64, " + TIMED[len("attributes {") :]


def _at(start, cycles, periods=None):
    """A call's timing."""
    period = "" if periods is None else f"{periods}, "
    return f"<{{duration_cycles = {cycles} : i64, {period}start_cycles = {start} : i64}}>"


CALLS = f"""
module {{
  func.func private @x(%d: !pulse.drive_line, %t: !pulse.tone) -> ({T}) {_long(8)} {{
    %n = arith.constant 8 : i64
    %amp = arith.constant 0.5 : f64
    %zero = arith.constant 0.0 : f64
    %w = pulse.square %n, %amp, %zero : i64, f64, f64 -> !pulse.waveform
    %d1, %t1 = pulse.drive %d, %w, %t <{{duration_cycles = 8 : i64, start_cycles = 0 : i64}}> :
          !pulse.drive_line, !pulse.waveform, !pulse.tone -> {T}
    return %d1, %t1 : {T}
  }}
  func.func private @pair(%a: !pulse.drive_line, %at: !pulse.tone, %b: !pulse.drive_line, %bt:
        !pulse.tone) -> ({T}, {T}) {_long(16)} {{
    %a1, %at1 = pulse.call @x(%a, %at) {_at(0, 8)} : ({T}) -> ({T})
    %b1, %bt1 = pulse.call @x(%b, %bt) {_at(8, 8)} : ({T}) -> ({T})
    return %a1, %at1, %b1, %bt1 : {T}, {T}
  }}
  func.func @shot(%qa: !pulse.qudit, %qb: !pulse.qudit) {TIMED} {{
    %a, %at = pulse.get_drive_line %qa : (!pulse.qudit) -> ({T})
    %b, %bt = pulse.get_drive_line %qb : (!pulse.qudit) -> ({T})
    %a1, %at1, %b1, %bt1 = pulse.call @pair(%a, %at, %b, %bt) {_at(0, 16)}
        : ({T}, {T}) -> ({T}, {T})
    %b2, %bt2 = pulse.call @x(%b1, %bt1) {_at(40, 8)} : ({T}) -> ({T})
    %b3, %bt3, %a3, %at3 = pulse.call @pair(%b2, %bt2, %a1, %at1) {_at(100, 16)}
        : ({T}, {T}) -> ({T}, {T})
    return
  }}
}}
"""


def _links():
    from cudaq_pulse.classical import Link

    return pulse.ControlSystem(links={"host": Link(fixed_ns=50, feedback_ns=100)})


@pulse.classical(max_latency_ns=400, link="host")
def decide(bits: pulse.Bits) -> pulse.Length[pulse.Bits, 1]:
    return pulse.Bits([bits[0]])


@pulse.kernel
def rounds(a, c):
    ro = get_readout_line(a)
    da = get_drive_line(a)
    dc = get_drive_line(c)
    for _ in range(2):
        drive(da, square(16, 0.5))
        sync(da, ro)
        m = readout(ro, square(100, 0.05))
        fix = decide.submit([m]).result()
        sync(dc, ro)
        if fix[0]:
            drive(dc, square(16, 0.5))


def _as_written(system, machine, kernel=None):
    """The compiled kernel and its module as another compiler would write it:
    a function of its qudits, with nothing of the target in it."""
    import re

    native = pulse.compile(kernel or rounds, quantum_system=system, control_system=machine).lower(
        system.qudits[0], system.qudits[2]
    )
    text = native.mlir()
    names = []
    for qudit in (0, 2):
        found = re.search(
            r"\n\s*(%\w+) = pulse\.qudit_alloc \{qudit = "
            + str(qudit)
            + r" : i64\} : !pulse\.qudit",
            text,
        )
        assert found is not None
        names.append(found.group(1))
        text = text.replace(found.group(0), "")
    text = text.replace(
        "func.func @main()",
        "func.func @main(" + ", ".join(f"{n}: !pulse.qudit" for n in names) + ")",
    )
    text = re.sub(r" \{frequency_hz = [^}]*\}", "", text)
    # Of its link, the module states the name: the link's cost is the target's.
    text = re.sub(
        r"classical\.links = \{.*?\}\}, ",
        'classical.links = {"0" = {name = "host"}}, ',
        text,
        count=1,
    )
    assert text.count("classical.links") == 1 and "classical.callable" in text
    return native, text


LOOP = f"""
module {{
  func.func private @x(%d: !pulse.drive_line, %t: !pulse.tone) -> ({T}) {_long(8)} {{
    %n = arith.constant 8 : i64
    %amp = arith.constant 0.5 : f64
    %zero = arith.constant 0.0 : f64
    %w = pulse.square %n, %amp, %zero : i64, f64, f64 -> !pulse.waveform
    %d1, %t1 = pulse.drive %d, %w, %t <{{duration_cycles = 8 : i64, start_cycles = 0 : i64}}> :
          !pulse.drive_line, !pulse.waveform, !pulse.tone -> {T}
    return %d1, %t1 : {T}
  }}
  func.func @shot(%qa: !pulse.qudit) {TIMED} {{
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c3 = arith.constant 3 : index
    %a, %at = pulse.get_drive_line %qa : (!pulse.qudit) -> ({T})
    %out:2 = scf.for %i = %c0 to %c3 step %c1 iter_args(%l = %a, %lt = %at) -> ({T}) {{
      %l1, %lt1 = pulse.call @x(%l, %lt) {_at(4, 8, "period_cycles = array<i64: 20>")}
          : ({T}) -> ({T})
      %l2, %lt2 = pulse.call @x(%l1, %lt1) {_at(12, 8, "period_cycles = array<i64: 20>")}
          : ({T}) -> ({T})
      scf.yield %l2, %lt2 : {T}
    }}
    return
  }}
}}
"""


_LENGTH = (
    '  classical.callable @length__1 {args = ["bits:1"], device = 0 : i64, dispatch_key = '
    "3867861094 : i64, latency_max_ns = 5.0e+01 : f64, latency_min_ns = 0.0 : f64, "
    'latency_nominal_ns = 5.0e+01 : f64, mode = "bounded", results = ["f64"], submit = "eager"}'
)


_PLAYED = "!pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone"


def _after_an_answer(body, marks=""):
    """A function of one qudit that reads it out at cycles 0 to 100, sends
    the result to a classical function at 100 and takes its answer, an f64
    %ans, at 500 (the wait for it carrying *marks*); *body* follows, on the
    drive line %d and its tone %t, with a 16-cycle waveform %w."""
    return f"""
module attributes {{classical.links = {{"0" = {{name = "host"}}}}}} {{
{_LENGTH}
  func.func @main(%q: !pulse.qudit) {TIMED} {{
    %d, %t = pulse.get_drive_line %q : (!pulse.qudit) -> ({T})
    %r, %rt = pulse.get_readout_line %q : (!pulse.qudit) -> (!pulse.readout_line, !pulse.tone)
    %n = arith.constant 16 : i64
    %long = arith.constant 100 : i64
    %amp = arith.constant 0.5 : f64
    %zero = arith.constant 0.0 : f64
    %w = pulse.square %n, %amp, %zero : i64, f64, f64 -> !pulse.waveform
    %rw = pulse.square %long, %amp, %zero : i64, f64, f64 -> !pulse.waveform
    %r1, %rt1, %m = pulse.readout %r, %rw, %rt, iq {_at(0, 100)}
        : !pulse.readout_line, !pulse.waveform, !pulse.tone
          -> !pulse.readout_line, !pulse.tone, !pulse.measurement
    %l0 = classical.get_link {{device = 0 : i64}} : !classical.link
    %l1, %f = classical.submit %l0, @length__1(%m) {_at(100, 100)}
        : (!pulse.measurement) -> (!classical.link, !classical.future)
    %ans = classical.wait %f, @length__1 {_at(500, 0)}{marks} : f64
{body}
    return
  }}
}}
"""


def _run_time_wait(length="%cycles", reserved=16, marks=None, then=None):
    """A wait of *length* cycles on the drive line, which states *reserved*
    cycles and carries *marks*, and a drive after it."""
    if marks is None:
        marks = (
            "classical.variable, pulse.max_cycles = 4000 : i64, pulse.min_cycles = 16 : i64, "
            "pulse.variable_wait"
        )
    return _after_an_answer(f"""
    %half = arith.constant 0.5 : f64
    %sum = arith.addf %ans, %half : f64
    %cycles = arith.fptosi %sum : f64 to i64
    %len = pulse.duration_from_int {length} : (i64) -> !pulse.duration
    %d0 = pulse.wait %d, %len {_at(500, reserved)} {{{marks}}}
        : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
    %d1, %t1 = pulse.drive %d0, %w, %t {_at(500 + reserved if then is None else then, 16)}
        : {_PLAYED}""")


@pulse.classical(max_latency_ns=50, link="host")
def _cycles(bits: pulse.Bits) -> float:
    return 100.0 + 50.0 * bits[0]


@pulse.kernel
def _waits_for_an_answer(a, c):
    ro = get_readout_line(a)
    dc = get_drive_line(c)
    m = readout(ro, square(100, 0.05))
    wait(dc, _cycles.submit([m]).result(), bounds=(16, None))
    drive(dc, square(16, 0.5))


def _decoder_rounds():
    from tests.classical.fake_cudaq_qec import qec

    enqueue = pulse.classical(qec.enqueue_syndromes, link="host")
    corrections = pulse.classical(qec.get_corrections, link="host", max_latency_ns=1000)

    @pulse.kernel
    def decoded(a, c):
        ra = get_readout_line(a)
        rc = get_readout_line(c)
        dc = get_drive_line(c)
        for _ in range(4):
            s0 = readout(ra, square(100, 0.05))
            s1 = readout(rc, square(100, 0.05))
            enqueue.submit(3, [s0, s1], 7)
            sync(dc, ra, rc)
        fix = corrections.submit(3, 1, True).result()
        sync(dc, ra, rc)
        if fix[0]:
            drive(dc, square(16, 0.5))

    return decoded, enqueue, corrections


def _one_message(system, name):
    """A module whose entry submits one decoder message, with every
    argument a constant of its own, and waits for it where it answers."""
    from cudaq_pulse.classical import _cudaqx

    from tests.classical.fake_cudaq_qec import qec

    machine = _links()
    declared = pulse.classical(
        getattr(qec, name), link="host", **({"max_latency_ns": 1000} if name[0] == "g" else {})
    )
    arguments = {
        "enqueue_syndromes": "3, [s0, s1], 7",
        "enqueue_syndromes_mapped": "3, [s0, s1], 7, 1",
        "get_corrections": "3, 2, True",
        "get_logical_measurements": "3, 4, 2, True",
        "reset_decoder": "3",
    }[name]
    source = f"""
@pulse.kernel
def one(a, c):
    ra = get_readout_line(a)
    rc = get_readout_line(c)
    s0 = readout(ra, square(100, 0.05))
    s1 = readout(rc, square(100, 0.05))
    sent = declared.submit({arguments})
    sync(ra, rc)
"""
    scope = {"pulse": pulse, "declared": declared}
    exec(source, scope)  # noqa: S102
    _, text = _as_written(system, machine, scope["one"])
    words = _cudaqx._WORDS[name]
    version = re.search(rf"classical\.submit %\w+, @({name}__\w+)\(([^)]*)\)", text)
    return machine, text, version.group(1), version.group(2).split(", ")[: len(words)], words


RELEASED = (
    "enqueue_syndromes",
    "enqueue_syndromes_mapped",
    "get_corrections",
    "get_logical_measurements",
    "reset_decoder",
)


TRAILING = """
module {
  func.func @trailing(%q: !pulse.qudit) attributes {pulse.schedule_state =
        #pulse.schedule_state<timed>} {
    %d, %t = pulse.get_drive_line %q : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %n = arith.constant 16 : i64
    %amp = arith.constant 0.1 : f64
    %zero = arith.constant 0.0 : f64
    %w = pulse.square %n, %amp, %zero : i64, f64, f64 -> !pulse.waveform
    %d1, %t1 = pulse.drive %d, %w, %t <{duration_cycles = 16 : i64, start_cycles = 0 : i64}> :
          !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    %m = arith.constant 40 : i64
    %length = pulse.duration_from_int %m : (i64) -> !pulse.duration
    %d2 = pulse.wait %d1, %length <{duration_cycles = 40 : i64, start_cycles = 16 : i64}> :
          (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
    %value = arith.constant VALUE : f64
    %t2 = pulse.CHANGE %t1, %value <{duration_cycles = 0 : i64, start_cycles = 56 : i64}> MARK:
          !pulse.tone, f64 -> !pulse.tone
    return
  }
}
"""


def _trailing(change, value, mark=""):
    return TRAILING.replace("CHANGE", change).replace("VALUE", value).replace("MARK", mark)


UNSCHEDULED = f"""
module {{
  func.func private @x(%d: !pulse.drive_line, %t: !pulse.tone) -> ({T}) {_long(40)} {{
    %n = arith.constant 40 : i64
    %amp = arith.constant 0.25 : f64
    %zero = arith.constant 0.0 : f64
    %w = pulse.square %n, %amp, %zero : i64, f64, f64 -> !pulse.waveform
    %d1, %t1 = pulse.drive %d, %w, %t <{{duration_cycles = 40 : i64, start_cycles = 0 : i64}}> :
          !pulse.drive_line, !pulse.waveform, !pulse.tone -> {T}
    return %d1, %t1 : {T}
  }}
  func.func @shot(%qa: !pulse.qudit, %qb: !pulse.qudit) {{
    %a, %at = pulse.get_drive_line %qa : (!pulse.qudit) -> ({T})
    %b, %bt = pulse.get_drive_line %qb : (!pulse.qudit) -> ({T})
    %a1, %at1 = pulse.call @x(%a, %at) : ({T}) -> ({T})
    %b1, %bt1 = pulse.call @x(%b, %bt) : ({T}) -> ({T})
    %b2, %bt2 = pulse.call @x(%b1, %bt1) : ({T}) -> ({T})
    %n = arith.constant 16 : i64
    %amp = arith.constant 0.5 : f64
    %zero = arith.constant 0.0 : f64
    %w = pulse.square %n, %amp, %zero : i64, f64, f64 -> !pulse.waveform
    %a2, %at2 = pulse.drive %a1, %w, %at1 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> {T}
    return
  }}
}}
"""


# Another compiler's attributes and the round's result are dropped: the
# program is a function main.
program = pulse.load(MODULE, entry="round", qudits=system.qudits[:2])
case("foreign", program.mlir())
case("foreign_not", program.mlir())
# CHECK-LABEL: // CASE: foreign{{$}}
# CHECK:       func.func @main()
# CHECK-LABEL: // CASE: foreign_not{{$}}
# CHECK-NOT:   made.

# A phase the compiler folded into a drive, as the scheduled text loaded
# gives it.
FOLDED = {
    "into_a_drive": _phase_folded_into_a_drive,
    "into_fused_drives": _phase_folded_into_fused_drives,
    "in_a_loop": _phase_folded_in_a_loop,
    "in_an_arm": _phase_folded_in_an_arm,
}
for label, kernel in FOLDED.items():
    lowered = pulse.compile(kernel, quantum_system=system).lower(system.qudits[0])
    text, _ = _scheduled_text(lowered)
    case(f"folded_{label}", text)
    case(f"folded_{label}_not", text)
# CHECK-LABEL: // CASE: folded_into_a_drive{{$}}
# CHECK:       frame_phase_offset ={{ }}
# CHECK-LABEL: // CASE: folded_into_a_drive_not{{$}}
# CHECK-NOT:   pulse.shift_phase
# CHECK-LABEL: // CASE: folded_into_fused_drives{{$}}
# CHECK:       frame_phase_offset ={{ }}
# CHECK-LABEL: // CASE: folded_into_fused_drives_not{{$}}
# CHECK-NOT:   pulse.shift_phase
# CHECK-LABEL: // CASE: folded_in_a_loop{{$}}
# CHECK:       frame_phase_offset ={{ }}
# CHECK-LABEL: // CASE: folded_in_a_loop_not{{$}}
# CHECK-NOT:   pulse.shift_phase
# CHECK-LABEL: // CASE: folded_in_an_arm{{$}}
# CHECK:       frame_phase_offset ={{ }}
# CHECK-LABEL: // CASE: folded_in_an_arm_not{{$}}
# CHECK-NOT:   pulse.shift_phase

# An attribute of another compiler's that names a called function does not
# keep it: one function.
text = CALLS.replace(_long(8), _long(8)[:-1] + ", made.by = @x}")
case("called", pulse.load(text, entry="shot", qudits=system.qudits[:2]).mlir())
# CHECK-LABEL: // CASE: called{{$}}
# CHECK:       func.func
# CHECK-NOT:   func.func

# Calls in a loop: written out, the loop kept, two drives in it.
text = pulse.load(LOOP, entry="shot", qudits=system.qudits[:1]).mlir()
case("loop", text)
case("loop_drives", text)
case("loop_not", text)
# CHECK-LABEL: // CASE: loop{{$}}
# CHECK:       scf.for
# CHECK-NOT:   scf.for
# CHECK-LABEL:   // CASE: loop_drives{{$}}
# CHECK-COUNT-2: pulse.drive{{ }}
# CHECK-NOT:     pulse.drive{{ }}
# CHECK-LABEL: // CASE: loop_not{{$}}
# CHECK-NOT:   call

# The rounds kernel as written: one submission.
_, text = _as_written(system, _links())
case("submissions", text)
# CHECK-LABEL: // CASE: submissions{{$}}
# CHECK:       classical.submit{{ }}
# CHECK-NOT:   classical.submit{{ }}

# Answers a module states for a call are not the program's.
body = f"""
    %wa = pulse.square %n, %ans, %zero : i64, f64, f64 -> !pulse.waveform
    %d1, %t1 = pulse.drive %d, %wa, %t {_at(500, 16)} : {_PLAYED}"""
stated = _after_an_answer(body, " {classical.answers = array<f64: 9.0e-01>}")
program = pulse.load(stated, entry="main", qudits=system.qudits[:1], control_system=_links())
case("answers", program.mlir())
# CHECK-LABEL: // CASE: answers{{$}}
# CHECK-NOT:   classical.answers

# A compiled wait whose length is an answer: marked as written, without a
# highest length, and loaded with its mark.
machine = _links()
lowered, text = _as_written(system, machine, _waits_for_an_answer)
case("compiled_wait", text)
case("compiled_wait_not", text)
program = pulse.load(
    text, entry="main", qudits=[system.qudits[0], system.qudits[2]], control_system=machine
)
case("compiled_wait_loaded", program.mlir())
# CHECK-LABEL: // CASE: compiled_wait{{$}}
# CHECK:       classical.variable
# CHECK-LABEL: // CASE: compiled_wait_not{{$}}
# CHECK-NOT:   pulse.max_cycles
# CHECK-LABEL: // CASE: compiled_wait_loaded{{$}}
# CHECK:       classical.variable


def load(text):
    return pulse.load(text, entry="main", qudits=system.qudits[:1], control_system=_links())


# A wait whose length is an answer keeps its mark; one that reserves less
# or more than its lowest length is refused, saying what it states.
case("run_time_wait", load(_run_time_wait()).mlir())
# CHECK-LABEL: // CASE: run_time_wait{{$}}
# CHECK:       classical.variable
for reserved in (1, 400):
    try:
        load(_run_time_wait(reserved=reserved))
        refusal = "not refused"
    except pulse.CompilationError as error:
        refusal = str(error)
    case(f"reserved_{reserved}", refusal)
# CHECK-LABEL: // CASE: reserved_1{{$}}
# CHECK:       duration_cycles = 1 and pulse.min_cycles = 16
# CHECK-LABEL: // CASE: reserved_400{{$}}
# CHECK:       duration_cycles = 400 and pulse.min_cycles = 16


# The mark is kept on such a wait only: not on a drive, nor on a wait of
# 100 cycles no answer gives.
def drives(first, mark):
    return _after_an_answer(f"""
    %d1, %t1 = pulse.drive %d, %w, %t {_at(500, first)}{mark} : {_PLAYED}
    %d2, %t2 = pulse.drive %d1, %w, %t1 {_at(500 + first, 16)} : {_PLAYED}""")


case("mark_on_the_wait", load(_run_time_wait()).mlir())
case("mark_on_a_drive", load(drives(16, " {classical.variable}")).mlir())
case("mark_on_a_long_wait", load(_run_time_wait(length="%long", reserved=100)).mlir())
# CHECK-LABEL: // CASE: mark_on_the_wait{{$}}
# CHECK:       classical.variable
# CHECK-LABEL: // CASE: mark_on_a_drive{{$}}
# CHECK-NOT:   classical.variable
# CHECK-LABEL: // CASE: mark_on_a_long_wait{{$}}
# CHECK-NOT:   classical.variable

# Rounds that only submit decoder messages: their versions as written, and
# the loop kept rolled once loaded.
kernel, _, _ = _decoder_rounds()
_, text = _as_written(system, machine, kernel)
case("decoder_written", text)
loaded = pulse.load(
    text, entry="main", qudits=[system.qudits[0], system.qudits[2]], control_system=machine
)
case("decoder_loaded", loaded.mlir())
# CHECK-LABEL: // CASE: decoder_written{{$}}
# CHECK-DAG:   @enqueue_syndromes__3_2
# CHECK-DAG:   @get_corrections__3_1
# CHECK-LABEL: // CASE: decoder_loaded{{$}}
# CHECK:       scf.for
# CHECK-NOT:   scf.for

# compile sends a constant wherever a decoder message's description states
# one: each such word, the constant sent and the number stated (by the
# version's name, or the description).
for name in RELEASED:
    _, text, version, operands, words = _one_message(system, name)
    constants = dict(re.findall(r"(%\w+) = arith\.constant (-?\d+) : i64", text))
    numbers = dict(zip(("id", "length"), map(int, version.split("__")[1].split("_")), strict=False))
    print(f"// CASE: words_{name}")
    for operand, (what, rule) in zip(operands, words, strict=True):
        if rule is not None:
            stated = numbers[rule] if isinstance(rule, str) else rule
            print(f"{what}: sent {int(constants[operand])}, stated {stated}")
# CHECK-LABEL: // CASE: words_enqueue_syndromes{{$}}
# CHECK-NEXT:  {{^}}decoder_id: sent [[V:-?[0-9]+]], stated [[V]]{{$}}
# CHECK-NEXT:  {{^}}syndrome_mapping_id: sent [[V:-?[0-9]+]], stated [[V]]{{$}}
# CHECK-NEXT:  {{^}}number of syndromes: sent [[V:-?[0-9]+]], stated [[V]]{{$}}
# CHECK-LABEL: // CASE: words_enqueue_syndromes_mapped{{$}}
# CHECK-NEXT:  {{^}}decoder_id: sent [[V:-?[0-9]+]], stated [[V]]{{$}}
# CHECK-NEXT:  {{^}}number of syndromes: sent [[V:-?[0-9]+]], stated [[V]]{{$}}
# CHECK-LABEL: // CASE: words_get_corrections{{$}}
# CHECK-NEXT:  {{^}}decoder_id: sent [[V:-?[0-9]+]], stated [[V]]{{$}}
# CHECK-NEXT:  {{^}}return_size: sent [[V:-?[0-9]+]], stated [[V]]{{$}}
# CHECK-LABEL: // CASE: words_get_logical_measurements{{$}}
# CHECK-NEXT:  {{^}}decoder_id: sent [[V:-?[0-9]+]], stated [[V]]{{$}}
# CHECK-NEXT:  {{^}}return_size: sent [[V:-?[0-9]+]], stated [[V]]{{$}}
# CHECK-LABEL: // CASE: words_reset_decoder{{$}}
# CHECK-NEXT:  {{^}}decoder_id: sent [[V:-?[0-9]+]], stated [[V]]{{$}}

# A change of a tone a module places at 30 stays there.
text = _trailing("shift_frequency", "3.0e6").replace(
    "start_cycles = 56 : i64", "start_cycles = 30 : i64"
)
case("change_at_30", pulse.load(text, entry="trailing", qudits=[system.qudits[0]]).mlir())
# CHECK-LABEL: // CASE: change_at_30{{$}}
# CHECK:       start_cycles = 30 : i64

# A change the drive after it takes: what the module says of it is not read.
text = MODULE.replace(
    "%da1, %ta1 = pulse.drive %da, %w, %ta <",
    "%shift = arith.constant 0.25 : f64\n"
    "    %tas = pulse.set_phase %ta, %shift <{duration_cycles = 0 : i64, start_cycles = 0 : "
    "i64}> MARK: !pulse.tone, f64 -> !pulse.tone\n"
    "    %da1, %ta1 = pulse.drive %da, %w, %tas <",
)
for mark, label in (
    ("{pulse.unconsumed} ", "unconsumed"),
    ("{pulse.carried = 7 : i64} ", "carried"),
):
    marked = pulse.load(text.replace("MARK", mark), entry="round", qudits=system.qudits[:2])
    case(f"marked_{label}", marked.mlir())
# CHECK-LABEL: // CASE: marked_unconsumed{{$}}
# CHECK-NOT:   pulse.unconsumed
# CHECK-NOT:   pulse.carried
# CHECK-LABEL: // CASE: marked_carried{{$}}
# CHECK-NOT:   pulse.unconsumed
# CHECK-NOT:   pulse.carried

# Only the entry is scheduled: a function beside it is not in the program.
beside = UNSCHEDULED.replace(
    "  func.func @shot(",
    "  func.func private @beside(%q: !pulse.qudit) {\n    return\n  }\n  func.func @shot(",
)
program = pulse.load(beside, entry="shot", qudits=system.qudits[:2], schedule="asap")
case("only_the_entry", program.mlir())
# CHECK-LABEL: // CASE: only_the_entry{{$}}
# CHECK-NOT:   beside
# CHECK-NOT:   pulse.call
