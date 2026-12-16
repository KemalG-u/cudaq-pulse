# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck --strict-whitespace %s

# Programs loaded with schedule= whose gates x and y run new definitions
# (ScheduledKernel.rebind_definitions): the loop periods and program limits
# their text keeps, and what a definition of other arguments is refused
# with. Replaces, from tests/test_rebind_definitions.py:
#   test_a_loop_that_states_no_period_takes_the_time_its_rounds_now_need
#   test_a_loop_that_states_its_period_keeps_it_and_the_next_loop_does_not
#   test_a_swap_of_the_same_timing_equals_a_fresh_load_and_schedules_nothing
#   test_what_it_refuses

import cudaq_pulse as pulse
from cudaq_pulse import CompilationError

POLICIES = ("asap", "alap", "rcp", "alap_rcp")
TIMED = "attributes {pulse.schedule_state = #pulse.schedule_state<timed>}"
DT = "!pulse.drive_line, !pulse.tone"
SYNC = "!pulse.drive_line, !pulse.drive_line -> !pulse.drive_line, !pulse.drive_line"


def gate(name: str, cycles: int, shape: float = 0.0) -> str:
    """A definition: one drive of *cycles* on its qudit, at the amplitude it
    takes; *shape* is the square pulse's third number, which changes what
    the drive sends and not when."""
    return f"""module {{
  func.func @{name}(%amp: f64, %q: !pulse.qudit) {TIMED} {{
    %n = arith.constant {cycles} : i64
    %zero = arith.constant {shape!r} : f64
    %d, %t = pulse.get_drive_line %q : (!pulse.qudit) -> ({DT})
    %w = pulse.square %n, %amp, %zero : i64, f64, f64 -> !pulse.waveform
    %d1, %t1 = pulse.drive %d, %w, %t <{{duration_cycles = {cycles} : i64, start_cycles = 0 : i64}}>
        : !pulse.drive_line, !pulse.waveform, !pulse.tone -> {DT}
    return
  }}
}}"""


def shot(
    rounds: int = 3, synced: bool = False, period: int | None = None, values: bool = False
) -> str:
    """The shot, calling x and y by name; with *values*, their amplitude is
    the entry's value ``amplitude``."""
    sync = f"      %s:2 = pulse.sync %a0, %b0 : {SYNC}\n" if synced else ""
    a0, b0 = ("%s#0", "%s#1") if synced else ("%a0", "%b0")
    stated = "" if period is None else f" {{pulse.period_cycles = {period} : i64}}"
    named = ' attributes {pulse.param_names = ["amplitude"]}' if values else ""
    amp = "" if values else "    %amp = arith.constant 0.25 : f64\n"
    takes = "%amp: f64, " if values else ""
    return f"""module{named} {{
  func.func @shot({takes}%qa: !pulse.qudit, %qb: !pulse.qudit) {{
{amp}    %a, %at = pulse.get_drive_line %qa : (!pulse.qudit) -> ({DT})
    %b, %bt = pulse.get_drive_line %qb : (!pulse.qudit) -> ({DT})
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %cn = arith.constant {rounds} : index
    %o:4 = scf.for %i = %c0 to %cn step %c1
        iter_args(%a0 = %a, %at0 = %at, %b0 = %b, %bt0 = %bt) -> ({DT}, {DT}) {{
{sync}      %a1, %at1 = pulse.call @x(%amp, {a0}, %at0) : (f64, {DT}) -> ({DT})
      %b1, %bt1 = pulse.call @y(%amp, {b0}, %bt0) : (f64, {DT}) -> ({DT})
      scf.yield %a1, %at1, %b1, %bt1 : {DT}, {DT}
    }}{stated}
    %a9, %at9 = pulse.call @x(%amp, %o#0, %o#1) : (f64, {DT}) -> ({DT})
    %b9, %bt9 = pulse.call @y(%amp, %o#2, %o#3) : (f64, {DT}) -> ({DT})
    return
  }}
}}"""


def two_loops(first: int | None = None, place: str | None = None) -> str:
    """Rounds of x on qudit 0, then the synced rounds of x and y of the
    shot, the first loop stating the period *first*; with *place*, both
    loops carry that one source location, as two loops written by one
    helper."""
    stated = "" if first is None else f" {{pulse.period_cycles = {first} : i64}}"
    at = "" if place is None else f" loc({place})"
    return f"""module {{
  func.func @shot(%qa: !pulse.qudit, %qb: !pulse.qudit) {{
    %amp = arith.constant 0.25 : f64
    %a, %at = pulse.get_drive_line %qa : (!pulse.qudit) -> ({DT})
    %b, %bt = pulse.get_drive_line %qb : (!pulse.qudit) -> ({DT})
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %cn = arith.constant 3 : index
    %o:2 = scf.for %i = %c0 to %cn step %c1 iter_args(%a0 = %a, %at0 = %at) -> ({DT}) {{
      %a1, %at1 = pulse.call @x(%amp, %a0, %at0) : (f64, {DT}) -> ({DT})
      scf.yield %a1, %at1 : {DT}
    }}{stated}{at}
    %p:4 = scf.for %i = %c0 to %cn step %c1
        iter_args(%a0 = %o#0, %at0 = %o#1, %b0 = %b, %bt0 = %bt) -> ({DT}, {DT}) {{
      %s:2 = pulse.sync %a0, %b0 : {SYNC}
      %a1, %at1 = pulse.call @x(%amp, %s#0, %at0) : (f64, {DT}) -> ({DT})
      %b1, %bt1 = pulse.call @y(%amp, %s#1, %bt0) : (f64, {DT}) -> ({DT})
      scf.yield %a1, %at1, %b1, %bt1 : {DT}, {DT}
    }}{at}
    return
  }}
}}"""


def with_block(plain, definitions: dict[str, str]):
    """*plain* read from a system file that holds *definitions*, of the format
    such a file states."""
    block = {"format": "cudaq-pulse.calibrations/1", "definitions": definitions}
    data = plain.as_dict() | {"format": "cudaq-pulse.system/2", "calibrations": block}
    return pulse.QuantumSystem.from_dict(data)


def with_definitions(plain, x: int = 40, y: int = 16):
    """The quantum system with x and y of *x* and *y* cycles in its block."""
    return with_block(plain, {"x": gate("x", x), "y": gate("y", y)})


def load(system, text: str, policy: str = "asap", **options):
    return pulse.load(text, entry="shot", qudits=system.qudits[:2], schedule=policy, **options)


def longest_program(duration: int):
    """A controller of both qudits' lines whose programs last at most
    *duration* ns: the module lists it (pulse.program_limits)."""
    return pulse.ControlSystem(
        controllers=[
            pulse.Controller(
                drive_lines=[0, 1], readout_lines=[0, 1], max_program_duration=duration
            )
        ]
    )


def case(name, text):
    print(f"// CASE: {name}")
    print(text)


plain = pulse.quantum_system("transmon_surface17")
system = with_definitions(plain)

# test_a_loop_that_states_no_period_takes_the_time_its_rounds_now_need
for policy in POLICIES:
    for synced in (True, False):
        for cycles in (32, 64):
            program = load(system, shot(synced=synced), policy)
            swapped = program.rebind_definitions({"x": gate("x", cycles)})
            name = f"no_period_{policy}_{'synced' if synced else 'free'}_{cycles}"
            case(name, swapped.mlir())
# CHECK-LABEL: // CASE: no_period_asap_synced_32{{$}}
# CHECK-NOT:   pulse.period_cycles ={{ }}
# CHECK-LABEL: // CASE: no_period_asap_synced_64{{$}}
# CHECK-NOT:   pulse.period_cycles ={{ }}
# CHECK-LABEL: // CASE: no_period_asap_free_32{{$}}
# CHECK-NOT:   pulse.period_cycles ={{ }}
# CHECK-LABEL: // CASE: no_period_asap_free_64{{$}}
# CHECK-NOT:   pulse.period_cycles ={{ }}
# CHECK-LABEL: // CASE: no_period_alap_synced_32{{$}}
# CHECK-NOT:   pulse.period_cycles ={{ }}
# CHECK-LABEL: // CASE: no_period_alap_synced_64{{$}}
# CHECK-NOT:   pulse.period_cycles ={{ }}
# CHECK-LABEL: // CASE: no_period_alap_free_32{{$}}
# CHECK-NOT:   pulse.period_cycles ={{ }}
# CHECK-LABEL: // CASE: no_period_alap_free_64{{$}}
# CHECK-NOT:   pulse.period_cycles ={{ }}
# CHECK-LABEL: // CASE: no_period_rcp_synced_32{{$}}
# CHECK-NOT:   pulse.period_cycles ={{ }}
# CHECK-LABEL: // CASE: no_period_rcp_synced_64{{$}}
# CHECK-NOT:   pulse.period_cycles ={{ }}
# CHECK-LABEL: // CASE: no_period_rcp_free_32{{$}}
# CHECK-NOT:   pulse.period_cycles ={{ }}
# CHECK-LABEL: // CASE: no_period_rcp_free_64{{$}}
# CHECK-NOT:   pulse.period_cycles ={{ }}
# CHECK-LABEL: // CASE: no_period_alap_rcp_synced_32{{$}}
# CHECK-NOT:   pulse.period_cycles ={{ }}
# CHECK-LABEL: // CASE: no_period_alap_rcp_synced_64{{$}}
# CHECK-NOT:   pulse.period_cycles ={{ }}
# CHECK-LABEL: // CASE: no_period_alap_rcp_free_32{{$}}
# CHECK-NOT:   pulse.period_cycles ={{ }}
# CHECK-LABEL: // CASE: no_period_alap_rcp_free_64{{$}}
# CHECK-NOT:   pulse.period_cycles ={{ }}

# test_a_loop_that_states_its_period_keeps_it_and_the_next_loop_does_not
for policy in POLICIES:
    program = load(system, two_loops(first=48), policy)
    swapped = program.rebind_definitions({"x": gate("x", 32)})
    case(f"stated_{policy}_kept", swapped.mlir())
    case(f"stated_{policy}_not_40", swapped.mlir())
# CHECK-LABEL: // CASE: stated_asap_kept{{$}}
# CHECK:       pulse.period_cycles = 48 : i64
# CHECK-NOT:   pulse.period_cycles = 48 : i64
# CHECK-LABEL: // CASE: stated_asap_not_40{{$}}
# CHECK-NOT:   pulse.period_cycles = 40 : i64
# CHECK-LABEL: // CASE: stated_alap_kept{{$}}
# CHECK:       pulse.period_cycles = 48 : i64
# CHECK-NOT:   pulse.period_cycles = 48 : i64
# CHECK-LABEL: // CASE: stated_alap_not_40{{$}}
# CHECK-NOT:   pulse.period_cycles = 40 : i64
# CHECK-LABEL: // CASE: stated_rcp_kept{{$}}
# CHECK:       pulse.period_cycles = 48 : i64
# CHECK-NOT:   pulse.period_cycles = 48 : i64
# CHECK-LABEL: // CASE: stated_rcp_not_40{{$}}
# CHECK-NOT:   pulse.period_cycles = 40 : i64
# CHECK-LABEL: // CASE: stated_alap_rcp_kept{{$}}
# CHECK:       pulse.period_cycles = 48 : i64
# CHECK-NOT:   pulse.period_cycles = 48 : i64
# CHECK-LABEL: // CASE: stated_alap_rcp_not_40{{$}}
# CHECK-NOT:   pulse.period_cycles = 40 : i64

# test_a_swap_of_the_same_timing_equals_a_fresh_load_and_schedules_nothing:
# the module keeps the controller's longest program, which the check of its
# limits reads, whatever the shape of x.
for policy in POLICIES:
    for text in ("free", "synced", "period", "two_loops"):
        for limited in (False, True):
            module = {
                "free": shot(),
                "synced": shot(synced=True),
                "period": shot(period=72),
                "two_loops": two_loops(first=48),
            }[text]
            options = {"control_system": longest_program(5_000)} if limited else {}
            program = load(system, module, policy, **options)
            program.rebind_definitions({"x": gate("x", 40, 0.1)})
            for shape in (0.2, 0.3, 0.0):
                swapped = program.rebind_definitions({"x": gate("x", 40, shape)})
                kept = "limited" if limited else "unlimited"
                case(f"same_timing_{policy}_{text}_{kept}_{shape}", swapped.mlir())
# CHECK-LABEL: // CASE: same_timing_asap_free_unlimited_0.2{{$}}
# CHECK-NOT:   pulse.program_limits
# CHECK-LABEL: // CASE: same_timing_asap_free_unlimited_0.3{{$}}
# CHECK-NOT:   pulse.program_limits
# CHECK-LABEL: // CASE: same_timing_asap_free_unlimited_0.0{{$}}
# CHECK-NOT:   pulse.program_limits
# CHECK-LABEL: // CASE: same_timing_asap_free_limited_0.2{{$}}
# CHECK:       pulse.program_limits
# CHECK-LABEL: // CASE: same_timing_asap_free_limited_0.3{{$}}
# CHECK:       pulse.program_limits
# CHECK-LABEL: // CASE: same_timing_asap_free_limited_0.0{{$}}
# CHECK:       pulse.program_limits
# CHECK-LABEL: // CASE: same_timing_asap_synced_unlimited_0.2{{$}}
# CHECK-NOT:   pulse.program_limits
# CHECK-LABEL: // CASE: same_timing_asap_synced_unlimited_0.3{{$}}
# CHECK-NOT:   pulse.program_limits
# CHECK-LABEL: // CASE: same_timing_asap_synced_unlimited_0.0{{$}}
# CHECK-NOT:   pulse.program_limits
# CHECK-LABEL: // CASE: same_timing_asap_synced_limited_0.2{{$}}
# CHECK:       pulse.program_limits
# CHECK-LABEL: // CASE: same_timing_asap_synced_limited_0.3{{$}}
# CHECK:       pulse.program_limits
# CHECK-LABEL: // CASE: same_timing_asap_synced_limited_0.0{{$}}
# CHECK:       pulse.program_limits
# CHECK-LABEL: // CASE: same_timing_asap_period_unlimited_0.2{{$}}
# CHECK-NOT:   pulse.program_limits
# CHECK-LABEL: // CASE: same_timing_asap_period_unlimited_0.3{{$}}
# CHECK-NOT:   pulse.program_limits
# CHECK-LABEL: // CASE: same_timing_asap_period_unlimited_0.0{{$}}
# CHECK-NOT:   pulse.program_limits
# CHECK-LABEL: // CASE: same_timing_asap_period_limited_0.2{{$}}
# CHECK:       pulse.program_limits
# CHECK-LABEL: // CASE: same_timing_asap_period_limited_0.3{{$}}
# CHECK:       pulse.program_limits
# CHECK-LABEL: // CASE: same_timing_asap_period_limited_0.0{{$}}
# CHECK:       pulse.program_limits
# CHECK-LABEL: // CASE: same_timing_asap_two_loops_unlimited_0.2{{$}}
# CHECK-NOT:   pulse.program_limits
# CHECK-LABEL: // CASE: same_timing_asap_two_loops_unlimited_0.3{{$}}
# CHECK-NOT:   pulse.program_limits
# CHECK-LABEL: // CASE: same_timing_asap_two_loops_unlimited_0.0{{$}}
# CHECK-NOT:   pulse.program_limits
# CHECK-LABEL: // CASE: same_timing_asap_two_loops_limited_0.2{{$}}
# CHECK:       pulse.program_limits
# CHECK-LABEL: // CASE: same_timing_asap_two_loops_limited_0.3{{$}}
# CHECK:       pulse.program_limits
# CHECK-LABEL: // CASE: same_timing_asap_two_loops_limited_0.0{{$}}
# CHECK:       pulse.program_limits
# CHECK-LABEL: // CASE: same_timing_alap_free_unlimited_0.2{{$}}
# CHECK-NOT:   pulse.program_limits
# CHECK-LABEL: // CASE: same_timing_alap_free_unlimited_0.3{{$}}
# CHECK-NOT:   pulse.program_limits
# CHECK-LABEL: // CASE: same_timing_alap_free_unlimited_0.0{{$}}
# CHECK-NOT:   pulse.program_limits
# CHECK-LABEL: // CASE: same_timing_alap_free_limited_0.2{{$}}
# CHECK:       pulse.program_limits
# CHECK-LABEL: // CASE: same_timing_alap_free_limited_0.3{{$}}
# CHECK:       pulse.program_limits
# CHECK-LABEL: // CASE: same_timing_alap_free_limited_0.0{{$}}
# CHECK:       pulse.program_limits
# CHECK-LABEL: // CASE: same_timing_alap_synced_unlimited_0.2{{$}}
# CHECK-NOT:   pulse.program_limits
# CHECK-LABEL: // CASE: same_timing_alap_synced_unlimited_0.3{{$}}
# CHECK-NOT:   pulse.program_limits
# CHECK-LABEL: // CASE: same_timing_alap_synced_unlimited_0.0{{$}}
# CHECK-NOT:   pulse.program_limits
# CHECK-LABEL: // CASE: same_timing_alap_synced_limited_0.2{{$}}
# CHECK:       pulse.program_limits
# CHECK-LABEL: // CASE: same_timing_alap_synced_limited_0.3{{$}}
# CHECK:       pulse.program_limits
# CHECK-LABEL: // CASE: same_timing_alap_synced_limited_0.0{{$}}
# CHECK:       pulse.program_limits
# CHECK-LABEL: // CASE: same_timing_alap_period_unlimited_0.2{{$}}
# CHECK-NOT:   pulse.program_limits
# CHECK-LABEL: // CASE: same_timing_alap_period_unlimited_0.3{{$}}
# CHECK-NOT:   pulse.program_limits
# CHECK-LABEL: // CASE: same_timing_alap_period_unlimited_0.0{{$}}
# CHECK-NOT:   pulse.program_limits
# CHECK-LABEL: // CASE: same_timing_alap_period_limited_0.2{{$}}
# CHECK:       pulse.program_limits
# CHECK-LABEL: // CASE: same_timing_alap_period_limited_0.3{{$}}
# CHECK:       pulse.program_limits
# CHECK-LABEL: // CASE: same_timing_alap_period_limited_0.0{{$}}
# CHECK:       pulse.program_limits
# CHECK-LABEL: // CASE: same_timing_alap_two_loops_unlimited_0.2{{$}}
# CHECK-NOT:   pulse.program_limits
# CHECK-LABEL: // CASE: same_timing_alap_two_loops_unlimited_0.3{{$}}
# CHECK-NOT:   pulse.program_limits
# CHECK-LABEL: // CASE: same_timing_alap_two_loops_unlimited_0.0{{$}}
# CHECK-NOT:   pulse.program_limits
# CHECK-LABEL: // CASE: same_timing_alap_two_loops_limited_0.2{{$}}
# CHECK:       pulse.program_limits
# CHECK-LABEL: // CASE: same_timing_alap_two_loops_limited_0.3{{$}}
# CHECK:       pulse.program_limits
# CHECK-LABEL: // CASE: same_timing_alap_two_loops_limited_0.0{{$}}
# CHECK:       pulse.program_limits
# CHECK-LABEL: // CASE: same_timing_rcp_free_unlimited_0.2{{$}}
# CHECK-NOT:   pulse.program_limits
# CHECK-LABEL: // CASE: same_timing_rcp_free_unlimited_0.3{{$}}
# CHECK-NOT:   pulse.program_limits
# CHECK-LABEL: // CASE: same_timing_rcp_free_unlimited_0.0{{$}}
# CHECK-NOT:   pulse.program_limits
# CHECK-LABEL: // CASE: same_timing_rcp_free_limited_0.2{{$}}
# CHECK:       pulse.program_limits
# CHECK-LABEL: // CASE: same_timing_rcp_free_limited_0.3{{$}}
# CHECK:       pulse.program_limits
# CHECK-LABEL: // CASE: same_timing_rcp_free_limited_0.0{{$}}
# CHECK:       pulse.program_limits
# CHECK-LABEL: // CASE: same_timing_rcp_synced_unlimited_0.2{{$}}
# CHECK-NOT:   pulse.program_limits
# CHECK-LABEL: // CASE: same_timing_rcp_synced_unlimited_0.3{{$}}
# CHECK-NOT:   pulse.program_limits
# CHECK-LABEL: // CASE: same_timing_rcp_synced_unlimited_0.0{{$}}
# CHECK-NOT:   pulse.program_limits
# CHECK-LABEL: // CASE: same_timing_rcp_synced_limited_0.2{{$}}
# CHECK:       pulse.program_limits
# CHECK-LABEL: // CASE: same_timing_rcp_synced_limited_0.3{{$}}
# CHECK:       pulse.program_limits
# CHECK-LABEL: // CASE: same_timing_rcp_synced_limited_0.0{{$}}
# CHECK:       pulse.program_limits
# CHECK-LABEL: // CASE: same_timing_rcp_period_unlimited_0.2{{$}}
# CHECK-NOT:   pulse.program_limits
# CHECK-LABEL: // CASE: same_timing_rcp_period_unlimited_0.3{{$}}
# CHECK-NOT:   pulse.program_limits
# CHECK-LABEL: // CASE: same_timing_rcp_period_unlimited_0.0{{$}}
# CHECK-NOT:   pulse.program_limits
# CHECK-LABEL: // CASE: same_timing_rcp_period_limited_0.2{{$}}
# CHECK:       pulse.program_limits
# CHECK-LABEL: // CASE: same_timing_rcp_period_limited_0.3{{$}}
# CHECK:       pulse.program_limits
# CHECK-LABEL: // CASE: same_timing_rcp_period_limited_0.0{{$}}
# CHECK:       pulse.program_limits
# CHECK-LABEL: // CASE: same_timing_rcp_two_loops_unlimited_0.2{{$}}
# CHECK-NOT:   pulse.program_limits
# CHECK-LABEL: // CASE: same_timing_rcp_two_loops_unlimited_0.3{{$}}
# CHECK-NOT:   pulse.program_limits
# CHECK-LABEL: // CASE: same_timing_rcp_two_loops_unlimited_0.0{{$}}
# CHECK-NOT:   pulse.program_limits
# CHECK-LABEL: // CASE: same_timing_rcp_two_loops_limited_0.2{{$}}
# CHECK:       pulse.program_limits
# CHECK-LABEL: // CASE: same_timing_rcp_two_loops_limited_0.3{{$}}
# CHECK:       pulse.program_limits
# CHECK-LABEL: // CASE: same_timing_rcp_two_loops_limited_0.0{{$}}
# CHECK:       pulse.program_limits
# CHECK-LABEL: // CASE: same_timing_alap_rcp_free_unlimited_0.2{{$}}
# CHECK-NOT:   pulse.program_limits
# CHECK-LABEL: // CASE: same_timing_alap_rcp_free_unlimited_0.3{{$}}
# CHECK-NOT:   pulse.program_limits
# CHECK-LABEL: // CASE: same_timing_alap_rcp_free_unlimited_0.0{{$}}
# CHECK-NOT:   pulse.program_limits
# CHECK-LABEL: // CASE: same_timing_alap_rcp_free_limited_0.2{{$}}
# CHECK:       pulse.program_limits
# CHECK-LABEL: // CASE: same_timing_alap_rcp_free_limited_0.3{{$}}
# CHECK:       pulse.program_limits
# CHECK-LABEL: // CASE: same_timing_alap_rcp_free_limited_0.0{{$}}
# CHECK:       pulse.program_limits
# CHECK-LABEL: // CASE: same_timing_alap_rcp_synced_unlimited_0.2{{$}}
# CHECK-NOT:   pulse.program_limits
# CHECK-LABEL: // CASE: same_timing_alap_rcp_synced_unlimited_0.3{{$}}
# CHECK-NOT:   pulse.program_limits
# CHECK-LABEL: // CASE: same_timing_alap_rcp_synced_unlimited_0.0{{$}}
# CHECK-NOT:   pulse.program_limits
# CHECK-LABEL: // CASE: same_timing_alap_rcp_synced_limited_0.2{{$}}
# CHECK:       pulse.program_limits
# CHECK-LABEL: // CASE: same_timing_alap_rcp_synced_limited_0.3{{$}}
# CHECK:       pulse.program_limits
# CHECK-LABEL: // CASE: same_timing_alap_rcp_synced_limited_0.0{{$}}
# CHECK:       pulse.program_limits
# CHECK-LABEL: // CASE: same_timing_alap_rcp_period_unlimited_0.2{{$}}
# CHECK-NOT:   pulse.program_limits
# CHECK-LABEL: // CASE: same_timing_alap_rcp_period_unlimited_0.3{{$}}
# CHECK-NOT:   pulse.program_limits
# CHECK-LABEL: // CASE: same_timing_alap_rcp_period_unlimited_0.0{{$}}
# CHECK-NOT:   pulse.program_limits
# CHECK-LABEL: // CASE: same_timing_alap_rcp_period_limited_0.2{{$}}
# CHECK:       pulse.program_limits
# CHECK-LABEL: // CASE: same_timing_alap_rcp_period_limited_0.3{{$}}
# CHECK:       pulse.program_limits
# CHECK-LABEL: // CASE: same_timing_alap_rcp_period_limited_0.0{{$}}
# CHECK:       pulse.program_limits
# CHECK-LABEL: // CASE: same_timing_alap_rcp_two_loops_unlimited_0.2{{$}}
# CHECK-NOT:   pulse.program_limits
# CHECK-LABEL: // CASE: same_timing_alap_rcp_two_loops_unlimited_0.3{{$}}
# CHECK-NOT:   pulse.program_limits
# CHECK-LABEL: // CASE: same_timing_alap_rcp_two_loops_unlimited_0.0{{$}}
# CHECK-NOT:   pulse.program_limits
# CHECK-LABEL: // CASE: same_timing_alap_rcp_two_loops_limited_0.2{{$}}
# CHECK:       pulse.program_limits
# CHECK-LABEL: // CASE: same_timing_alap_rcp_two_loops_limited_0.3{{$}}
# CHECK:       pulse.program_limits
# CHECK-LABEL: // CASE: same_timing_alap_rcp_two_loops_limited_0.0{{$}}
# CHECK:       pulse.program_limits

# test_what_it_refuses: a definition that takes another argument.
for policy in POLICIES:
    program = load(system, shot(period=72), policy)
    takes_two = gate("x", 64).replace("(%amp: f64, ", "(%amp: f64, %beta: f64, ")
    try:
        program.rebind_definitions({"x": takes_two})
    except CompilationError as error:
        case(f"refused_{policy}", str(error))
# CHECK-LABEL: // CASE: refused_asap{{$}}
# CHECK-NEXT:  {{^}}rebind_definitions(): shot calls @x with (f64, !pulse.drive_line, !pulse.tone) and takes (!pulse.drive_line, !pulse.tone) from it; its definition runs as @x.
# CHECK-LABEL: // CASE: refused_alap{{$}}
# CHECK-NEXT:  {{^}}rebind_definitions(): shot calls @x with (f64, !pulse.drive_line, !pulse.tone) and takes (!pulse.drive_line, !pulse.tone) from it; its definition runs as @x.
# CHECK-LABEL: // CASE: refused_rcp{{$}}
# CHECK-NEXT:  {{^}}rebind_definitions(): shot calls @x with (f64, !pulse.drive_line, !pulse.tone) and takes (!pulse.drive_line, !pulse.tone) from it; its definition runs as @x.
# CHECK-LABEL: // CASE: refused_alap_rcp{{$}}
# CHECK-NEXT:  {{^}}rebind_definitions(): shot calls @x with (f64, !pulse.drive_line, !pulse.tone) and takes (!pulse.drive_line, !pulse.tone) from it; its definition runs as @x.
