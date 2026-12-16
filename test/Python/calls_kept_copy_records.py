# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck %s

# A readout gate that reads two qudits at once and returns both records,
# called under one readout at once (and four drives, a feedback latency of
# 37 cycles), scheduled on the module by the native schedule: the call runs
# the copy under those limits, which reads the first qudit and then the
# second, 100 cycles later. The gate in the branch on the second record
# starts the copy's second readout's end, then the latency, after the
# copy's start (200 + 37 cycles); a kept loop stays one loop whatever its
# rounds, with each call written once (under rcp its first round is
# scheduled apart, with calls of its own). Replaces
# test_the_kept_module_runs_the_copy_and_places_the_branch_after_its_record
# (tests/test_calls_kept_copy_records.py).

from cudaq_pulse._native import _cudaq_pulse_native as native

D, R, T, W, M = (
    "!pulse.drive_line",
    "!pulse.readout_line",
    "!pulse.tone",
    "!pulse.waveform",
    "!pulse.measurement",
)
TIMED = "pulse.schedule_state = #pulse.schedule_state<timed>"
LATENCY = 37
READ = 100
LINES = ", ".join([D, T, R, T] * 2)

X = f"""
  func.func private @x(%d: {D}, %t: {T}) -> ({D}, {T})
      attributes {{pulse.length_cycles = 16 : i64, {TIMED}}} {{
    %n = arith.constant 16 : i64
    %amp = arith.constant 0.5 : f64
    %zero = arith.constant 0.0 : f64
    %w = pulse.square %n, %amp, %zero : i64, f64, f64 -> {W}
    %d1, %t1 = pulse.drive %d, %w, %t <{{duration_cycles = 16 : i64, start_cycles = 0 : i64}}>
        : {D}, {W}, {T} -> {D}, {T}
    return %d1, %t1 : {D}, {T}
  }}
"""

# Takes both lines of each qudit, syncs them before the qudit's readout and
# after it, so the drive line is held to the readout's end.
READ2 = f"""
  func.func private @read2(%d0: {D}, %dt0: {T}, %r0: {R}, %rt0: {T}, %d1: {D}, %dt1: {T}, %r1: {R}, %rt1: {T}) -> ({LINES}, {M}, {M})
      attributes {{pulse.length_cycles = {READ} : i64, {TIMED}}} {{
    %n = arith.constant {READ} : i64
    %amp = arith.constant 0.05 : f64
    %zero = arith.constant 0.0 : f64
    %w = pulse.square %n, %amp, %zero : i64, f64, f64 -> {W}
    %s0:2 = pulse.sync %d0, %r0 : {D}, {R} -> {D}, {R}
    %a0, %at0, %m0 = pulse.readout %s0#1, %w, %rt0, iq <{{duration_cycles = {READ} : i64, start_cycles = 0 : i64}}> : {R}, {W}, {T} -> {R}, {T}, {M}
    %e0:2 = pulse.sync %s0#0, %a0 : {D}, {R} -> {D}, {R}
    %s1:2 = pulse.sync %d1, %r1 : {D}, {R} -> {D}, {R}
    %a1, %at1, %m1 = pulse.readout %s1#1, %w, %rt1, iq <{{duration_cycles = {READ} : i64, start_cycles = 0 : i64}}> : {R}, {W}, {T} -> {R}, {T}, {M}
    %e1:2 = pulse.sync %s1#0, %a1 : {D}, {R} -> {D}, {R}
    return %e0#0, %dt0, %e0#1, %at0, %e1#0, %dt1, %e1#1, %at1, %m0, %m1 : {LINES}, {M}, {M}
  }}
"""


def round_(q: list[list[str]], first: int) -> tuple[list[str], list[list[str]]]:
    """A gate on each qudit, the readout of both, and a gate on the first
    where the second's record is set; the lines it writes and the names of
    each qudit's (drive line, tone, readout line, tone) after it."""
    n = first
    lines = []
    for k in range(2):
        lines.append(f"%x{n}:2 = pulse.call @x({q[k][0]}, {q[k][1]}) : ({D}, {T}) -> ({D}, {T})")
        q[k][:2] = [f"%x{n}#0", f"%x{n}#1"]
        n += 1
    lines.append(
        f"%read{n}:10 = pulse.call @read2({', '.join(q[0] + q[1])}) : ({LINES}) -> ({LINES}, {M}, {M})"
    )
    q = [[f"%read{n}#{4 * k + i}" for i in range(4)] for k in range(2)]
    record = f"%read{n}#9"
    n += 1
    before = list(q[0][:2])
    lines += [
        f"%bit{n} = pulse.is_set {record} : {M} -> i1",
        f"%if{n}:2 = scf.if %bit{n} -> ({D}, {T}) {{",
        f"%x{n}:2 = pulse.call @x({q[0][0]}, {q[0][1]}) : ({D}, {T}) -> ({D}, {T})",
        f"scf.yield %x{n}#0, %x{n}#1 : {D}, {T}",
        "} else {",
        f"scf.yield {before[0]}, {before[1]} : {D}, {T}",
        "}",
    ]
    q[0][:2] = [f"%if{n}#0", f"%if{n}#1"]
    return lines, q


def shot(rounds: int | None) -> str:
    """One round, or a kept loop of *rounds* rounds."""
    lines = []
    q = []
    for k in range(2):
        lines.append(f"%d{k}, %dt{k} = pulse.get_drive_line %q{k} : (!pulse.qudit) -> ({D}, {T})")
        lines.append(f"%r{k}, %rt{k} = pulse.get_readout_line %q{k} : (!pulse.qudit) -> ({R}, {T})")
        q.append([f"%d{k}", f"%dt{k}", f"%r{k}", f"%rt{k}"])
    if rounds is None:
        lines += round_(q, 1)[0]
    else:
        inits = q[0] + q[1]
        args = [f"%it{i}" for i in range(8)]
        pairs = ", ".join(f"{a} = {i}" for a, i in zip(args, inits, strict=True))
        lines += [
            "%c0 = arith.constant 0 : index",
            "%c1 = arith.constant 1 : index",
            f"%cn = arith.constant {rounds} : index",
            f"%loop:8 = scf.for %i = %c0 to %cn step %c1 iter_args({pairs}) -> ({LINES}) {{",
        ]
        body, q = round_([args[0:4], args[4:8]], 1)
        lines += body
        lines += [f"scf.yield {', '.join(q[0] + q[1])} : {LINES}", "}"]
    return (
        "module {\n"
        + X
        + READ2
        + "  func.func @shot(%q0: !pulse.qudit, %q1: !pulse.qudit) {\n"
        + "".join(f"    {line}\n" for line in lines)
        + "    return\n  }\n}\n"
    )


for policy in ("rcp", "alap_rcp"):
    for rounds in (None, 3, 1000):
        print(f"// CASE: policy={policy} rounds={rounds}")
        module = native.MLIRPipeline().parse_to_module(shot(rounds))
        module.schedule(policy, max_drives=4, max_readouts=1, readout_latency=LATENCY)
        module.run_passes(["pulse-verify"])
        print(f"third call runs: {module.call_operands()[2][:2]}")
        print(module.print())

# CHECK-LABEL: // CASE: policy=rcp rounds=None
# CHECK:       third call runs: ('read2.limit4.1.lat37', 'read2')
# CHECK-LABEL: func.func private @read2.limit4.1.lat37(
# CHECK-SAME:  !pulse.measurement, !pulse.measurement) attributes {pulse.lane_limits = array<i64: 4, 1, 0, 37>
# CHECK:       = pulse.readout {{.*}}start_cycles = 0 : i64}>
# CHECK:       = pulse.readout {{.*}}start_cycles = 100 : i64}>
# CHECK-NOT:   = pulse.readout
# CHECK-LABEL: func.func @shot(
# CHECK-NOT:   {{pulse.call|scf.for}}
# CHECK:       pulse.call @x(
# CHECK-NOT:   {{pulse.call|scf.for}}
# CHECK:       pulse.call @x(
# CHECK-NOT:   {{pulse.call|scf.for}}
# CHECK:       pulse.call @read2.limit4.1.lat37({{.*}}duration_cycles = 200 : i64{{.*}}start_cycles = [[#R:]] : i64}>
# CHECK-NOT:   {{pulse.call|scf.for}}
# CHECK:       pulse.call @x({{.*}}start_cycles = [[#R+237]] : i64}>
# CHECK-NOT:   {{pulse.call|scf.for}}

# CHECK-LABEL: // CASE: policy=rcp rounds=3
# CHECK:       third call runs: ('read2.limit4.1.lat37', 'read2')
# CHECK-LABEL: func.func private @read2.limit4.1.lat37(
# CHECK-SAME:  !pulse.measurement, !pulse.measurement) attributes {pulse.lane_limits = array<i64: 4, 1, 0, 37>
# CHECK:       = pulse.readout {{.*}}start_cycles = 0 : i64}>
# CHECK:       = pulse.readout {{.*}}start_cycles = 100 : i64}>
# CHECK-NOT:   = pulse.readout
# CHECK-LABEL: func.func @shot(
# CHECK-NOT:   {{pulse.call|scf.for}}
# CHECK:       pulse.call @x(
# CHECK-NOT:   {{pulse.call|scf.for}}
# CHECK:       pulse.call @x(
# CHECK-NOT:   {{pulse.call|scf.for}}
# CHECK:       pulse.call @read2.limit4.1.lat37({{.*}}duration_cycles = 200 : i64{{.*}}start_cycles = [[#R:]] : i64}>
# CHECK-NOT:   {{pulse.call|scf.for}}
# CHECK:       pulse.call @x({{.*}}start_cycles = [[#R+237]] : i64}>
# CHECK-NOT:   {{pulse.call|scf.for}}
# CHECK:       scf.for
# CHECK-NOT:   {{pulse.call|scf.for}}
# CHECK:       pulse.call @x(
# CHECK-NOT:   {{pulse.call|scf.for}}
# CHECK:       pulse.call @x(
# CHECK-NOT:   {{pulse.call|scf.for}}
# CHECK:       pulse.call @read2.limit4.1.lat37({{.*}}duration_cycles = 200 : i64{{.*}}start_cycles = [[#R:]] : i64}>
# CHECK-NOT:   {{pulse.call|scf.for}}
# CHECK:       pulse.call @x({{.*}}start_cycles = [[#R+237]] : i64}>
# CHECK-NOT:   {{pulse.call|scf.for}}

# CHECK-LABEL: // CASE: policy=rcp rounds=1000
# CHECK:       third call runs: ('read2.limit4.1.lat37', 'read2')
# CHECK-LABEL: func.func private @read2.limit4.1.lat37(
# CHECK-SAME:  !pulse.measurement, !pulse.measurement) attributes {pulse.lane_limits = array<i64: 4, 1, 0, 37>
# CHECK:       = pulse.readout {{.*}}start_cycles = 0 : i64}>
# CHECK:       = pulse.readout {{.*}}start_cycles = 100 : i64}>
# CHECK-NOT:   = pulse.readout
# CHECK-LABEL: func.func @shot(
# CHECK-NOT:   {{pulse.call|scf.for}}
# CHECK:       pulse.call @x(
# CHECK-NOT:   {{pulse.call|scf.for}}
# CHECK:       pulse.call @x(
# CHECK-NOT:   {{pulse.call|scf.for}}
# CHECK:       pulse.call @read2.limit4.1.lat37({{.*}}duration_cycles = 200 : i64{{.*}}start_cycles = [[#R:]] : i64}>
# CHECK-NOT:   {{pulse.call|scf.for}}
# CHECK:       pulse.call @x({{.*}}start_cycles = [[#R+237]] : i64}>
# CHECK-NOT:   {{pulse.call|scf.for}}
# CHECK:       scf.for
# CHECK-NOT:   {{pulse.call|scf.for}}
# CHECK:       pulse.call @x(
# CHECK-NOT:   {{pulse.call|scf.for}}
# CHECK:       pulse.call @x(
# CHECK-NOT:   {{pulse.call|scf.for}}
# CHECK:       pulse.call @read2.limit4.1.lat37({{.*}}duration_cycles = 200 : i64{{.*}}start_cycles = [[#R:]] : i64}>
# CHECK-NOT:   {{pulse.call|scf.for}}
# CHECK:       pulse.call @x({{.*}}start_cycles = [[#R+237]] : i64}>
# CHECK-NOT:   {{pulse.call|scf.for}}

# CHECK-LABEL: // CASE: policy=alap_rcp rounds=None
# CHECK:       third call runs: ('read2.limit4.1.lat37', 'read2')
# CHECK-LABEL: func.func private @read2.limit4.1.lat37(
# CHECK-SAME:  !pulse.measurement, !pulse.measurement) attributes {pulse.lane_limits = array<i64: 4, 1, 0, 37>
# CHECK:       = pulse.readout {{.*}}start_cycles = 0 : i64}>
# CHECK:       = pulse.readout {{.*}}start_cycles = 100 : i64}>
# CHECK-NOT:   = pulse.readout
# CHECK-LABEL: func.func @shot(
# CHECK-NOT:   {{pulse.call|scf.for}}
# CHECK:       pulse.call @x(
# CHECK-NOT:   {{pulse.call|scf.for}}
# CHECK:       pulse.call @x(
# CHECK-NOT:   {{pulse.call|scf.for}}
# CHECK:       pulse.call @read2.limit4.1.lat37({{.*}}duration_cycles = 200 : i64{{.*}}start_cycles = [[#R:]] : i64}>
# CHECK-NOT:   {{pulse.call|scf.for}}
# CHECK:       pulse.call @x({{.*}}start_cycles = [[#R+237]] : i64}>
# CHECK-NOT:   {{pulse.call|scf.for}}

# CHECK-LABEL: // CASE: policy=alap_rcp rounds=3
# CHECK:       third call runs: ('read2.limit4.1.lat37', 'read2')
# CHECK-LABEL: func.func private @read2.limit4.1.lat37(
# CHECK-SAME:  !pulse.measurement, !pulse.measurement) attributes {pulse.lane_limits = array<i64: 4, 1, 0, 37>
# CHECK:       = pulse.readout {{.*}}start_cycles = 0 : i64}>
# CHECK:       = pulse.readout {{.*}}start_cycles = 100 : i64}>
# CHECK-NOT:   = pulse.readout
# CHECK-LABEL: func.func @shot(
# CHECK-NOT:   {{pulse.call|scf.for}}
# CHECK:       scf.for
# CHECK-NOT:   {{pulse.call|scf.for}}
# CHECK:       pulse.call @x(
# CHECK-NOT:   {{pulse.call|scf.for}}
# CHECK:       pulse.call @x(
# CHECK-NOT:   {{pulse.call|scf.for}}
# CHECK:       pulse.call @read2.limit4.1.lat37({{.*}}duration_cycles = 200 : i64{{.*}}start_cycles = [[#R:]] : i64}>
# CHECK-NOT:   {{pulse.call|scf.for}}
# CHECK:       pulse.call @x({{.*}}start_cycles = [[#R+237]] : i64}>
# CHECK-NOT:   {{pulse.call|scf.for}}

# CHECK-LABEL: // CASE: policy=alap_rcp rounds=1000
# CHECK:       third call runs: ('read2.limit4.1.lat37', 'read2')
# CHECK-LABEL: func.func private @read2.limit4.1.lat37(
# CHECK-SAME:  !pulse.measurement, !pulse.measurement) attributes {pulse.lane_limits = array<i64: 4, 1, 0, 37>
# CHECK:       = pulse.readout {{.*}}start_cycles = 0 : i64}>
# CHECK:       = pulse.readout {{.*}}start_cycles = 100 : i64}>
# CHECK-NOT:   = pulse.readout
# CHECK-LABEL: func.func @shot(
# CHECK-NOT:   {{pulse.call|scf.for}}
# CHECK:       scf.for
# CHECK-NOT:   {{pulse.call|scf.for}}
# CHECK:       pulse.call @x(
# CHECK-NOT:   {{pulse.call|scf.for}}
# CHECK:       pulse.call @x(
# CHECK-NOT:   {{pulse.call|scf.for}}
# CHECK:       pulse.call @read2.limit4.1.lat37({{.*}}duration_cycles = 200 : i64{{.*}}start_cycles = [[#R:]] : i64}>
# CHECK-NOT:   {{pulse.call|scf.for}}
# CHECK:       pulse.call @x({{.*}}start_cycles = [[#R+237]] : i64}>
# CHECK-NOT:   {{pulse.call|scf.for}}
