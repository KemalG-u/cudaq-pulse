# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck --strict-whitespace %s

# Kernels on a broadcast drive line (one tone that reaches qudits 0, 1 and
# 2): beside a line of its own, with a stated tone, on offsets from one
# reference, on own carriers, and with idle replacement. Replaces the text
# checks of, from tests/test_broadcast_lines.py:
#   test_a_line_of_its_own_beside_the_broadcast_line
#   test_a_stated_tone_is_the_line_s_whatever_its_qudits_are_at
#   test_on_offsets_from_one_reference_the_tone_is_the_offset_its_qudits_share
#   test_on_own_carriers_the_tone_is_at_the_carrier_of_every_qudit_it_reaches
#   test_idle_replacement_and_the_line_trace_together

import os

import cudaq_pulse as pulse
from cudaq_pulse.controller import DriveLine
from cudaq_pulse.quantum_systems import Offset, PhysicalQudit

os.environ.setdefault("CUDAQ_PULSE_VERIFY", "1")


def case(name, text):
    print(f"// CASE: {name}")
    print(text)


def _qudits(count, step_hz=0.0):
    return pulse.quantum_system(
        name="chip",
        qudits={
            i: PhysicalQudit(i, 5.0e9 + step_hz * i, 50.0, 30.0, anharmonicity_hz=-2.5e8)
            for i in range(count)
        },
        clock_ghz=1.0,
    )


def _box(*drive_lines, readout_lines=(0, 1, 2), **limits):
    return pulse.Controller(
        clock_ghz=1.0, drive_lines=list(drive_lines), readout_lines=list(readout_lines), **limits
    )


def _with_offsets(frequencies):
    return pulse.quantum_system(
        name="chip",
        qudits={i: PhysicalQudit(i, f, 50.0, 30.0) for i, f in enumerate(frequencies)},
        clock_ghz=1.0,
    )


BEAM = DriveLine([0, 1, 2], broadcast=True)


@pulse.kernel
def by_one(q):
    drive(get_drive_line(q), gaussian(40, 0.3, 10))


def _lowered(kernel, qs, box, *indices, **options):
    compiled = pulse.compile(kernel, quantum_system=qs, control_system=box, **options)
    return compiled.lower(*(qs.qudits[i] for i in indices))


# A line of its own beside the broadcast line: the lines that take a drive
# line are these two, in this order (each up to its attributes).
@pulse.kernel
def both(a, d):
    beam = get_drive_line(a)
    own = get_drive_line(d)
    sync(beam, own)
    drive(beam, square(40, 0.2))
    drive(own, square(40, 0.2))


qs = _qudits(4)
case("own_line", _lowered(both, qs, _box(BEAM, 3, readout_lines=(0, 1, 2, 3)), 1, 3).mlir())
# CHECK-LABEL: // CASE: own_line{{$}}
# CHECK-NOT:   pulse.get_drive_line
# CHECK:       {{^ *}}%line, %tone = pulse.get_drive_line %0, %1, %2{{( \{.*| *)$}}
# CHECK-NOT:   pulse.get_drive_line
# CHECK:       {{^ *}}%line_1, %tone_2 = pulse.get_drive_line %3{{( \{.*| *)$}}
# CHECK-NOT:   pulse.get_drive_line

# A stated tone is the line's, whatever its qudits are at.
qs = _qudits(3, step_hz=1.5e8)
box = _box(DriveLine([0, 1, 2], broadcast=True, frequency_hz=5.1e9))
case("stated", _lowered(by_one, qs, box, 2).mlir())
# CHECK-LABEL: // CASE: stated{{$}}
# CHECK:       pulse.get_drive_line %0, %1, %2 {frequency_hz = 5.100000e+09 : f64}

# On offsets from one reference, the tone is the offset its qudits share.
qs = _with_offsets([Offset(1.5e8)] * 3)
case("offsets", _lowered(by_one, qs, _box(BEAM), 1).mlir())
# CHECK-LABEL: // CASE: offsets{{$}}
# CHECK:       pulse.get_drive_line %0, %1, %2 {frequency_hz = 1.500000e+08 : f64}


# On own carriers, the tone is at the carrier of every qudit it reaches.
@pulse.kernel
def detuned(q):
    beam = get_drive_line(q)
    drive(beam, gaussian(40, 0.3, 10))
    shift_frequency(beam.tone, 2.0e6)
    drive(beam, gaussian(40, 0.3, 10))


qs = _with_offsets([None] * 3)
case("own_carriers", _lowered(detuned, qs, _box(BEAM), 1).mlir())
# CHECK-LABEL: // CASE: own_carriers{{$}}
# CHECK:       pulse.get_drive_line %0, %1, %2 {frequency_hz = 0.000000e+00 : f64}


# Idle replacement and the line trace together: one line takes the
# broadcast line.
@pulse.kernel
def echo(qudit, window):
    line = get_drive_line(qudit)
    lead = (window - 40) // 2
    wait(line, lead)
    drive(line, square(40, 0.1))
    wait(line, window - 40 - lead)


@pulse.kernel
def gap(b, d):
    beam = get_drive_line(b)
    own = get_drive_line(d)
    drive(beam, square(40, 0.1))
    drive(own, square(400, 0.1))
    sync(beam, own)
    drive(beam, square(40, 0.1))


qs = _qudits(4)
box = _box(BEAM, 3, readout_lines=(0, 1, 2, 3))
rule = pulse.IdleReplacement(echo, threshold=100 * pulse.ns)
compiled = pulse.compile(gap, quantum_system=qs, control_system=box).replace_idle(rule)
case("idle_replacement", compiled.lower(qs.qudits[1], qs.qudits[3]).mlir())
# CHECK-LABEL: // CASE: idle_replacement{{$}}
# CHECK:       {{^.*(pulse\.get_drive_line.*%0, %1, %2|%0, %1, %2.*pulse\.get_drive_line).*$}}
# CHECK-NOT:   {{^.*(pulse\.get_drive_line.*%0, %1, %2|%0, %1, %2.*pulse\.get_drive_line).*$}}
