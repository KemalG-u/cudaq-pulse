# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck --strict-whitespace %s

# Kernels that take an expectation: where the statement stands in the
# module, the qudits it names, and the module read back. Replaces, from
# tests/test_expectation.py, the module checks of:
#   test_fusion_joins_drives_across_a_statement_which_reads_the_drive_where_the_first_ended
#   test_a_statement_at_the_time_a_measurement_ends_is_taken_in_program_order
#   test_a_qudit_driven_through_a_line_fetched_after_the_statement_is_not_refused
#   test_a_program_that_takes_an_expectation_is_read_back_on_every_path
#   test_a_program_with_a_coupling_line_compiles_and_its_simulation_is_refused_by_name
#   test_a_qudit_driven_only_on_its_coupling_line_is_one_the_program_uses

import math
import os
import sys
from pathlib import Path

import cudaq_pulse as pulse
import numpy as np
from cudaq_pulse._native._cudaq_pulse_native import MLIRPipeline
from cudaq_pulse.ops import (
    drive,
    expectation,
    get_coupling_line,
    get_drive_line,
    get_readout_line,
    readout,
    square,
    sync,
    wait,
)
from cudaq_pulse.quantum_systems import Coupling, MicrowaveDrive, PhysicalQudit
from cudaq_pulse.quantum_systems._registry import ENV_VAR, register_quantum_system
from cudaq_pulse.quantum_systems.tuning import FluxTuning

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tests._handles import ladder_target  # noqa: E402

# As the suite does, the process quantum system is the ladder of 8192 qudits.
register_quantum_system("ladder", lambda arg: ladder_target(int(arg) if arg else 64))
os.environ[ENV_VAR] = "ladder:8192"
os.environ.setdefault("CUDAQ_PULSE_VERIFY", "1")


def _system(anharmonicity_hz, count=1):
    return pulse.quantum_system(
        name="expectation",
        qudits={
            i: PhysicalQudit(
                i,
                4.0e9 + 0.3e9 * i,
                0.0,
                0.0,
                anharmonicity_hz=anharmonicity_hz,
                drive=MicrowaveDrive(amplitude_scale_rad_per_ns=1.0),
            )
            for i in range(count)
        },
    )


def number(a):
    return a.conj().T @ a


def z(a):
    return np.eye(len(a)) - 2 * a.conj().T @ a


OSCILLATOR = _system(0.0)
QUBIT = _system(-2.0e8)
CLOCK = OSCILLATOR.clock_ghz


def _cycles(ns):
    return int(round(ns * CLOCK))


def _coupled_system():
    tuning = FluxTuning(ec_hz=1.65e8, ej_max_hz=2.6e10, asymmetry=0.47, idle_flux=0.0)
    return pulse.quantum_system(
        name="coupled",
        qudits={
            i: PhysicalQudit(
                i, 5.0e9 + 1.0e8 * i, 50.0, 30.0, anharmonicity_hz=-3.0e8, tuning=tuning
            )
            for i in range(2)
        },
        couplings=[Coupling((0, 1), 4.0e6, charge_coupling_hz=3e6)],
    )


_TAKEN = """
module {
  func.func @taken(%q: !pulse.qudit) attributes {
      pulse.schedule_state = #pulse.schedule_state<timed>} {
    %d, %t = pulse.get_drive_line %q : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %n = arith.constant 40 : i64
    %amp = arith.constant 0.05 : f64
    %zero = arith.constant 0.0 : f64
    %w = pulse.square %n, %amp, %zero : i64, f64, f64 -> !pulse.waveform
    %d1, %t1 = pulse.drive %d, %w, %t <{duration_cycles = 40 : i64, start_cycles = 0 : i64}>
        : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    %d2 = simulation.expectation %d1 <{duration_cycles = 0 : i64, start_cycles = 40 : i64}>
        {number = 0 : i64, operator_name = "number__0"} : !pulse.drive_line -> !pulse.drive_line
    return
  }
}
"""


def case(name, text):
    print(f"// CASE: {name}")
    print(text)


def statement_lines(text):
    return [x for x in text.splitlines() if "simulation.expectation" in x]


# Fusion joins the drives across the statement, which reads the drive where
# the first ended: the first line of the statement.
@pulse.kernel
def taken(q):
    d = get_drive_line(q)
    drive(d, square(40, 0.1))
    n = expectation(q, number)
    drive(d, square(40, 0.1))
    return n


line = statement_lines(pulse.compile(taken).lower(OSCILLATOR.qudits[0]).mlir())[0]
case("fused_start", line)
case("fused_offsets", line)

# CHECK-LABEL: // CASE: fused_start{{$}}
# CHECK:       start_cycles = 40
# CHECK-LABEL: // CASE: fused_offsets{{$}}
# CHECK:       simulation.line_offsets = array<i64: 40>


# Statements before and after a readout stand at the same time: the start
# of each statement line (two of them), then "end".
@pulse.kernel
def ordered(q):
    d, r = get_drive_line(q), get_readout_line(q)
    drive(d, square(_cycles(20.0), math.pi / 2 / 20.0))
    sync(d, r)
    wait(d, 32)
    first = expectation((q,), z)
    m = readout(r, square(32, 0.05))
    sync(d, r)
    second = expectation(q, z)
    return m, first, second


text = pulse.compile(ordered).lower(QUBIT.qudits[0]).mlir()
starts = [x.split("start_cycles = ")[1].split(" ")[0] for x in statement_lines(text)]
case("ordered_starts", "\n".join([*starts, "end"]))

# CHECK-LABEL: // CASE: ordered_starts{{$}}
# CHECK-NEXT:  {{^}}[[START:[^ ]+]]{{$}}
# CHECK-NEXT:  {{^}}[[START]]{{$}}
# CHECK-NEXT:  {{^}}end{{$}}


# A qudit driven through a line fetched after the statement: the statement
# names it.
system = _system(-2.0e8, 2)


@pulse.kernel
def lazy(a, b):
    d = get_drive_line(a)
    get_readout_line(b)
    drive(d, square(40, 0.1))
    n = expectation(b, z)
    drive(get_drive_line(b), square(40, 0.1))
    return n


case("lazy", pulse.compile(lazy, schedule="asap").lower(*system.qudits).mlir())

# CHECK-LABEL: // CASE: lazy{{$}}
# CHECK:       simulation.qudits = array<i64: 1>


# The statement is read back from the module's text and from a module
# loaded as another compiler's.
@pulse.kernel
def photons(q):
    d = get_drive_line(q)
    drive(d, square(40, 0.05))
    return expectation(q, number)


q = OSCILLATOR.qudits[0]
text = pulse.compile(photons).lower(q).mlir()
case("read_back_text", MLIRPipeline().parse_to_module(text).print())
case("read_back_loaded", pulse.load(_TAKEN, entry="taken", qudits=[q]).mlir())

# CHECK-LABEL: // CASE: read_back_text{{$}}
# CHECK:       simulation.expectation
# CHECK-LABEL: // CASE: read_back_loaded{{$}}
# CHECK:       simulation.expectation


# A program with a coupling line compiles without a control system.
@pulse.kernel
def coupled(q):
    drive(get_coupling_line(q), square(_cycles(20.0), 0.01))
    drive(get_drive_line(q), square(_cycles(20.0), 0.05))
    return expectation(q, z)


@pulse.kernel
def flux_only(q):
    drive(get_coupling_line(q), square(_cycles(20.0), 0.01))
    return expectation(q, z)


system = _coupled_system()
for name, kernel in (("coupled", coupled), ("flux_only", flux_only)):
    case(name, pulse.compile(kernel, quantum_system=system).lower(system.qudits[0]).mlir())

# CHECK-LABEL: // CASE: coupled{{$}}
# CHECK-DAG:   simulation.expectation
# CHECK-DAG:   pulse.get_coupling_line
# CHECK-LABEL: // CASE: flux_only{{$}}
# CHECK-DAG:   simulation.expectation
# CHECK-DAG:   pulse.get_coupling_line
