# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck --strict-whitespace %s

# Idle windows filled by a fill that reads out (a measurement, an active
# reset), once and in every round of rolled loops. Replaces, from
# tests/test_idle_measuring_fills.py:
#   test_an_active_reset_is_a_fill
#   test_a_fill_that_reads_out_fills_every_round_of_a_rolled_loop
#   test_a_reset_fills_every_round_of_a_rolled_loop
#   test_a_reset_fills_every_round_of_a_rolled_loop_under_every_policy
#   test_a_reset_fills_every_round_of_nested_rolled_loops

import os
import sys
from pathlib import Path

import cudaq_pulse as pulse
from cudaq_pulse import _idle_reads
from cudaq_pulse.quantum_systems._registry import ENV_VAR, register_quantum_system

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tests._handles import Q, ladder_target  # noqa: E402

# As tests/conftest.py does.
register_quantum_system("ladder", lambda arg: ladder_target(int(arg) if arg else 64))
os.environ[ENV_VAR] = "ladder:8192"
os.environ.setdefault("CUDAQ_PULSE_VERIFY", "1")

_POLICIES = ["asap", "alap", "rcp", "alap_rcp"]


def case(name, text):
    print(f"// CASE: {name}")
    print(text)


@pulse.kernel
def host(a, b):
    """a idles from 40 to 2040 while b plays; a's readout line is held."""
    da = get_drive_line(a)
    db = get_drive_line(b)
    ra = get_readout_line(a)
    drive(da, square(40, 0.1))
    drive(db, square(40, 0.1))
    sync(da, db, ra)
    drive(db, square(2000, 0.01))
    sync(da, db, ra)  # ends the window
    drive(da, square(40, 0.1))
    sync(da, ra)
    return readout(ra, square(200, 0.05))


@pulse.kernel
def rounds(a, b, n: int):
    """The same idle in every round of a loop."""
    da = get_drive_line(a)
    db = get_drive_line(b)
    ra = get_readout_line(a)
    for _ in range(n):
        drive(da, square(40, 0.1))
        drive(db, square(40, 0.1))
        sync(da, db, ra)
        drive(db, square(2000, 0.01))
        sync(da, db, ra)


@pulse.kernel
def measure(qudit, window):
    line = get_drive_line(qudit)
    readout_line = get_readout_line(qudit)
    drive(line, square(40, 0.1))
    sync(line, readout_line)
    readout(readout_line, square(200, 0.05))
    sync(line, readout_line)


@pulse.kernel
def reset(qudit, window):
    line = get_drive_line(qudit)
    readout_line = get_readout_line(qudit)
    sync(line, readout_line)
    outcome = readout(readout_line, square(200, 0.05))
    sync(line, readout_line)
    if outcome:
        drive(line, square(40, 0.2))


@pulse.kernel
def nested(a, b, n: int, m: int):
    da = get_drive_line(a)
    db = get_drive_line(b)
    ra = get_readout_line(a)
    for _ in range(n):
        for _ in range(m):
            drive(da, square(40, 0.1))
            drive(db, square(40, 0.1))
            sync(da, db, ra)
            drive(db, square(2000, 0.01))
            sync(da, db, ra)
        drive(da, square(40, 0.1))
        sync(da, db, ra)


def filled(kernel, *args, fill, schedule="asap", **settings):
    """The program with its fills, built as the test's _added built it (the
    program, then the plain one), each test starting with no fill seen."""
    _idle_reads._READ_OUT.clear()
    rule = pulse.IdleReplacement(fill, **({"threshold": 100} | settings))
    compiled = pulse.compile(kernel, schedule=schedule, control_system=None)
    program = compiled.replace_idle(rule).lower(*args)
    pulse.compile(kernel, schedule=schedule, control_system=None).lower(*args)
    return program


# test_an_active_reset_is_a_fill
for schedule in ["asap", "alap"]:
    program = filled(host, Q[0], Q[1], fill=reset, schedule=schedule, align="start")
    case(f"active_reset_{schedule}", program.mlir())
# CHECK-LABEL: // CASE: active_reset_asap{{$}}
# CHECK:       scf.if
# CHECK-LABEL: // CASE: active_reset_alap{{$}}
# CHECK:       scf.if

# test_a_fill_that_reads_out_fills_every_round_of_a_rolled_loop
program = filled(rounds, Q[0], Q[1], 50, fill=measure, align="start")
case("measure_every_round", program.mlir())
# CHECK-LABEL: // CASE: measure_every_round{{$}}
# CHECK:       scf.for{{ }}
# CHECK-NOT:   scf.for{{ }}

# test_a_reset_fills_every_round_of_a_rolled_loop
text = filled(rounds, Q[0], Q[1], 50, fill=reset, align="start").mlir()
case("reset_every_round_loops", text)
# CHECK-LABEL: // CASE: reset_every_round_loops{{$}}
# CHECK:       scf.for{{ }}
# CHECK-NOT:   scf.for{{ }}
case("reset_every_round_ifs", text)
# CHECK-LABEL: // CASE: reset_every_round_ifs{{$}}
# CHECK:       scf.if
# CHECK-NOT:   scf.if

# test_a_reset_fills_every_round_of_a_rolled_loop_under_every_policy
for schedule in _POLICIES:
    program = filled(rounds, Q[0], Q[1], 50, fill=reset, schedule=schedule, align="start")
    case(f"reset_every_round_{schedule}", program.mlir())
# CHECK-LABEL: // CASE: reset_every_round_asap{{$}}
# CHECK:       scf.for{{ }}
# CHECK-NOT:   scf.for{{ }}
# CHECK-LABEL: // CASE: reset_every_round_alap{{$}}
# CHECK:       scf.for{{ }}
# CHECK-NOT:   scf.for{{ }}
# CHECK-LABEL: // CASE: reset_every_round_rcp{{$}}
# CHECK:       scf.for{{ }}
# CHECK-NOT:   scf.for{{ }}
# CHECK-LABEL: // CASE: reset_every_round_alap_rcp{{$}}
# CHECK:       scf.for{{ }}
# CHECK-NOT:   scf.for{{ }}

# test_a_reset_fills_every_round_of_nested_rolled_loops
for schedule in ["asap", "alap"]:
    program = filled(
        nested, Q[0], Q[1], 12, 12, fill=reset, schedule=schedule, align="start", qudits=[Q[0]]
    )
    case(f"reset_nested_{schedule}", program.mlir())
# CHECK-LABEL: // CASE: reset_nested_asap{{$}}
# CHECK-COUNT-2: scf.for{{ }}
# CHECK-NOT:   scf.for{{ }}
# CHECK-LABEL: // CASE: reset_nested_alap{{$}}
# CHECK-COUNT-2: scf.for{{ }}
# CHECK-NOT:   scf.for{{ }}
