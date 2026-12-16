# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck --strict-whitespace %s

# A kernel on a controller of 0.5 GHz, whose grid is 4 program cycles, under
# each schedule: the module lists the controller's grid. Replaces, from
# tests/test_clocks.py (its IR check):
#   test_every_operation_starts_and_ends_on_its_controllers_grid

import os
import sys
from pathlib import Path

import cudaq_pulse as pulse
from cudaq_pulse import Controller, ControlSystem
from cudaq_pulse.quantum_systems._registry import ENV_VAR, register_quantum_system

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tests._handles import Q, ladder_target  # noqa: E402

# The process quantum system of the suite (tests/conftest.py).
register_quantum_system("ladder", lambda arg: ladder_target(int(arg) if arg else 64))
os.environ[ENV_VAR] = "ladder:8192"
os.environ.setdefault("CUDAQ_PULSE_VERIFY", "1")

SCHEDULES = ("asap", "alap", "rcp", "alap_rcp")


def _machine(clock_ghz: float, **kwargs):
    return ControlSystem(controllers=[Controller(clock_ghz=clock_ghz)], **kwargs)


@pulse.kernel(unroll_threshold=0)
def mixed(a, b):
    da = get_drive_line(a)
    db = get_drive_line(b)
    ra = get_readout_line(a)
    drive(da, gaussian(40, 0.1, 10.0))
    wait(db, 8)
    drive(db, square(pulse.round_duration(db, 15), 0.1))
    sync(da, db, ra)
    drive(da, gaussian(40, 0.1, 10.0))
    readout(ra, square(pulse.round_duration(ra, 99), 0.05))
    for _ in range(4):
        drive(db, square(12, 0.1))


for schedule in SCHEDULES:
    lowered = pulse.compile(mixed, schedule=schedule, control_system=_machine(0.5)).lower(
        Q[0], Q[1]
    )
    print(f"// CASE: grid_{schedule}")
    print(lowered.mlir())

# CHECK-LABEL: // CASE: grid_asap{{$}}
# CHECK:       controllers = [#pulse.controller<grid_cycles = 4>]
# CHECK-LABEL: // CASE: grid_alap{{$}}
# CHECK:       controllers = [#pulse.controller<grid_cycles = 4>]
# CHECK-LABEL: // CASE: grid_rcp{{$}}
# CHECK:       controllers = [#pulse.controller<grid_cycles = 4>]
# CHECK-LABEL: // CASE: grid_alap_rcp{{$}}
# CHECK:       controllers = [#pulse.controller<grid_cycles = 4>]
