# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck --strict-whitespace %s

# Measured ifs whose arms the trace stops at their joins: nested, in a
# helper traced again inside its own arm, and in a loop traced again. The
# module holds one scf.if for each if traced. Replaces, from
# tests/kernel/test_if_regions.py, the module checks of:
#   test_nested_ifs_take_their_ends_out_in_turn
#   test_a_helper_traced_again_inside_its_own_arm_gets_its_own_list
#   test_a_loop_traced_again_after_its_arms_finds_their_ends_taken_out

import os
import sys
from pathlib import Path

import cudaq_pulse as pulse
from cudaq_pulse.quantum_systems._registry import ENV_VAR, register_quantum_system

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tests._handles import Q, ladder_target  # noqa: E402

# As the suite does, the process quantum system is the ladder of 8192 qudits.
register_quantum_system("ladder", lambda arg: ladder_target(int(arg) if arg else 64))
os.environ[ENV_VAR] = "ladder:8192"
os.environ.setdefault("CUDAQ_PULSE_VERIFY", "1")


def _kernel(src):
    scope = dict(vars(pulse))
    exec(compile(src, "<kernel>", "exec"), scope)
    return pulse.kernel(scope["k"])


_NESTED = """\
def k(a, b):
    da = get_drive_line(a)
    db = get_drive_line(b)
    m = readout(get_readout_line(b), square(40, 0.05))
    n = readout(get_readout_line(b), square(40, 0.05))
    if m:
        drive(da, square(16, 0.1))
        if n:
            drive(db, square({width}, 0.1))
        else:
            wait(db, 8)
        drive(da, square(16, 0.2))
    drive(db, square(16, 0.3))
"""

_HELPER = """\
def h(d, ms, n):
    if ms[n]:
        if n > 0:
            h(d, ms, n - 1)
        drive(d, square(8, 0.1))
    else:
        wait(d, 8)
    drive(d, square(4, 0.2))


def k(a, b):
    da = get_drive_line(a)
    r = get_readout_line(b)
    ms = [readout(r, square(40, 0.05)) for _ in range(3)]
    h(da, ms, 2)
    drive(da, square(16, 0.3))
"""

_LOOP = """\
def k(a, b):
    da = get_drive_line(a)
    db = get_drive_line(b)
    r = get_readout_line(b)
    x = da
    for i in range(6):
        m = readout(r, square(40, 0.05))
        n = readout(r, square(40, 0.05))
        if m:
            if n:
                drive(x, square(8, 0.1))
            wait(da, 8)
        {stmt}
        drive(db, square(8, 0.2))
"""


def case(name, text):
    print(f"// CASE: {name}")
    print(text)


def mlir(src):
    return pulse.compile(_kernel(src)).lower(Q[0], Q[1]).mlir()


case("nested", mlir(_NESTED.format(width=8)))
case("helper", mlir(_HELPER))
case("loop_rolled", mlir(_LOOP.format(stmt="pass")))
case("loop_rebound", mlir(_LOOP.format(stmt="x = db")))

# CHECK-LABEL: // CASE: nested{{$}}
# CHECK-COUNT-2: scf.if
# CHECK-NOT:   scf.if
# CHECK-LABEL: // CASE: helper{{$}}
# CHECK-COUNT-3: scf.if
# CHECK-NOT:   scf.if
# CHECK-LABEL: // CASE: loop_rolled{{$}}
# CHECK-COUNT-2: scf.if
# CHECK-NOT:   scf.if
# CHECK-LABEL: // CASE: loop_rebound{{$}}
# CHECK-COUNT-12: scf.if
# CHECK-NOT:   scf.if
