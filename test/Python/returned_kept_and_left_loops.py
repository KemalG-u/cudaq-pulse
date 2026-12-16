# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck --strict-whitespace %s

# A kept loop whose rounds drive a zero of either sign, and a loop that is
# left, with and without a return. Replaces, from tests/test_returned.py
# (their IR checks):
#   test_zeros_of_two_signs_chosen_in_a_kept_loop_are_refused_by_name_when_returned
#   test_a_program_with_a_loop_that_is_left_holds_no_more_than_its_return

import os

import cudaq_pulse as pulse
from cudaq_pulse.classical import Link
from cudaq_pulse.ops import drive, get_drive_line, get_readout_line, readout, square, sync
from cudaq_pulse.quantum_systems import PhysicalQudit
from cudaq_pulse.quantum_systems._registry import ENV_VAR, register_quantum_system


def ladder_target(n: int) -> pulse.QuantumSystem:
    return pulse.quantum_system(
        name=f"ladder:{n}",
        qudits={
            i: PhysicalQudit(i, 5.0e9 + 1.0e8 * i, 50.0, 30.0, anharmonicity_hz=-300e6)
            for i in range(n)
        },
    )


# The process quantum system of the suite (tests/conftest.py).
register_quantum_system("ladder", lambda arg: ladder_target(int(arg) if arg else 64))
os.environ[ENV_VAR] = "ladder:8192"
os.environ.setdefault("CUDAQ_PULSE_VERIFY", "1")

QS = pulse.quantum_system("transmon_surface17")
Q0 = QS.qudits[0]
CS = pulse.ControlSystem(links={"controller": Link(fixed_ns=4, feedback_ns=8, slots=4)})

_HEAD = """
def k(qudit):
    d, r = get_drive_line(qudit), get_readout_line(qudit)
    drive(d, square(16, 0.2))
    sync(d, r)
    a = readout(r, square(64, 0.05))
    sync(d, r)
    drive(d, square(16, 0.2))
    sync(d, r)
    b = readout(r, square(64, 0.05))
    sync(d, r)
    drive(d, square(16, 0.2))
    sync(d, r)
    c = readout(r, square(64, 0.05))
"""


def _kernel(body):
    scope = dict(vars(pulse.ops)) | {"pulse": pulse, "square": square}
    exec(_HEAD + "    " + body + "\n", scope)
    return scope["k"]


def case(name, text):
    print(f"// CASE: {name}")
    print(text)


body = (
    "v = 1.0\n    for i in range(4):\n        m = readout(r, square(64, 0.05))\n"
    "        if m:\n            v = 0.0\n        else:\n            v = -0.0\n"
    "        drive(d, square(16, v))\n    return v"
)
played = body.replace("\n    return v", "")
case("zeros_played", pulse.compile(pulse.kernel(_kernel(played))).lower(Q0).mlir())


def until_zero(qudit, tries: int):
    d, r = get_drive_line(qudit), get_readout_line(qudit)
    first = readout(r, square(64, 0.05))
    for _ in range(tries):
        drive(d, square(16, 0.2))
        sync(d, r)
        m = readout(r, square(64, 0.05))
        sync(d, r)
        if not m:
            break
    return first


def silent(qudit, tries: int):
    until_zero(qudit, tries)


for kernel in (silent, until_zero):
    compiled = pulse.compile(pulse.kernel(kernel, loop_exit="run_out"), control_system=CS)
    case(f"left_{kernel.__name__}", compiled.lower(Q0, 3).mlir())

# CHECK-LABEL: // CASE: zeros_played{{$}}
# CHECK-NOT:   scf.if

# CHECK-LABEL: // CASE: left_silent{{$}}
# CHECK:       pulse.run_out
# CHECK-LABEL: // CASE: left_until_zero{{$}}
# CHECK:       pulse.run_out
