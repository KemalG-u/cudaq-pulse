# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck --strict-whitespace %s

# Kernels of several loops over one name (drives, calls, readouts, nested
# loops, answers), kept rolled at a threshold of 0 and unrolled at a large
# one. Replaces, from tests/test_unroll_threshold.py:
#   test_every_loop_over_one_name_stays_rolled
#   test_several_rolled_loops_schedule_and_simulate_as_unrolled
#   test_a_loop_variable_keeps_its_python_value_across_rolled_loops

import os
import sys
from pathlib import Path

import cudaq_pulse as pulse
from cudaq_pulse import ControlSystem
from cudaq_pulse.classical import Link
from cudaq_pulse.quantum_systems import Coupling, MicrowaveDrive, PhysicalQudit
from cudaq_pulse.quantum_systems._registry import ENV_VAR, register_quantum_system

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tests._handles import ladder_target  # noqa: E402

# As tests/conftest.py does.
register_quantum_system("ladder", lambda arg: ladder_target(int(arg) if arg else 64))
os.environ[ENV_VAR] = "ladder:8192"
os.environ.setdefault("CUDAQ_PULSE_VERIFY", "1")


def case(name, text):
    print(f"// CASE: {name}")
    print(text)


TARGET = pulse.quantum_system(
    name="unroll-pair",
    qudits={
        i: PhysicalQudit(
            i,
            5.0e9 + 0.2e9 * i,
            0.0,
            0.0,
            anharmonicity_hz=-300e6,
            drive=MicrowaveDrive(amplitude_scale_rad_per_ns=1.0),
        )
        for i in range(2)
    },
    couplings=[Coupling((0, 1), 2e6)],
)
Q = TARGET.qudits

POLICIES = ("asap", "alap", "rcp", "alap_rcp")
MACHINE = ControlSystem(links={"host": Link(fixed_ns=4, slots=4)})


def _first(bits: pulse.Bits) -> pulse.Bits:
    return [bits[0]]


FIRST = pulse.classical(_first, max_latency_ns=100, link=0)


@pulse.kernel
def pulse_pair(q0, q1):
    d0 = get_drive_line(q0)
    d1 = get_drive_line(q1)
    drive(d0, square(6, 0.03))
    sync(d0, d1)
    drive(d1, square(6, 0.03))


def _loops(n1, n2, n3):
    """Kernels of several loops over one name, each rolled when n is large."""

    @pulse.kernel
    def sequential(q0, q1):
        d = get_drive_line(q0)
        for _ in range(n1):
            drive(d, square(4, 0.02))
            wait(d, 2)
        for _ in range(n2):
            drive(d, square(6, 0.02))
            wait(d, 3)
        for _ in range(n3):
            shift_phase(d.tone, 0.3)
            drive(d, square(8, 0.02))

    @pulse.kernel
    def calls(q0, q1):
        for _ in range(n1):
            pulse_pair(q0, q1)
        for _ in range(n2):
            pulse_pair(q1, q0)
        for _ in range(n3):
            pulse_pair(q0, q1)

    @pulse.kernel
    def readouts(q0, q1):
        d = get_drive_line(q0)
        r = get_readout_line(q0)
        for _ in range(n1):
            drive(d, square(4, 0.02))
            sync(d, r)
            readout(r, square(40, 0.05))
            sync(r, d)
        for _ in range(n2):
            drive(d, square(6, 0.02))
            sync(d, r)
            readout(r, square(40, 0.05))
            sync(r, d)
        for _ in range(n3):
            pulse_pair(q0, q1)
            sync(d, r)
            readout(r, square(40, 0.05))
            sync(r, d)

    @pulse.kernel
    def nested(q0, q1):
        d = get_drive_line(q0)
        for _ in range(n1):
            for _ in range(n2):
                drive(d, square(4, 0.02))
            for _ in range(n3):
                drive(d, square(6, 0.02))
            wait(d, 3)
        for _ in range(n2):
            for _ in range(n3):
                drive(d, gaussian(8, 0.05, 2.0))

    @pulse.kernel
    def answers(q0, q1):
        d = get_drive_line(q0)
        r = get_readout_line(q0)
        for _ in range(n1):
            drive(d, square(8, 0.1))
        for _ in range(n2):
            sync(d, r)
            m = readout(r, square(40, 0.05))
            if FIRST.submit([m]).result()[0]:
                drive(d, square(16, 0.1))
        for _ in range(n3):
            sync(d, r)
            m = readout(r, square(40, 0.05))
            if FIRST.submit([m]).result()[0]:
                drive(d, square(16, 0.1))
            else:
                wait(d, 8)

    return {
        "sequential": sequential,
        "calls": calls,
        "readouts": readouts,
        "nested": nested,
        "answers": answers,
    }


NAMES = sorted(["sequential", "calls", "readouts", "nested", "answers"])

for name in NAMES:
    compiled = pulse.compile(_loops(3, 4, 5)[name], unroll_threshold=0, control_system=MACHINE)
    case(f"every_loop_{name}", compiled.lower(Q[0], Q[1]).mlir())

for name in NAMES:
    kernel = _loops(3, 4, 5)[name]
    for policy in POLICIES:
        for threshold, kind in ((0, "rolled"), (10**6, "unrolled")):
            compiled = pulse.compile(
                kernel,
                unroll_threshold=threshold,
                schedule=policy,
                control_system=MACHINE,
                passes=(),
            )
            case(f"several_{name}_{policy}_{kind}", compiled.lower(Q[0], Q[1]).mlir())


def loop_variable(n):
    @pulse.kernel
    def k(q0, q1):
        d = get_drive_line(q0)
        for _ in range(n):
            drive(d, square(4, 0.02))
        for _ in range(0):
            drive(d, square(5, 0.02))
        drive(d, square(4 + _, 0.02))
        for _ in range(n):
            drive(d, square(6, 0.02))
        drive(d, square(4 + _, 0.02))
        _ = get_drive_line(q1)
        drive(_, square(4, 0.02))
        for _ in range(n):
            wait(d, 3)
        drive(d, square(5 + _, 0.02))

    return k


rolled = pulse.compile(loop_variable(30), unroll_threshold=0, passes=()).lower(Q[0], Q[1])
case("loop_variable", rolled.mlir())

# test_every_loop_over_one_name_stays_rolled
# CHECK-LABEL: // CASE: every_loop_answers{{$}}
# CHECK-COUNT-3: scf.for{{ }}
# CHECK-NOT:   scf.for{{ }}
# CHECK-LABEL: // CASE: every_loop_calls{{$}}
# CHECK-COUNT-3: scf.for{{ }}
# CHECK-NOT:   scf.for{{ }}
# CHECK-LABEL: // CASE: every_loop_nested{{$}}
# CHECK-COUNT-5: scf.for{{ }}
# CHECK-NOT:   scf.for{{ }}
# CHECK-LABEL: // CASE: every_loop_readouts{{$}}
# CHECK-COUNT-3: scf.for{{ }}
# CHECK-NOT:   scf.for{{ }}
# CHECK-LABEL: // CASE: every_loop_sequential{{$}}
# CHECK-COUNT-3: scf.for{{ }}
# CHECK-NOT:   scf.for{{ }}

# test_several_rolled_loops_schedule_and_simulate_as_unrolled
# CHECK-LABEL: // CASE: several_answers_asap_rolled{{$}}
# CHECK-COUNT-3: scf.for{{ }}
# CHECK-NOT:   scf.for{{ }}
# CHECK-LABEL: // CASE: several_answers_asap_unrolled{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: several_answers_alap_rolled{{$}}
# CHECK-COUNT-3: scf.for{{ }}
# CHECK-NOT:   scf.for{{ }}
# CHECK-LABEL: // CASE: several_answers_alap_unrolled{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: several_answers_rcp_rolled{{$}}
# CHECK-COUNT-3: scf.for{{ }}
# CHECK-NOT:   scf.for{{ }}
# CHECK-LABEL: // CASE: several_answers_rcp_unrolled{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: several_answers_alap_rcp_rolled{{$}}
# CHECK-COUNT-3: scf.for{{ }}
# CHECK-NOT:   scf.for{{ }}
# CHECK-LABEL: // CASE: several_answers_alap_rcp_unrolled{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: several_calls_asap_rolled{{$}}
# CHECK-COUNT-3: scf.for{{ }}
# CHECK-NOT:   scf.for{{ }}
# CHECK-LABEL: // CASE: several_calls_asap_unrolled{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: several_calls_alap_rolled{{$}}
# CHECK-COUNT-3: scf.for{{ }}
# CHECK-NOT:   scf.for{{ }}
# CHECK-LABEL: // CASE: several_calls_alap_unrolled{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: several_calls_rcp_rolled{{$}}
# CHECK-COUNT-3: scf.for{{ }}
# CHECK-NOT:   scf.for{{ }}
# CHECK-LABEL: // CASE: several_calls_rcp_unrolled{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: several_calls_alap_rcp_rolled{{$}}
# CHECK-COUNT-3: scf.for{{ }}
# CHECK-NOT:   scf.for{{ }}
# CHECK-LABEL: // CASE: several_calls_alap_rcp_unrolled{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: several_nested_asap_rolled{{$}}
# CHECK-COUNT-5: scf.for{{ }}
# CHECK-NOT:   scf.for{{ }}
# CHECK-LABEL: // CASE: several_nested_asap_unrolled{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: several_nested_alap_rolled{{$}}
# CHECK-COUNT-5: scf.for{{ }}
# CHECK-NOT:   scf.for{{ }}
# CHECK-LABEL: // CASE: several_nested_alap_unrolled{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: several_nested_rcp_rolled{{$}}
# CHECK-COUNT-5: scf.for{{ }}
# CHECK-NOT:   scf.for{{ }}
# CHECK-LABEL: // CASE: several_nested_rcp_unrolled{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: several_nested_alap_rcp_rolled{{$}}
# CHECK-COUNT-5: scf.for{{ }}
# CHECK-NOT:   scf.for{{ }}
# CHECK-LABEL: // CASE: several_nested_alap_rcp_unrolled{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: several_readouts_asap_rolled{{$}}
# CHECK-COUNT-3: scf.for{{ }}
# CHECK-NOT:   scf.for{{ }}
# CHECK-LABEL: // CASE: several_readouts_asap_unrolled{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: several_readouts_alap_rolled{{$}}
# CHECK-COUNT-3: scf.for{{ }}
# CHECK-NOT:   scf.for{{ }}
# CHECK-LABEL: // CASE: several_readouts_alap_unrolled{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: several_readouts_rcp_rolled{{$}}
# CHECK-COUNT-3: scf.for{{ }}
# CHECK-NOT:   scf.for{{ }}
# CHECK-LABEL: // CASE: several_readouts_rcp_unrolled{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: several_readouts_alap_rcp_rolled{{$}}
# CHECK-COUNT-3: scf.for{{ }}
# CHECK-NOT:   scf.for{{ }}
# CHECK-LABEL: // CASE: several_readouts_alap_rcp_unrolled{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: several_sequential_asap_rolled{{$}}
# CHECK-COUNT-3: scf.for{{ }}
# CHECK-NOT:   scf.for{{ }}
# CHECK-LABEL: // CASE: several_sequential_asap_unrolled{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: several_sequential_alap_rolled{{$}}
# CHECK-COUNT-3: scf.for{{ }}
# CHECK-NOT:   scf.for{{ }}
# CHECK-LABEL: // CASE: several_sequential_alap_unrolled{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: several_sequential_rcp_rolled{{$}}
# CHECK-COUNT-3: scf.for{{ }}
# CHECK-NOT:   scf.for{{ }}
# CHECK-LABEL: // CASE: several_sequential_rcp_unrolled{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: several_sequential_alap_rcp_rolled{{$}}
# CHECK-COUNT-3: scf.for{{ }}
# CHECK-NOT:   scf.for{{ }}
# CHECK-LABEL: // CASE: several_sequential_alap_rcp_unrolled{{$}}
# CHECK-NOT:   scf.for

# test_a_loop_variable_keeps_its_python_value_across_rolled_loops: the loop
# of no rounds is none.
# CHECK-LABEL: // CASE: loop_variable{{$}}
# CHECK-COUNT-3: scf.for{{ }}
# CHECK-NOT:   scf.for{{ }}
