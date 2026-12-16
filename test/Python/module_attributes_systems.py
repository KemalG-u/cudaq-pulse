# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck --strict-whitespace %s

# The module attributes a compiled kernel carries: its control system, its
# quantum system and each function's schedule state. Replaces, from
# tests/test_module_attributes.py:
#   test_a_program_without_a_controller_gives_only_its_clock
#   test_a_budget_is_the_controllers
#   test_scheduling_marks_the_function_timed_or_placed
#   test_a_change_of_delays_alone_gives_the_new_lines
#   test_a_system_of_several_controllers_lists_each_line_and_controller
#   test_each_controller_carries_the_facts_it_was_given
#   test_a_control_system_of_several_controllers_parses_back_as_it_printed (its text checks)
#   test_a_compiled_module_gives_the_frequencies_it_is_compiled_for
#   test_simulate_writes_the_simulated_systems_own_frequencies
# As the suite does, the process quantum system is the ladder of 8192 qudits.

import os
import sys
from pathlib import Path

import cudaq_pulse as pulse
from cudaq_pulse.controller import DriveLine, ReadoutLine
from cudaq_pulse.quantum_systems import PhysicalQudit
from cudaq_pulse.quantum_systems._registry import ENV_VAR, register_quantum_system

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tests._handles import Q, ladder_target  # noqa: E402

register_quantum_system("ladder", lambda arg: ladder_target(int(arg) if arg else 64))
os.environ[ENV_VAR] = "ladder:8192"
os.environ.setdefault("CUDAQ_PULSE_VERIFY", "1")


def case(name, text):
    print(f"// CASE: {name}")
    print(text)


@pulse.kernel
def _one_pulse(q):
    drive(get_drive_line(q), square(40, 0.1))


@pulse.kernel
def _two_lines(q, r):
    d = get_drive_line(q)
    e = get_drive_line(r)
    drive(d, square(8, 0.1))
    drive(e, square(8, 0.1))
    sync(d, e)
    drive(d, square(8, 0.1))


@pulse.kernel(max_duration_cycles=100)
def _budgeted(q):
    drive(get_drive_line(q), square(40, 0.1))


def _delayed(delays):
    box = pulse.Controller(
        drive_lines=[DriveLine(q, delay_ns=delays.get(("drive", q), 0.0)) for q in range(2)],
        readout_lines=[ReadoutLine(q) for q in range(2)],
    )
    return pulse.ControlSystem(controllers=[box])


case("no_controller", pulse.compile(_one_pulse).lower(Q[0]).mlir())
# CHECK-LABEL: // CASE: no_controller{{$}}
# CHECK-NOT:   pulse.control_system =
# CHECK:       pulse.control_system = #pulse.control_system<clock_period_fs = 500000>

case("budget", pulse.compile(_budgeted).lower(Q[0]).mlir())
# CHECK-LABEL: // CASE: budget{{$}}
# CHECK:       controllers = [#pulse.controller<max_duration_cycles = 100>]

case("timed", pulse.compile(_two_lines, schedule="asap").lower(Q[0], Q[1]).mlir())
# CHECK-LABEL: // CASE: timed{{$}}
# CHECK:       attributes {pulse.schedule_state = #pulse.schedule_state<timed>}

delayed = pulse.compile(_two_lines, schedule="asap", control_system=_delayed({("drive", 0): 1.5}))
case("placed", delayed.lower(Q[0], Q[1]).mlir())
# CHECK-LABEL: // CASE: placed{{$}}
# CHECK-DAG:   attributes {pulse.schedule_state = #pulse.schedule_state<placed>}
# CHECK-DAG:   lines = [#pulse.line<drive, qudits = [0], delay_cycles = 3>]

first = pulse.compile(_two_lines, schedule="asap", control_system=_delayed({("drive", 0): 1.5}))
first.lower(Q[0], Q[1])
later = pulse.compile(_two_lines, schedule="asap", control_system=_delayed({("drive", 1): 2.0}))
case("new_delays", later.lower(Q[0], Q[1]).mlir())
# CHECK-LABEL: // CASE: new_delays{{$}}
# CHECK-DAG:   lines = [#pulse.line<drive, qudits = [1], delay_cycles = 4>]
# CHECK-DAG:   #pulse.schedule_state<placed>

near = pulse.Controller(drive_lines=[0], readout_lines=[0])
far = pulse.Controller(drive_lines=[1], readout_lines=[1], blocks_on_calls=True)
machine = pulse.ControlSystem(controllers=[near, far])
case("several", pulse.compile(_two_lines, control_system=machine).lower(Q[0], Q[1]).mlir())
# The attribute's value starts so (and, its brackets closed, ends there).
# CHECK-LABEL: // CASE: several{{$}}
# CHECK-NOT:   pulse.control_system =
# CHECK:       pulse.control_system = #pulse.control_system<clock_period_fs = 500000, lines = [#pulse.line<drive, qudits = [0]>, #pulse.line<drive, qudits = [1], controller = 1>, #pulse.line<readout, qudits = [0]>, #pulse.line<readout, qudits = [1], controller = 1>], controllers = [#pulse.controller<start_uncertainty_cycles = 1>, #pulse.controller<start_uncertainty_cycles = 1, blocks_on_calls>]>

a = pulse.Controller(
    drive_lines=[0], readout_lines=[0], feedback_latency_cycles=6, peer_latency_cycles={1: 10}
)
b = pulse.Controller(
    drive_lines=[1], readout_lines=[1], peer_latency_cycles=4, blocks_on_calls=True
)
c = pulse.Controller(drive_lines=[2], readout_lines=[2], clock_skew_cycles=2)
machine = pulse.ControlSystem(controllers=[a, b, c])
case("facts", pulse.compile(_two_lines, control_system=machine).lower(Q[0], Q[1]).mlir())
# The attribute's value ends so.
# CHECK-LABEL: // CASE: facts{{$}}
# CHECK-NOT:   pulse.control_system =
# CHECK:       pulse.control_system = #pulse.control_system<{{.*}}controllers = [#pulse.controller<feedback_latency_cycles = 6, peer_latency_cycles = {1 = 10}, start_uncertainty_cycles = 1>, #pulse.controller<peer_latency_cycles = 4, start_uncertainty_cycles = 1, blocks_on_calls>, #pulse.controller<start_uncertainty_cycles = 3>]>

shared = pulse.ControlSystem(controllers=[a, b], reference_clock_ghz=1.0)
case("facts_shared", pulse.compile(_two_lines, control_system=shared).lower(Q[0], Q[1]).mlir())
# CHECK-LABEL: // CASE: facts_shared{{$}}
# CHECK-NOT:   pulse.control_system =
# CHECK:       pulse.control_system = #pulse.control_system<{{.*}}controllers = [#pulse.controller<feedback_latency_cycles = 6, peer_latency_cycles = {1 = 10}>, #pulse.controller<peer_latency_cycles = 4, blocks_on_calls>]>

a = pulse.Controller(
    drive_lines=[0],
    readout_lines=[0],
    clock_ghz=1.0,
    feedback_latency_cycles=7,
    peer_latency_cycles={1: 3, 2: 0},
    clock_skew_cycles=2,
)
b = pulse.Controller(drive_lines=[1], readout_lines=[1], peer_latency_cycles=5)
c = pulse.Controller(
    drive_lines=[2],
    readout_lines=[2],
    clock_ghz=1.2,
    feedback_latency_cycles=9,
    peer_latency_cycles={0: 4},
)
for reference, label in ((None, "none"), (0.2, "shared")):
    machine = pulse.ControlSystem(controllers=[a, b, c], reference_clock_ghz=reference)
    text = pulse.compile(_two_lines, control_system=machine).lower(Q[0], Q[1]).mlir()
    case(f"mixed_{label}_first", text)
    case(f"mixed_{label}_third", text)
# Each controller's text is in the attribute's value.
# CHECK-LABEL: // CASE: mixed_none_first{{$}}
# CHECK-NOT:   pulse.control_system =
# CHECK:       pulse.control_system = #pulse.control_system<{{.*}}#pulse.controller<grid_cycles = 2, clock_ratio = 1/2, feedback_latency_cycles = 7, peer_latency_cycles = {1 = 3, 2 = 0}, start_uncertainty_cycles = 3>
# CHECK-LABEL: // CASE: mixed_none_third{{$}}
# CHECK-NOT:   pulse.control_system =
# CHECK:       pulse.control_system = #pulse.control_system<{{.*}}#pulse.controller<grid_cycles = 5, clock_ratio = 3/5, feedback_latency_cycles = 9, peer_latency_cycles = {0 = 4}, start_uncertainty_cycles = 1>
# CHECK-LABEL: // CASE: mixed_shared_first{{$}}
# CHECK-NOT:   pulse.control_system =
# CHECK:       pulse.control_system = #pulse.control_system<{{.*}}#pulse.controller<grid_cycles = 2, clock_ratio = 1/2, feedback_latency_cycles = 7, peer_latency_cycles = {1 = 3, 2 = 0}, start_uncertainty_cycles = 2>
# CHECK-LABEL: // CASE: mixed_shared_third{{$}}
# CHECK-NOT:   pulse.control_system =
# CHECK:       pulse.control_system = #pulse.control_system<{{.*}}#pulse.controller<grid_cycles = 5, clock_ratio = 3/5, feedback_latency_cycles = 9, peer_latency_cycles = {0 = 4}>

qs = ladder_target(2)
case("frequencies", pulse.compile(_one_pulse, quantum_system=qs).lower(qs.qudits[1]).mlir())
# CHECK-LABEL: // CASE: frequencies{{$}}
# CHECK-NOT:   pulse.quantum_system =
# CHECK:       pulse.quantum_system = #pulse.quantum_system<qudit_frequency_hz = [5.000000e+09, 5.100000e+09]>

compiled_for = ladder_target(1)
detuned = pulse.quantum_system(
    name="detuned", qudits={0: PhysicalQudit(0, 5.001e9, 50.0, 30.0, anharmonicity_hz=-300e6)}
)
lowered = pulse.compile(_one_pulse, quantum_system=compiled_for).lower(compiled_for.qudits[0])
pulse.simulate(lowered, dt_ns=0.125, quantum_system=detuned)
for label in ("start", "levels", "t1", "tone"):
    case(f"simulated_{label}", lowered.mlir())
# CHECK-LABEL: // CASE: simulated_start{{$}}
# CHECK-NOT:   pulse.quantum_system =
# CHECK:       pulse.quantum_system = #pulse.quantum_system<qudit_frequency_hz = [5.001000e+09],{{ }}
# CHECK-LABEL: // CASE: simulated_levels{{$}}
# CHECK-NOT:   pulse.quantum_system =
# CHECK:       pulse.quantum_system = #pulse.quantum_system<{{.*}}level_counts = [3]
# CHECK-LABEL: // CASE: simulated_t1{{$}}
# CHECK-NOT:   pulse.quantum_system =
# CHECK:       pulse.quantum_system = #pulse.quantum_system<{{.*}}t1_ns = [5.000000e+04]
# The program keeps the tone it was compiled with.
# CHECK-LABEL: // CASE: simulated_tone{{$}}
# CHECK:       frequency_hz = 5.000000e+09 : f64
