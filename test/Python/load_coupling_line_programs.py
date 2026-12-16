# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck --strict-whitespace %s

# pulse.load of a function that holds a coupling line (a storage and a
# buffer whose coupling a pump turns): scheduled on load, with calls of a
# gate written out, and with the tone and its following restated. Replaces
# the text checks of, from tests/test_load_coupling_lines.py:
#   test_a_function_scheduled_on_load_is_the_compiled_program
#   test_calls_beside_a_coupling_line_are_written_out_and_delayed
#   test_the_tone_and_its_following_come_from_the_quantum_system

import os
import re

import cudaq_pulse as pulse
from cudaq_pulse import Controller, ControlSystem
from cudaq_pulse.controller import CouplingLine, DriveLine
from cudaq_pulse.ops import (
    drive,
    get_coupling_line,
    get_drive_line,
    get_readout_line,
    readout,
    shift_frequency,
    shift_phase,
    square,
    sync,
)
from cudaq_pulse.quantum_systems import Coupling, OscillatorModel, PhysicalQudit

os.environ.setdefault("CUDAQ_PULSE_VERIFY", "1")

POLICIES = ("asap", "alap", "rcp", "alap_rcp")


def case(name, text):
    print(f"// CASE: {name}")
    print(text)


def _two_photon(a, b):
    return a @ a @ b.conj().T


def _pump(amplitude):
    return 2.0e6 * amplitude


# The control systems: the delays (ns) of the coupling line of qudits 0 and
# 1 and of qudit 0's drive line, the coupling line's own timestep, and
# whether the coupling line is on a second controller.
MACHINES = {
    "undelayed": {},
    "coupling_line_delayed": {"coupling_ns": 1.5},
    "both_delayed": {"coupling_ns": 2.0, "drive_ns": 1.0},
    "own_timestep": {"coupling_ns": 4.0, "steps": 8},
    "two_controllers": {"coupling_ns": 1.0, "drive_ns": 0.5, "two": True},
}


def control_system(
    coupling_ns: float = 0.0, drive_ns: float = 0.0, steps: int | None = None, two: bool = False
) -> ControlSystem:
    own = {"cycles_per_timestep": steps} if steps else {}
    line = CouplingLine((0, 1), delay_ns=coupling_ns, **own)
    if two:
        first = Controller(
            drive_lines=[DriveLine(0, delay_ns=drive_ns)],
            readout_lines=[0],
            feedback_latency_cycles=30,
        )
        second = Controller(
            drive_lines=[1], readout_lines=[1], feedback_latency_cycles=30
        ).with_coupling_lines([line])
        return ControlSystem(controllers=[first, second], reference_clock_ghz=0.1)
    return ControlSystem(
        controllers=[
            Controller(
                drive_lines=[DriveLine(0, delay_ns=drive_ns), 1],
                readout_lines=[0, 1],
                feedback_latency_cycles=30,
            ).with_coupling_lines([line])
        ]
    )


def machines(name: str) -> tuple[ControlSystem, ControlSystem]:
    """The control system *name* and the same one without delays."""
    given = MACHINES[name]
    return control_system(**given), control_system(
        **{key: value for key, value in given.items() if key in ("steps", "two")}
    )


def quantum_system(machine: ControlSystem):
    """A storage and a buffer whose coupling a pump at its tone turns."""
    return pulse.quantum_system(
        name="pumped_pair",
        qudits={
            0: PhysicalQudit(0, 5.0e9, 50.0, 30.0, anharmonicity_hz=None),
            1: PhysicalQudit(1, 8.0e9, 50.0, 30.0, anharmonicity_hz=None),
        },
        couplings=[Coupling((0, 1), 0.0, operator=_two_photon, control=_pump)],
        model=OscillatorModel(levels={0: 4, 1: 3}),
        control_system=machine,
    )


@pulse.kernel
def in_place(a, b):
    # A virtual Z the pump follows, a pump, a pulse at baseband and a pump
    # at a retuned tone.
    c = get_coupling_line(a, b)
    da = get_drive_line(a)
    drive(da, square(16, 0.5))
    sync(c, da)
    shift_phase(da.tone, 0.3)
    drive(c, square(16, 0.4), tone=c.tone)
    sync(c, da)
    drive(c, square(24, 0.2))
    shift_frequency(c.tone, 1.0e5)
    drive(c, square(16, 0.4), tone=c.tone)
    drive(da, square(16, 0.5))


@pulse.kernel
def measured_if(a, b):
    c = get_coupling_line(a, b)
    da = get_drive_line(a)
    r = get_readout_line(a)
    drive(da, square(16, 0.5))
    drive(c, square(16, 0.4), tone=c.tone)
    sync(c, r, da)
    if readout(r, square(100, 0.05)):
        shift_frequency(c.tone, 1.0e5)
        drive(c, square(16, 0.1), tone=c.tone)
    drive(da, square(16, 0.5))


@pulse.kernel
def kept_loop(a, b):
    da = get_drive_line(a)
    c = get_coupling_line(a, b)
    t = c.tone
    for _ in range(3):
        drive(da, square(16, 0.5))
        sync(da, c)
        shift_phase(da.tone, 0.3)
        drive(c, square(40, 1.0), tone=t)
        sync(da, c)


KERNELS = {"in_place": in_place, "measured_if": measured_if, "kept_loop": kept_loop}


def compiled_on(kernel, machine, policy):
    system = quantum_system(machine)
    return pulse.compile(
        kernel, quantum_system=system, control_system=machine, schedule=policy, unroll_threshold=0
    ).lower(*system.qudits)


def module_of(text):
    """*text* as a function of its qudits, and the qudits in argument order."""
    allocated = re.findall(r"(%\w+) = pulse\.qudit_alloc \{qudit = (\d+) : i64\}", text)
    assert allocated
    text = re.sub(r"^ *%\w+ = pulse\.qudit_alloc .*\n", "", text, flags=re.M)
    arguments = ", ".join(f"{name}: !pulse.qudit" for name, _ in allocated)
    assert "func.func @main()" in text
    text = text.replace("func.func @main()", f"func.func @main({arguments})")
    text = re.sub(r" \{frequency_hz = [^}]*\}", "", text)
    return text, [int(index) for _, index in allocated]


def unscheduled(text):
    """*text* without its schedule: no start, duration or period on any
    operation, and its function not marked scheduled."""
    assert "pulse.schedule_state = #pulse.schedule_state<timed>" in text
    text = text.replace("pulse.schedule_state = #pulse.schedule_state<timed>", "")
    text = re.sub(r"attributes \{\s*,?\s*\}", "", text)
    text = re.sub(r"duration_cycles = \d+ : i64, ", "", text)
    text = re.sub(r"period_cycles = array<i64: [^>]*>, ", "", text)
    text = re.sub(r",? ?start_cycles = \d+ : i64", "", text)
    text = text.replace(" <{}>", "")
    assert "start_cycles" not in text and "duration_cycles" not in text
    return text


def as_written(lowered):
    """The module of *lowered* as a function of its qudits, scheduled as it
    is (timed), and the qudits in argument order."""
    text = lowered.mlir().replace("schedule_state<placed>", "schedule_state<timed>")
    text, indices = module_of(text)
    system = quantum_system(control_system())
    return text, [system.qudits[i] for i in indices]


GATE = """
  func.func private @x16(%d: !pulse.drive_line, %t: !pulse.tone)
      -> (!pulse.drive_line, !pulse.tone) attributes {pulse.length_cycles = 16 : i64,
      pulse.schedule_state = #pulse.schedule_state<timed>} {
    %n = arith.constant 16 : i64
    %amp = arith.constant 0.5 : f64
    %zero = arith.constant 0.0 : f64
    %w = pulse.square %n, %amp, %zero : i64, f64, f64 -> !pulse.waveform
    %d1, %t1 = pulse.drive %d, %w, %t <{duration_cycles = 16 : i64, start_cycles = 0 : i64}> :
          !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    return %d1, %t1 : !pulse.drive_line, !pulse.tone
  }
"""

_T = "!pulse.drive_line, !pulse.tone"


def with_calls(text):
    """*text* with each drive on a drive line (a 16-cycle pulse of 0.5) a
    call of a function that holds it, placed where the drive is."""
    text, found = re.subn(
        r"= pulse\.drive (%[\w#]+), %[\w#]+, (%[\w#]+) (<\{[^}]*\}>) : "
        r"!pulse\.drive_line, !pulse\.waveform, !pulse\.tone -> !pulse\.drive_line, !pulse\.tone",
        r"= pulse.call @x16(\1, \2) \3" + f" : ({_T}) -> ({_T})",
        text,
    )
    assert found >= 2
    return text.replace("  func.func @main(", GATE + "  func.func @main(", 1)


# Scheduled on load: a loop only in kept_loop, an if only in measured_if.
for kernel, function in KERNELS.items():
    for policy in POLICIES:
        for machine in MACHINES:
            control, _ = machines(machine)
            text, qudits = as_written(compiled_on(function, control, policy))
            loaded = pulse.load(
                unscheduled(text),
                entry="main",
                qudits=qudits,
                control_system=control,
                schedule=policy,
            )
            case(f"scheduled_{kernel}_{policy}_{machine}", loaded.mlir())
            case(f"scheduled_{kernel}_{policy}_{machine}_not", loaded.mlir())
# CHECK-LABEL: // CASE: scheduled_in_place_asap_undelayed{{$}}
# CHECK-LABEL: // CASE: scheduled_in_place_asap_undelayed_not{{$}}
# CHECK-NOT:   scf.for
# CHECK-NOT:   scf.if
# CHECK-LABEL: // CASE: scheduled_in_place_asap_coupling_line_delayed{{$}}
# CHECK-LABEL: // CASE: scheduled_in_place_asap_coupling_line_delayed_not{{$}}
# CHECK-NOT:   scf.for
# CHECK-NOT:   scf.if
# CHECK-LABEL: // CASE: scheduled_in_place_asap_both_delayed{{$}}
# CHECK-LABEL: // CASE: scheduled_in_place_asap_both_delayed_not{{$}}
# CHECK-NOT:   scf.for
# CHECK-NOT:   scf.if
# CHECK-LABEL: // CASE: scheduled_in_place_asap_own_timestep{{$}}
# CHECK-LABEL: // CASE: scheduled_in_place_asap_own_timestep_not{{$}}
# CHECK-NOT:   scf.for
# CHECK-NOT:   scf.if
# CHECK-LABEL: // CASE: scheduled_in_place_asap_two_controllers{{$}}
# CHECK-LABEL: // CASE: scheduled_in_place_asap_two_controllers_not{{$}}
# CHECK-NOT:   scf.for
# CHECK-NOT:   scf.if
# CHECK-LABEL: // CASE: scheduled_in_place_alap_undelayed{{$}}
# CHECK-LABEL: // CASE: scheduled_in_place_alap_undelayed_not{{$}}
# CHECK-NOT:   scf.for
# CHECK-NOT:   scf.if
# CHECK-LABEL: // CASE: scheduled_in_place_alap_coupling_line_delayed{{$}}
# CHECK-LABEL: // CASE: scheduled_in_place_alap_coupling_line_delayed_not{{$}}
# CHECK-NOT:   scf.for
# CHECK-NOT:   scf.if
# CHECK-LABEL: // CASE: scheduled_in_place_alap_both_delayed{{$}}
# CHECK-LABEL: // CASE: scheduled_in_place_alap_both_delayed_not{{$}}
# CHECK-NOT:   scf.for
# CHECK-NOT:   scf.if
# CHECK-LABEL: // CASE: scheduled_in_place_alap_own_timestep{{$}}
# CHECK-LABEL: // CASE: scheduled_in_place_alap_own_timestep_not{{$}}
# CHECK-NOT:   scf.for
# CHECK-NOT:   scf.if
# CHECK-LABEL: // CASE: scheduled_in_place_alap_two_controllers{{$}}
# CHECK-LABEL: // CASE: scheduled_in_place_alap_two_controllers_not{{$}}
# CHECK-NOT:   scf.for
# CHECK-NOT:   scf.if
# CHECK-LABEL: // CASE: scheduled_in_place_rcp_undelayed{{$}}
# CHECK-LABEL: // CASE: scheduled_in_place_rcp_undelayed_not{{$}}
# CHECK-NOT:   scf.for
# CHECK-NOT:   scf.if
# CHECK-LABEL: // CASE: scheduled_in_place_rcp_coupling_line_delayed{{$}}
# CHECK-LABEL: // CASE: scheduled_in_place_rcp_coupling_line_delayed_not{{$}}
# CHECK-NOT:   scf.for
# CHECK-NOT:   scf.if
# CHECK-LABEL: // CASE: scheduled_in_place_rcp_both_delayed{{$}}
# CHECK-LABEL: // CASE: scheduled_in_place_rcp_both_delayed_not{{$}}
# CHECK-NOT:   scf.for
# CHECK-NOT:   scf.if
# CHECK-LABEL: // CASE: scheduled_in_place_rcp_own_timestep{{$}}
# CHECK-LABEL: // CASE: scheduled_in_place_rcp_own_timestep_not{{$}}
# CHECK-NOT:   scf.for
# CHECK-NOT:   scf.if
# CHECK-LABEL: // CASE: scheduled_in_place_rcp_two_controllers{{$}}
# CHECK-LABEL: // CASE: scheduled_in_place_rcp_two_controllers_not{{$}}
# CHECK-NOT:   scf.for
# CHECK-NOT:   scf.if
# CHECK-LABEL: // CASE: scheduled_in_place_alap_rcp_undelayed{{$}}
# CHECK-LABEL: // CASE: scheduled_in_place_alap_rcp_undelayed_not{{$}}
# CHECK-NOT:   scf.for
# CHECK-NOT:   scf.if
# CHECK-LABEL: // CASE: scheduled_in_place_alap_rcp_coupling_line_delayed{{$}}
# CHECK-LABEL: // CASE: scheduled_in_place_alap_rcp_coupling_line_delayed_not{{$}}
# CHECK-NOT:   scf.for
# CHECK-NOT:   scf.if
# CHECK-LABEL: // CASE: scheduled_in_place_alap_rcp_both_delayed{{$}}
# CHECK-LABEL: // CASE: scheduled_in_place_alap_rcp_both_delayed_not{{$}}
# CHECK-NOT:   scf.for
# CHECK-NOT:   scf.if
# CHECK-LABEL: // CASE: scheduled_in_place_alap_rcp_own_timestep{{$}}
# CHECK-LABEL: // CASE: scheduled_in_place_alap_rcp_own_timestep_not{{$}}
# CHECK-NOT:   scf.for
# CHECK-NOT:   scf.if
# CHECK-LABEL: // CASE: scheduled_in_place_alap_rcp_two_controllers{{$}}
# CHECK-LABEL: // CASE: scheduled_in_place_alap_rcp_two_controllers_not{{$}}
# CHECK-NOT:   scf.for
# CHECK-NOT:   scf.if
# CHECK-LABEL: // CASE: scheduled_measured_if_asap_undelayed{{$}}
# CHECK:       scf.if
# CHECK-LABEL: // CASE: scheduled_measured_if_asap_undelayed_not{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: scheduled_measured_if_asap_coupling_line_delayed{{$}}
# CHECK:       scf.if
# CHECK-LABEL: // CASE: scheduled_measured_if_asap_coupling_line_delayed_not{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: scheduled_measured_if_asap_both_delayed{{$}}
# CHECK:       scf.if
# CHECK-LABEL: // CASE: scheduled_measured_if_asap_both_delayed_not{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: scheduled_measured_if_asap_own_timestep{{$}}
# CHECK:       scf.if
# CHECK-LABEL: // CASE: scheduled_measured_if_asap_own_timestep_not{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: scheduled_measured_if_asap_two_controllers{{$}}
# CHECK:       scf.if
# CHECK-LABEL: // CASE: scheduled_measured_if_asap_two_controllers_not{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: scheduled_measured_if_alap_undelayed{{$}}
# CHECK:       scf.if
# CHECK-LABEL: // CASE: scheduled_measured_if_alap_undelayed_not{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: scheduled_measured_if_alap_coupling_line_delayed{{$}}
# CHECK:       scf.if
# CHECK-LABEL: // CASE: scheduled_measured_if_alap_coupling_line_delayed_not{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: scheduled_measured_if_alap_both_delayed{{$}}
# CHECK:       scf.if
# CHECK-LABEL: // CASE: scheduled_measured_if_alap_both_delayed_not{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: scheduled_measured_if_alap_own_timestep{{$}}
# CHECK:       scf.if
# CHECK-LABEL: // CASE: scheduled_measured_if_alap_own_timestep_not{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: scheduled_measured_if_alap_two_controllers{{$}}
# CHECK:       scf.if
# CHECK-LABEL: // CASE: scheduled_measured_if_alap_two_controllers_not{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: scheduled_measured_if_rcp_undelayed{{$}}
# CHECK:       scf.if
# CHECK-LABEL: // CASE: scheduled_measured_if_rcp_undelayed_not{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: scheduled_measured_if_rcp_coupling_line_delayed{{$}}
# CHECK:       scf.if
# CHECK-LABEL: // CASE: scheduled_measured_if_rcp_coupling_line_delayed_not{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: scheduled_measured_if_rcp_both_delayed{{$}}
# CHECK:       scf.if
# CHECK-LABEL: // CASE: scheduled_measured_if_rcp_both_delayed_not{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: scheduled_measured_if_rcp_own_timestep{{$}}
# CHECK:       scf.if
# CHECK-LABEL: // CASE: scheduled_measured_if_rcp_own_timestep_not{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: scheduled_measured_if_rcp_two_controllers{{$}}
# CHECK:       scf.if
# CHECK-LABEL: // CASE: scheduled_measured_if_rcp_two_controllers_not{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: scheduled_measured_if_alap_rcp_undelayed{{$}}
# CHECK:       scf.if
# CHECK-LABEL: // CASE: scheduled_measured_if_alap_rcp_undelayed_not{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: scheduled_measured_if_alap_rcp_coupling_line_delayed{{$}}
# CHECK:       scf.if
# CHECK-LABEL: // CASE: scheduled_measured_if_alap_rcp_coupling_line_delayed_not{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: scheduled_measured_if_alap_rcp_both_delayed{{$}}
# CHECK:       scf.if
# CHECK-LABEL: // CASE: scheduled_measured_if_alap_rcp_both_delayed_not{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: scheduled_measured_if_alap_rcp_own_timestep{{$}}
# CHECK:       scf.if
# CHECK-LABEL: // CASE: scheduled_measured_if_alap_rcp_own_timestep_not{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: scheduled_measured_if_alap_rcp_two_controllers{{$}}
# CHECK:       scf.if
# CHECK-LABEL: // CASE: scheduled_measured_if_alap_rcp_two_controllers_not{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: scheduled_kept_loop_asap_undelayed{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: scheduled_kept_loop_asap_undelayed_not{{$}}
# CHECK-NOT:   scf.if
# CHECK-LABEL: // CASE: scheduled_kept_loop_asap_coupling_line_delayed{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: scheduled_kept_loop_asap_coupling_line_delayed_not{{$}}
# CHECK-NOT:   scf.if
# CHECK-LABEL: // CASE: scheduled_kept_loop_asap_both_delayed{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: scheduled_kept_loop_asap_both_delayed_not{{$}}
# CHECK-NOT:   scf.if
# CHECK-LABEL: // CASE: scheduled_kept_loop_asap_own_timestep{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: scheduled_kept_loop_asap_own_timestep_not{{$}}
# CHECK-NOT:   scf.if
# CHECK-LABEL: // CASE: scheduled_kept_loop_asap_two_controllers{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: scheduled_kept_loop_asap_two_controllers_not{{$}}
# CHECK-NOT:   scf.if
# CHECK-LABEL: // CASE: scheduled_kept_loop_alap_undelayed{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: scheduled_kept_loop_alap_undelayed_not{{$}}
# CHECK-NOT:   scf.if
# CHECK-LABEL: // CASE: scheduled_kept_loop_alap_coupling_line_delayed{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: scheduled_kept_loop_alap_coupling_line_delayed_not{{$}}
# CHECK-NOT:   scf.if
# CHECK-LABEL: // CASE: scheduled_kept_loop_alap_both_delayed{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: scheduled_kept_loop_alap_both_delayed_not{{$}}
# CHECK-NOT:   scf.if
# CHECK-LABEL: // CASE: scheduled_kept_loop_alap_own_timestep{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: scheduled_kept_loop_alap_own_timestep_not{{$}}
# CHECK-NOT:   scf.if
# CHECK-LABEL: // CASE: scheduled_kept_loop_alap_two_controllers{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: scheduled_kept_loop_alap_two_controllers_not{{$}}
# CHECK-NOT:   scf.if
# CHECK-LABEL: // CASE: scheduled_kept_loop_rcp_undelayed{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: scheduled_kept_loop_rcp_undelayed_not{{$}}
# CHECK-NOT:   scf.if
# CHECK-LABEL: // CASE: scheduled_kept_loop_rcp_coupling_line_delayed{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: scheduled_kept_loop_rcp_coupling_line_delayed_not{{$}}
# CHECK-NOT:   scf.if
# CHECK-LABEL: // CASE: scheduled_kept_loop_rcp_both_delayed{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: scheduled_kept_loop_rcp_both_delayed_not{{$}}
# CHECK-NOT:   scf.if
# CHECK-LABEL: // CASE: scheduled_kept_loop_rcp_own_timestep{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: scheduled_kept_loop_rcp_own_timestep_not{{$}}
# CHECK-NOT:   scf.if
# CHECK-LABEL: // CASE: scheduled_kept_loop_rcp_two_controllers{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: scheduled_kept_loop_rcp_two_controllers_not{{$}}
# CHECK-NOT:   scf.if
# CHECK-LABEL: // CASE: scheduled_kept_loop_alap_rcp_undelayed{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: scheduled_kept_loop_alap_rcp_undelayed_not{{$}}
# CHECK-NOT:   scf.if
# CHECK-LABEL: // CASE: scheduled_kept_loop_alap_rcp_coupling_line_delayed{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: scheduled_kept_loop_alap_rcp_coupling_line_delayed_not{{$}}
# CHECK-NOT:   scf.if
# CHECK-LABEL: // CASE: scheduled_kept_loop_alap_rcp_both_delayed{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: scheduled_kept_loop_alap_rcp_both_delayed_not{{$}}
# CHECK-NOT:   scf.if
# CHECK-LABEL: // CASE: scheduled_kept_loop_alap_rcp_own_timestep{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: scheduled_kept_loop_alap_rcp_own_timestep_not{{$}}
# CHECK-NOT:   scf.if
# CHECK-LABEL: // CASE: scheduled_kept_loop_alap_rcp_two_controllers{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: scheduled_kept_loop_alap_rcp_two_controllers_not{{$}}
# CHECK-NOT:   scf.if

# Placed calls of a gate beside the pumps are written out.
for policy in POLICIES:
    for machine in MACHINES:
        control, undelayed = machines(machine)
        text, qudits = as_written(compiled_on(in_place, undelayed, policy))
        loaded = pulse.load(with_calls(text), entry="main", qudits=qudits, control_system=control)
        case(f"calls_{policy}_{machine}", loaded.mlir())
# CHECK-LABEL: // CASE: calls_asap_undelayed{{$}}
# CHECK-NOT:   pulse.call
# CHECK-LABEL: // CASE: calls_asap_coupling_line_delayed{{$}}
# CHECK-NOT:   pulse.call
# CHECK-LABEL: // CASE: calls_asap_both_delayed{{$}}
# CHECK-NOT:   pulse.call
# CHECK-LABEL: // CASE: calls_asap_own_timestep{{$}}
# CHECK-NOT:   pulse.call
# CHECK-LABEL: // CASE: calls_asap_two_controllers{{$}}
# CHECK-NOT:   pulse.call
# CHECK-LABEL: // CASE: calls_alap_undelayed{{$}}
# CHECK-NOT:   pulse.call
# CHECK-LABEL: // CASE: calls_alap_coupling_line_delayed{{$}}
# CHECK-NOT:   pulse.call
# CHECK-LABEL: // CASE: calls_alap_both_delayed{{$}}
# CHECK-NOT:   pulse.call
# CHECK-LABEL: // CASE: calls_alap_own_timestep{{$}}
# CHECK-NOT:   pulse.call
# CHECK-LABEL: // CASE: calls_alap_two_controllers{{$}}
# CHECK-NOT:   pulse.call
# CHECK-LABEL: // CASE: calls_rcp_undelayed{{$}}
# CHECK-NOT:   pulse.call
# CHECK-LABEL: // CASE: calls_rcp_coupling_line_delayed{{$}}
# CHECK-NOT:   pulse.call
# CHECK-LABEL: // CASE: calls_rcp_both_delayed{{$}}
# CHECK-NOT:   pulse.call
# CHECK-LABEL: // CASE: calls_rcp_own_timestep{{$}}
# CHECK-NOT:   pulse.call
# CHECK-LABEL: // CASE: calls_rcp_two_controllers{{$}}
# CHECK-NOT:   pulse.call
# CHECK-LABEL: // CASE: calls_alap_rcp_undelayed{{$}}
# CHECK-NOT:   pulse.call
# CHECK-LABEL: // CASE: calls_alap_rcp_coupling_line_delayed{{$}}
# CHECK-NOT:   pulse.call
# CHECK-LABEL: // CASE: calls_alap_rcp_both_delayed{{$}}
# CHECK-NOT:   pulse.call
# CHECK-LABEL: // CASE: calls_alap_rcp_own_timestep{{$}}
# CHECK-NOT:   pulse.call
# CHECK-LABEL: // CASE: calls_alap_rcp_two_controllers{{$}}
# CHECK-NOT:   pulse.call

# The tone and its following as written, and as loaded from a module that
# states others: the quantum system gives them.
control, _ = machines("undelayed")
text, qudits = as_written(compiled_on(in_place, control, "asap"))
case("tone_written", text)
stated = text.replace("arith.constant 2.000000e+09 : f64", "arith.constant 3.0e+09 : f64")
stated = stated.replace("array<i64: 0, 2, 1, -1>", "array<i64: 1, 1, 0, 1>")
stated = stated.replace(" {pulse.followed}", "")
loaded = pulse.load(stated, entry="main", qudits=qudits, control_system=control)
case("tone_loaded", loaded.mlir())
# CHECK-LABEL: // CASE: tone_written{{$}}
# CHECK-DAG:   pulse.coupling_tone = array<i64: 0, 2, 1, -1>
# CHECK-DAG:   {pulse.followed}
# CHECK-LABEL: // CASE: tone_loaded{{$}}
# CHECK-DAG:   pulse.coupling_tone = array<i64: 0, 2, 1, -1>
# CHECK-DAG:   {pulse.followed}
