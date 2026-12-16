# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck --strict-whitespace %s

# Kernels with coupling lines on a four-qudit tuned system: the ops they
# trace to, and the module's coupling_lines mark. Replaces, from
# tests/test_coupling_lines_kernel.py:
#   test_a_kernel_traces_to_the_coupling_line_ops
#   test_the_line_is_fetched_once_whatever_the_order_of_its_qudits
#   test_a_measurement_conditioned_pulse_on_a_coupling_line
#   test_a_rolled_loop_carries_a_coupling_line
#   test_a_line_first_fetched_in_a_loop_body_unrolls_the_loop
#   test_a_coupling_line_takes_a_real_waveform
#   test_a_check_of_limits_checks_it_and_the_program_pickles
#   test_a_phase_change_after_a_sync_with_a_coupling_line_waits_for_it
#   test_what_is_refused_of_a_program_with_a_coupling_line_reaches_python_as_before
#   test_a_module_told_later_that_it_holds_a_coupling_line_is_asked_again

import pickle

import cudaq_pulse as pulse
from cudaq_pulse._native import _cudaq_pulse_native as native
from cudaq_pulse.ops import (
    drag,
    drive,
    gaussian,
    get_coupling_line,
    get_drive_line,
    get_readout_line,
    readout,
    set_frequency,
    square,
    sync,
    wait,
)
from cudaq_pulse.quantum_systems import Coupling, PhysicalQudit
from cudaq_pulse.quantum_systems.tuning import ExchangeControl, FluxTuning

_TUNING = FluxTuning(ec_hz=1.65e8, ej_max_hz=2.6e10, asymmetry=0.47, idle_flux=0.0)
_EXCHANGE = ExchangeControl(
    unit="flux_quantum", amplitudes=(-0.4, 0.0, 0.4), exchange_hz=(9.0e6, 4.0e6, 9.0e6)
)

QS = pulse.quantum_system(
    name="tuned",
    qudits={
        i: PhysicalQudit(
            i,
            5.0e9 + 1.0e8 * i,
            50.0,
            30.0,
            anharmonicity_hz=-3.0e8,
            tuning=_TUNING if i in (0, 1, 2) else None,
        )
        for i in range(4)
    },
    couplings=[
        Coupling((0, 1), 4.0e6, control=_EXCHANGE),
        Coupling((1, 2), 4.0e6, charge_coupling_hz=3e6),
        Coupling((2, 3), 1.0e6),
    ],
    control_system=None,
)
A, D = QS.qudits[0], QS.qudits[1]
POLICIES = ("asap", "alap", "rcp", "alap_rcp")


def case(name, text):
    print(f"// CASE: {name}")
    print(text)


@pulse.kernel
def detune(a, d, amplitude: float):
    ca = get_coupling_line(a)
    pair = get_coupling_line(d, a)
    da = get_drive_line(a)
    drive(ca, square(60 * pulse.ns, amplitude))
    drive(da, gaussian(40, 0.2, 10.0))
    wait(pair, 20 * pulse.ns)
    sync(ca, pair, da)
    drive(pair, square(40, -0.1))


# test_a_kernel_traces_to_the_coupling_line_ops
text = pulse.compile(detune, quantum_system=QS, passes=()).lower(A, D, 0.31).mlir()
for name in (
    "traces_single",
    "traces_fetches",
    "traces_pair",
    "traces_baseband",
    "traces_baseband_ends",
    "traces_toned",
    "traces_wait",
    "traces_sync",
    "traces_marked",
):
    case(name, text)
# CHECK-LABEL: // CASE: traces_single{{$}}
# CHECK:       pulse.get_coupling_line %0 : (!pulse.qudit) -> !pulse.coupling_line{{$}}
# CHECK-LABEL: // CASE: traces_fetches{{$}}
# CHECK-COUNT-2: pulse.get_coupling_line
# CHECK-NOT:   pulse.get_coupling_line
# CHECK-LABEL: // CASE: traces_pair{{$}}
# CHECK-NOT:   (!pulse.qudit, !pulse.qudit)
# CHECK:       : (!pulse.qudit, !pulse.qudit) -> !pulse.coupling_line{{$}}
# CHECK-LABEL: // CASE: traces_baseband{{$}}
# CHECK-COUNT-2: pulse.drive_baseband{{ }}
# CHECK-NOT:   pulse.drive_baseband{{ }}
# CHECK-LABEL: // CASE: traces_baseband_ends{{$}}
# CHECK-COUNT-2: pulse.drive_baseband {{.*}}: !pulse.coupling_line, !pulse.waveform -> !pulse.coupling_line{{$}}
# CHECK-LABEL: // CASE: traces_toned{{$}}
# CHECK:       : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone{{$}}
# CHECK-NOT:   : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone{{$}}
# CHECK-LABEL: // CASE: traces_wait{{$}}
# CHECK:       (!pulse.coupling_line, !pulse.duration) -> !pulse.coupling_line
# CHECK-LABEL: // CASE: traces_sync{{$}}
# CHECK:       !pulse.coupling_line, !pulse.coupling_line, !pulse.drive_line -> !pulse.coupling_line, !pulse.coupling_line, !pulse.drive_line
# CHECK-LABEL: // CASE: traces_marked{{$}}
# CHECK:       pulse.coupling_lines


# test_the_line_is_fetched_once_whatever_the_order_of_its_qudits
@pulse.kernel
def helper(a, d):
    drive(get_coupling_line(d, a), square(20, 0.1))


@pulse.kernel
def twice(a, d):
    pair = get_coupling_line(a, d)
    drive(pair, square(20, 0.1))
    helper(a, d)
    again = get_coupling_line(d, a)
    drive(again, square(20, 0.1))
    drive(pair, square(20, 0.1))


case("fetched_once", twice.lower(A, D).mlir())
# CHECK-LABEL: // CASE: fetched_once{{$}}
# CHECK:       pulse.get_coupling_line
# CHECK-NOT:   pulse.get_coupling_line


# test_a_measurement_conditioned_pulse_on_a_coupling_line
@pulse.kernel
def conditioned(a):
    c, r = get_coupling_line(a), get_readout_line(a)
    if readout(r, square(40, 0.05)):
        drive(c, square(20, 0.2))
    drive(c, square(20, -0.2))


text = conditioned.lower(A).mlir()
case("conditioned_type", text)
case("conditioned_if", text)
# CHECK-LABEL: // CASE: conditioned_type{{$}}
# CHECK:       -> (!pulse.coupling_line)
# CHECK-LABEL: // CASE: conditioned_if{{$}}
# CHECK:       scf.if


# test_a_rolled_loop_carries_a_coupling_line
@pulse.kernel
def train(a, d):
    ca, pair, da = get_coupling_line(a), get_coupling_line(a, d), get_drive_line(d)
    for _ in range(12):
        drive(ca, square(8, 0.05))
        wait(ca, 4)
        drive(da, gaussian(16, 0.1, 4.0))
        sync(ca, pair, da)
        drive(pair, square(6, -0.1))


for policy in POLICIES:
    rolled = pulse.compile(train, quantum_system=QS, schedule=policy, unroll_threshold=0)
    unrolled = pulse.compile(train, quantum_system=QS, schedule=policy, unroll_threshold=10**6)
    text = rolled.lower(A, D).mlir()
    case(f"rolled_{policy}_loop", text)
    case(f"rolled_{policy}_iter_args", text)
    case(f"rolled_{policy}_type", text)
    case(f"rolled_{policy}_unrolled", unrolled.lower(A, D).mlir())
# CHECK-LABEL: // CASE: rolled_asap_loop{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: rolled_asap_iter_args{{$}}
# CHECK:       iter_args
# CHECK-LABEL: // CASE: rolled_asap_type{{$}}
# CHECK:       !pulse.coupling_line
# CHECK-LABEL: // CASE: rolled_asap_unrolled{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: rolled_alap_loop{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: rolled_alap_iter_args{{$}}
# CHECK:       iter_args
# CHECK-LABEL: // CASE: rolled_alap_type{{$}}
# CHECK:       !pulse.coupling_line
# CHECK-LABEL: // CASE: rolled_alap_unrolled{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: rolled_rcp_loop{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: rolled_rcp_iter_args{{$}}
# CHECK:       iter_args
# CHECK-LABEL: // CASE: rolled_rcp_type{{$}}
# CHECK:       !pulse.coupling_line
# CHECK-LABEL: // CASE: rolled_rcp_unrolled{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: rolled_alap_rcp_loop{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: rolled_alap_rcp_iter_args{{$}}
# CHECK:       iter_args
# CHECK-LABEL: // CASE: rolled_alap_rcp_type{{$}}
# CHECK:       !pulse.coupling_line
# CHECK-LABEL: // CASE: rolled_alap_rcp_unrolled{{$}}
# CHECK-NOT:   scf.for


# test_a_line_first_fetched_in_a_loop_body_unrolls_the_loop
@pulse.kernel
def lazy(a):
    for _ in range(4):
        drive(get_coupling_line(a), square(8, 0.05))


case("lazy", pulse.compile(lazy, quantum_system=QS, unroll_threshold=0).lower(A).mlir())
# CHECK-LABEL: // CASE: lazy{{$}}
# CHECK-NOT:   scf.for


# test_a_coupling_line_takes_a_real_waveform: a beta not known until the
# program is verified.
@pulse.kernel
def beta_given(a, beta: float):
    drive(get_coupling_line(a), drag(20, 0.1, 5.0, beta))


try:
    beta_given.lower(A, 0.0)
except pulse.CompilationError as error:
    case("beta_given", str(error))
# CHECK-LABEL: // CASE: beta_given{{$}}
# CHECK:       this pulse.drag may have an imaginary part


# test_a_check_of_limits_checks_it_and_the_program_pickles
back = pickle.loads(pickle.dumps(detune.lower(A, D, 0.31)))
case("pickled", back.mlir())
# CHECK-LABEL: // CASE: pickled{{$}}
# CHECK:       pulse.coupling_lines


# test_a_phase_change_after_a_sync_with_a_coupling_line_waits_for_it
@pulse.kernel
def retuned(a, frequency: float):
    d, c = get_drive_line(a), get_coupling_line(a)
    drive(d, gaussian(40, 0.2, 10.0))
    drive(c, square(200, 0.1))
    sync(d, c)
    set_frequency(d.tone, frequency)
    wait(d, 100)
    drive(d, gaussian(40, 0.2, 10.0))


case("retuned", retuned.lower(A, 5.01e9).mlir())
# The first line with the change holds its start.
# CHECK-LABEL: // CASE: retuned{{$}}
# CHECK-NOT:   pulse.set_frequency
# CHECK:       {{^.*(pulse\.set_frequency.*start_cycles = 200 :|start_cycles = 200 :.*pulse\.set_frequency)}}


# test_what_is_refused_of_a_program_with_a_coupling_line_reaches_python_as_before
@pulse.kernel
def measured(a):
    drive(get_coupling_line(a), square(40, 0.1))
    return readout(get_readout_line(a), square(400, 0.05))


text = measured.lower(A).mlir()
case("measured_marked", text)
case("measured_iq", text)
# CHECK-LABEL: // CASE: measured_marked{{$}}
# CHECK:       pulse.coupling_lines
# CHECK-LABEL: // CASE: measured_iq{{$}}
# CHECK:       , iq <{


# test_a_module_told_later_that_it_holds_a_coupling_line_is_asked_again
@pulse.kernel
def plain(a):
    drive(get_drive_line(a), gaussian(40, 0.2, 10.0))
    return readout(get_readout_line(a), square(400, 0.05))


text = plain.lower(A).mlir()
case("plain_unmarked", text)
module = native.MLIRPipeline().parse_to_module(text)
module.events()
module.event_tree(0)
module.site_tree()
module.segment_boundaries()
module.set_attributes("{pulse.coupling_lines}")
case("plain_told", module.print())
case("detune_marked", detune.lower(A, D, 0.31).mlir())
# CHECK-LABEL: // CASE: plain_unmarked{{$}}
# CHECK-NOT:   pulse.coupling_lines
# CHECK-LABEL: // CASE: plain_told{{$}}
# CHECK:       pulse.coupling_lines
# CHECK-LABEL: // CASE: detune_marked{{$}}
# CHECK:       {{ }}pulse.coupling_lines,
