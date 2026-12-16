# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck %s

# The bytecode capture backend traces a waveform or a tone op into its op of
# the Python IR, with its operands and attributes. Replaces
# TestWaveforms::test_gaussian_square, TestWaveforms::test_tanh_ramp,
# TestToneOps::test_set_phase and TestToneOps::test_set_frequency of
# tests/kernel/test_bytecode_bridge.py.

import cudaq_pulse as pulse
from cudaq_pulse.kernel.bytecode_bridge import compile_kernel_bytecode
from cudaq_pulse.ops import (
    drive,
    gaussian,
    gaussian_square,
    get_drive_line,
    set_frequency,
    set_phase,
    tanh_ramp,
)
from cudaq_pulse.quantum_systems import PhysicalQudit

qpu = pulse.quantum_system(
    name="ladder",
    qudits={0: PhysicalQudit(0, 5.0e9, 50.0, 30.0, anharmonicity_hz=-300e6)},
)


def dump(fn):
    """The traced ops, one a line: results, kind, operands, attributes."""
    ir = compile_kernel_bytecode(fn)(qpu.qudits[0])
    print(f"// CASE: {fn.__name__}")
    for op in ir.ops:
        results = ", ".join(f"%{r.vid}:{r.vtype}" for r in op.results)
        operands = ", ".join(f"%{o.vid}" for o in op.operands)
        attrs = ", ".join(f"{k}: {op.attrs[k]!r}" for k in sorted(op.attrs))
        print(f"{results} = {op.kind}({operands}) {{{attrs}}}".lstrip())


def gaussian_square_op(q0):
    d0 = get_drive_line(q0)
    wf = gaussian_square(200, 0.3, 10.0, 150)
    drive(d0, wf)


def tanh_ramp_op(q0):
    d0 = get_drive_line(q0)
    wf = tanh_ramp(50, 0.4, 5.0)
    drive(d0, wf)


def set_phase_op(q0):
    d0 = get_drive_line(q0)
    set_phase(d0.tone, 0.0)
    wf = gaussian(40, 0.3, 10.0)
    drive(d0, wf)


def set_frequency_op(q0):
    d0 = get_drive_line(q0)
    set_frequency(d0.tone, 5.1e9)
    wf = gaussian(40, 0.3, 10.0)
    drive(d0, wf)


for fn in (gaussian_square_op, tanh_ramp_op, set_phase_op, set_frequency_op):
    dump(fn)

# CHECK-LABEL: // CASE: gaussian_square_op
# CHECK:       [[WF:%[0-9]+]]:waveform = pulse.gaussian_square() {amplitude: 0.3, duration: 200, sigma: 10.0, width: 150{{(\.0)?}}}
# CHECK:       pulse.drive(%{{[0-9]+}}, [[WF]], %{{[0-9]+}})

# CHECK-LABEL: // CASE: tanh_ramp_op
# CHECK:       [[WF:%[0-9]+]]:waveform = pulse.tanh_ramp() {amplitude: 0.4, duration: 50, sigma: 5.0}
# CHECK:       pulse.drive(%{{[0-9]+}}, [[WF]], %{{[0-9]+}})

# CHECK-LABEL: // CASE: set_phase_op
# CHECK:       %{{[0-9]+}}:drive_line, [[TONE:%[0-9]+]]:tone = pulse.get_drive_line(
# CHECK:       [[SET:%[0-9]+]]:tone = pulse.set_phase([[TONE]]) {phase_rad: 0.0}
# CHECK:       pulse.drive(%{{[0-9]+}}, %{{[0-9]+}}, [[SET]])

# CHECK-LABEL: // CASE: set_frequency_op
# CHECK:       %{{[0-9]+}}:drive_line, [[TONE:%[0-9]+]]:tone = pulse.get_drive_line(
# CHECK:       [[SET:%[0-9]+]]:tone = pulse.set_frequency([[TONE]]) {freq_hz: 5100000000.0}
# CHECK:       pulse.drive(%{{[0-9]+}}, %{{[0-9]+}}, [[SET]])
