# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck --strict-whitespace %s

# The cudm text a coupled pair's module lowers to with each operator form
# (CUDAQ_PULSE_GPU_OPERATORS), built on the CPU: the callbacks that sum
# pulses. Replaces, from tests/runtime/test_coupling.py (their IR checks):
#   test_gpu_lowering_builds_the_cpu_operator
#   test_the_pulses_of_a_drive_share_its_callbacks_when_fused

import os
import re
import sys
from pathlib import Path

import cudaq_pulse as pulse
from cudaq_pulse._native._cudaq_pulse_native import MLIRPipeline
from cudaq_pulse.quantum_systems import (
    Coupling,
    MicrowaveDrive,
    PhysicalQudit,
    ResidualZZ,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tests._handles import Q  # noqa: E402
from tests.runtime._lowering import on  # noqa: E402


def _pair(f0, f1, *, g_hz=0.0, zz_hz=0.0, alphas=(-200.0e6, -180.0e6)):
    return pulse.quantum_system(
        name="coupled-pair",
        qudits={
            q: PhysicalQudit(
                q,
                f,
                0.0,
                0.0,
                anharmonicity_hz=a,
                drive=MicrowaveDrive(amplitude_scale_rad_per_ns=1.0),
            )
            for q, (f, a) in enumerate(zip((f0, f1), alphas, strict=True))
        },
        couplings=[Coupling((0, 1), strength_hz=g_hz)] if g_hz else [],
        residual_zz=[ResidualZZ((0, 1), zz_hz)] if zz_hz else [],
    )


def _cudm(module):
    pipeline = MLIRPipeline()
    return pipeline.run_qop_to_cudm(pipeline.run_pulse_to_qop(module.print()))


def case(name, text):
    print(f"// CASE: {name}")
    print(text)


def operator_text(pulses, levels):
    # Fresh kernels for each case, as the test defined them.
    @pulse.kernel
    def driven(q0, q1):
        d0 = get_drive_line(q0)
        get_drive_line(q1)
        drive(d0, gaussian(40, 0.05, 10.0))

    @pulse.kernel
    def driven_twice(q0, q1):
        d0 = get_drive_line(q0)
        get_drive_line(q1)
        drive(d0, gaussian(20, 0.05, 5.0))
        drive(d0, drag(20, 0.03, 4.0, 0.5))

    target = _pair(3.9e9, 5.9e9, g_hz=7.0e6, zz_hz=2.0e4)
    lowered = on(target, driven if pulses == 1 else driven_twice, Q[0], Q[1])
    # The CPU run leaves the module with the attributes of its interval.
    pulse.simulate(lowered, levels=levels, t_end=20.0)
    return _cudm(lowered._concrete())


for pulses in (1, 2):
    for levels in (2, 3, 5):
        for operators in ("fused", "banded", "dense"):
            os.environ["CUDAQ_PULSE_GPU_OPERATORS"] = operators
            case(f"pair_{pulses}_{levels}_{operators}", operator_text(pulses, levels))


def train_text():
    pulses = 520

    @pulse.kernel
    def train(q0):
        d0 = get_drive_line(q0)
        for i in range(pulses):
            drive(d0, square(4, 0.001 + 1e-6 * (i % 3)))

    return _cudm(on(_pair(3.9e9, 5.9e9), train, Q[0])._concrete())


# Each line's callback kind, as the test read it: the number after the last
# `cudm.callback_kind = ` of each line holding an append_elementary_product.
# The count of lines comes first.
for operators in ("fused", "banded", "dense"):
    os.environ["CUDAQ_PULSE_GPU_OPERATORS"] = operators
    kinds = re.findall(
        r"cudm\.append_elementary_product .*cudm\.callback_kind = (\d+)", train_text()
    )
    print(f"// CASE: train_{operators}")
    print(f"// LINES: {len(kinds)}")
    print("\n".join(kinds))
    print(f"// END: train_{operators}")

# Two summed callbacks only when fused with two pulses.
# CHECK-LABEL: // CASE: pair_1_2_fused{{$}}
# CHECK-NOT:   cudm.callback_kind = 512
# CHECK-LABEL: // CASE: pair_1_2_banded{{$}}
# CHECK-NOT:   cudm.callback_kind = 512
# CHECK-LABEL: // CASE: pair_1_2_dense{{$}}
# CHECK-NOT:   cudm.callback_kind = 512
# CHECK-LABEL: // CASE: pair_1_3_fused{{$}}
# CHECK-NOT:   cudm.callback_kind = 512
# CHECK-LABEL: // CASE: pair_1_3_banded{{$}}
# CHECK-NOT:   cudm.callback_kind = 512
# CHECK-LABEL: // CASE: pair_1_3_dense{{$}}
# CHECK-NOT:   cudm.callback_kind = 512
# CHECK-LABEL: // CASE: pair_1_5_fused{{$}}
# CHECK-NOT:   cudm.callback_kind = 512
# CHECK-LABEL: // CASE: pair_1_5_banded{{$}}
# CHECK-NOT:   cudm.callback_kind = 512
# CHECK-LABEL: // CASE: pair_1_5_dense{{$}}
# CHECK-NOT:   cudm.callback_kind = 512
# CHECK-LABEL: // CASE: pair_2_2_fused{{$}}
# CHECK-COUNT-2: cudm.callback_kind = 512
# CHECK-NOT:   cudm.callback_kind = 512
# CHECK-LABEL: // CASE: pair_2_2_banded{{$}}
# CHECK-NOT:   cudm.callback_kind = 512
# CHECK-LABEL: // CASE: pair_2_2_dense{{$}}
# CHECK-NOT:   cudm.callback_kind = 512
# CHECK-LABEL: // CASE: pair_2_3_fused{{$}}
# CHECK-COUNT-2: cudm.callback_kind = 512
# CHECK-NOT:   cudm.callback_kind = 512
# CHECK-LABEL: // CASE: pair_2_3_banded{{$}}
# CHECK-NOT:   cudm.callback_kind = 512
# CHECK-LABEL: // CASE: pair_2_3_dense{{$}}
# CHECK-NOT:   cudm.callback_kind = 512
# CHECK-LABEL: // CASE: pair_2_5_fused{{$}}
# CHECK-COUNT-2: cudm.callback_kind = 512
# CHECK-NOT:   cudm.callback_kind = 512
# CHECK-LABEL: // CASE: pair_2_5_banded{{$}}
# CHECK-NOT:   cudm.callback_kind = 512
# CHECK-LABEL: // CASE: pair_2_5_dense{{$}}
# CHECK-NOT:   cudm.callback_kind = 512

# Fused: two callbacks of kind 512; otherwise one of kind 1 per pulse and
# quadrature (2 * 520).
# CHECK-LABEL: // CASE: train_fused{{$}}
# CHECK-NEXT:  // LINES: 2{{$}}
# CHECK-NEXT:  {{^}}512{{$}}
# CHECK-NEXT:  {{^}}512{{$}}
# CHECK-NEXT:  // END: train_fused{{$}}
# CHECK-LABEL: // CASE: train_banded{{$}}
# CHECK-NEXT:  // LINES: 1040{{$}}
# CHECK-COUNT-1040: {{^}}1{{$}}
# CHECK-NEXT:  // END: train_banded{{$}}
# CHECK-LABEL: // CASE: train_dense{{$}}
# CHECK-NEXT:  // LINES: 1040{{$}}
# CHECK-COUNT-1040: {{^}}1{{$}}
# CHECK-NEXT:  // END: train_dense{{$}}
