# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU integration test: full pipeline from @pulse.kernel to GPU state."""

import math

import cudaq_pulse as pulse
import numpy as np
import pytest
from cudaq_pulse.quantum_systems import MicrowaveDrive, PhysicalQudit

gpu = pytest.mark.gpu


@gpu
def test_full_pipeline_gpu():
    """Public device -> lower -> simulate on the GPU: MLIR lowering, JIT, cuDensityMat."""
    target = pulse.quantum_system(
        name="pipeline-1q",
        qudits={
            0: PhysicalQudit(
                index=0,
                frequency_hz=5.0e9,
                anharmonicity_hz=-200.0e6,
                t1_us=0.0,
                t2_star_us=0.0,
                drive=MicrowaveDrive(amplitude_scale_rad_per_ns=1.0),
            )
        },
    )
    q0 = target.qudits[0]

    @pulse.kernel
    def my_kernel(q0):
        d0 = get_drive_line(q0)
        wf = square(40, math.pi / 20.0)
        drive(d0, wf)

    result = pulse.simulate(my_kernel.lower(q0), levels=2, backend="gpu")
    rho = result.density_matrix
    assert rho.shape == (2, 2)
    assert np.trace(rho).real == pytest.approx(1.0, abs=1.0e-6)
    assert rho[1, 1].real > 0.999
