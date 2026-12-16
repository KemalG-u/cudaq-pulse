#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A storage mode of many levels, driven and read out.

Demonstrates:
  - A storage mode: a qudit with no anharmonicity, simulated by OscillatorModel
  - A resonant square pulse displacing the vacuum into a coherent state, checked
    against the Poisson distribution, the displacement and the purity
  - A readout of the mode itself: one outcome per photon number

The storage mode of a cat qubit is a linear resonator: a qudit that gives no
anharmonicity, which ``OscillatorModel`` simulates with as many levels as it
is given. A resonant square pulse displaces the vacuum into a coherent state,
and a readout of the mode itself measures its photon number, one outcome per
level.

The numbers are illustrative (those of the physics tests' references), not
those of a device. ``docs/targets/cat_qubits/target.rst`` says what of the
cat-qubit target runs today.
"""

# [start storage mode]
# A storage mode: a qudit with no anharmonicity, simulated with 30
# levels
import math

import cudaq_pulse as pulse
import numpy as np
from cudaq_pulse.quantum_systems import (
    MicrowaveDrive,
    OscillatorModel,
    PhysicalQudit,
)

LEVELS = 30
model = OscillatorModel(levels={0: LEVELS})
system = pulse.quantum_system(
    name="storage-mode",
    qudits={
        0: PhysicalQudit(
            0,
            4.0e9,
            0.0,
            0.0,
            label="storage",
            drive=MicrowaveDrive(amplitude_scale_rad_per_ns=1.0),
        )
    },
    model=model,
)
storage = system.qudit("storage")
print(model)
print(
    model.energies_hz(system.physical_qudits[0], 4)
)  # evenly spaced: a linear mode
# [end storage mode]


# [start displace]
# A resonant square pulse of Rabi rate A for a time T displaces the
# vacuum by beta = -i A T / 2: here |beta|^2 = 4 photons.
RATE, LENGTH_NS = 0.1, 40.0


@pulse.kernel
def displace(mode):
    drive(get_drive_line(mode), square(LENGTH_NS * pulse.ns, RATE))


result = pulse.simulate(displace, storage)
populations = np.array(result.level_populations())
beta = -1j * RATE * LENGTH_NS / 2
mean = abs(beta) ** 2
poisson = np.array(
    [
        math.exp(-mean) * mean**n / math.factorial(n)
        for n in range(LEVELS)
    ]
)
lowering = np.diag(np.sqrt(np.arange(1, LEVELS)), 1)
amplitude = np.trace(result.density_matrix @ lowering)
purity = np.real(
    np.trace(result.density_matrix @ result.density_matrix)
)

print(
    f"mean photon number {populations @ np.arange(LEVELS):.6f} "
    f"(|beta|^2 = {mean:g})"
)
print(
    f"<a> = {abs(amplitude.real):.6f} {amplitude.imag:+.6f}i "
    f"(beta = {beta.imag:+g}i)"
)
print(f"purity {purity:.9f}")
assert np.allclose(populations, poisson, atol=1e-6)
assert abs(amplitude - beta) < 1e-6
assert abs(purity - 1.0) < 1e-6
# [end displace]


# [start count]
# A readout of the mode itself measures its photon number: one outcome
# per level, each with its Poisson probability.


@pulse.kernel
def displace_and_count(mode):
    drive_line = get_drive_line(mode)
    readout_line = get_readout_line(mode)
    drive(drive_line, square(LENGTH_NS * pulse.ns, RATE))
    sync(drive_line, readout_line)
    return readout(readout_line, square(200 * pulse.ns, 0.05))


counted = pulse.simulate(
    displace_and_count, storage, shots_count=2000, seed=11
)
outcomes = {
    branch.outcomes[0]: branch.probability for branch in counted.branches
}
for n in range(8):
    print(
        f"n = {n}: probability {outcomes.get(n, 0.0):.4f}, "
        f"Poisson {poisson[n]:.4f}"
    )
    assert abs(outcomes.get(n, 0.0) - poisson[n]) < 1e-6
assert (
    counted.records is not None
)  # the kernel reads out, so there are shots
shots_mean = float(np.mean(counted.records))
print(f"mean of 2000 shots {shots_mean:.3f}")
assert abs(shots_mean - mean) < 0.2
# [end count]
