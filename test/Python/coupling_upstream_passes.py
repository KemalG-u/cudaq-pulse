# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck %s

# Upstream passes (cse, canonicalize, symbol-dce, sccp, inline; each alone
# and all together) run by cudaq-pulse-opt on the pulse module of a coupled
# pair, before and after its lowering to qop, keep the evolution: the qop
# module still has its qop.evolve, and its lowering to cudm, as the one
# without the passes, has exactly one cudm.evolve. Replaces the IR-text
# assertions of test_upstream_passes_keep_the_operator
# (tests/runtime/test_coupling.py), which keeps the numeric comparison of
# the two cuDensityMat Hamiltonians.

import shutil
import subprocess

import cudaq_pulse as pulse
from cudaq_pulse._native._cudaq_pulse_native import MLIRPipeline
from cudaq_pulse.quantum_systems import (
    Coupling,
    MicrowaveDrive,
    PhysicalQudit,
    ResidualZZ,
)

# The passes of tests/runtime/_lowering.py's `on`.
EVOLVE_PASSES = (
    "verify",
    "fold_constants",
    "remove_unused",
    "merge_waits",
    "simplify_control_flow",
    "fold_phases",
    "fuse_pulses",
)
UPSTREAM_PASSES = ["--cse", "--canonicalize", "--symbol-dce", "--sccp", "--inline"]

pair = pulse.quantum_system(
    name="coupled-pair",
    qudits={
        q: PhysicalQudit(
            q, f, 0.0, 0.0, anharmonicity_hz=a, drive=MicrowaveDrive(amplitude_scale_rad_per_ns=1.0)
        )
        for q, (f, a) in enumerate(zip((3.9e9, 5.9e9), (-200.0e6, -180.0e6), strict=True))
    },
    couplings=[Coupling((0, 1), strength_hz=7.0e6)],
    residual_zz=[ResidualZZ((0, 1), 2.0e4)],
)


# The partner is coupled but never driven: its drive line is dead and the
# passes erase it.
@pulse.kernel
def driven(q0, q1):
    d0 = get_drive_line(q0)
    get_drive_line(q1)
    drive(d0, gaussian(40, 0.05, 10.0))


driver = shutil.which("cudaq-pulse-opt")
lowered = pulse.compile(driven, passes=EVOLVE_PASSES).lower(pair.qudits[0], pair.qudits[1])
pulse.simulate(lowered, levels=3, t_end=20.0)
source = lowered._concrete().print()
pipeline = MLIRPipeline()

print("// CASE: reference cudm")
print(pipeline.run_qop_to_cudm(pipeline.run_pulse_to_qop(source)))


def optimized(text, passes):
    return subprocess.run(
        [driver, *passes], input=text, capture_output=True, text=True, timeout=60, check=True
    ).stdout


for passes in [[name] for name in UPSTREAM_PASSES] + [UPSTREAM_PASSES]:
    label = " ".join(name[2:] for name in passes)
    qop = optimized(pipeline.run_pulse_to_qop(optimized(source, passes)), passes)
    print(f"// CASE: {label} qop")
    print(qop)
    print(f"// CASE: {label} cudm")
    print(pipeline.run_qop_to_cudm(qop))
print("// END")

# CHECK-LABEL: // CASE: reference cudm
# CHECK:       cudm.evolve
# CHECK-NOT:   cudm.evolve
# CHECK-LABEL: // CASE: cse qop
# CHECK:       qop.evolve
# CHECK-LABEL: // CASE: cse cudm
# CHECK:       cudm.evolve
# CHECK-NOT:   cudm.evolve
# CHECK-LABEL: // CASE: canonicalize qop
# CHECK:       qop.evolve
# CHECK-LABEL: // CASE: canonicalize cudm
# CHECK:       cudm.evolve
# CHECK-NOT:   cudm.evolve
# CHECK-LABEL: // CASE: symbol-dce qop
# CHECK:       qop.evolve
# CHECK-LABEL: // CASE: symbol-dce cudm
# CHECK:       cudm.evolve
# CHECK-NOT:   cudm.evolve
# CHECK-LABEL: // CASE: sccp qop
# CHECK:       qop.evolve
# CHECK-LABEL: // CASE: sccp cudm
# CHECK:       cudm.evolve
# CHECK-NOT:   cudm.evolve
# CHECK-LABEL: // CASE: inline qop
# CHECK:       qop.evolve
# CHECK-LABEL: // CASE: inline cudm
# CHECK:       cudm.evolve
# CHECK-NOT:   cudm.evolve
# CHECK-LABEL: // CASE: cse canonicalize symbol-dce sccp inline qop
# CHECK:       qop.evolve
# CHECK-LABEL: // CASE: cse canonicalize symbol-dce sccp inline cudm
# CHECK:       cudm.evolve
# CHECK-NOT:   cudm.evolve
# CHECK-LABEL: // END
