# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck --strict-whitespace %s

# One gaussian drive on a qudit, simulated on the CPU, and the attributes
# each integrator name lowers to. Replaces, from tests/runtime/test_jit.py:
#   test_simulate_annotates_the_module_with_the_target
#   test_every_integrator_name_lowers_to_its_dialect_attribute
#   test_simulate_lowers_multilevel_transmons

import sys
from pathlib import Path

import cudaq_pulse as pulse
from cudaq_pulse._native._cudaq_pulse_native import MLIRPipeline
from cudaq_pulse.quantum_systems.base import PhysicalQudit
from cudaq_pulse.runtime._attributes import _target_attributes

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tests._handles import Q  # noqa: E402
from tests.runtime._lowering import on  # noqa: E402


@pulse.kernel
def _jit_test_kernel(q0):
    d0 = get_drive_line(q0)
    wf = gaussian(40, 0.3, 10.0)
    drive(d0, wf)


def _qudit_target(t1_us=50.0, t2_us=30.0):
    return pulse.quantum_system(
        name="test",
        qudits={
            0: PhysicalQudit(
                index=0,
                frequency_hz=5.0e9,
                anharmonicity_hz=-200.0e6,
                t1_us=t1_us,
                t2_star_us=t2_us,
            )
        },
    )


def case(name, text):
    print(f"// CASE: {name}")
    print(text)


# ── simulate annotates the module with the target ──

lowered = on(_qudit_target(), _jit_test_kernel, Q[0])
pulse.simulate(lowered, dt_ns=0.25)
case("annotated", lowered.mlir())

# CHECK-LABEL: // CASE: annotated{{$}}
# CHECK-DAG:   t1_ns = [
# CHECK-DAG:   qop.integrator = "rk4"


# ── every integrator name lowers to its attribute ──

for integrator in ("rk1", "rk2", "rk4", "magnus", "crank_nicolson"):
    case(
        f"integrator {integrator}",
        _target_attributes(_qudit_target()._description, (0,), integrator=integrator),
    )

# CHECK-LABEL: // CASE: integrator rk1{{$}}
# CHECK:       qop.integrator = "rk1"
# CHECK-LABEL: // CASE: integrator rk2{{$}}
# CHECK:       qop.integrator = "rk2"
# CHECK-LABEL: // CASE: integrator rk4{{$}}
# CHECK:       qop.integrator = "rk4"
# CHECK-LABEL: // CASE: integrator magnus{{$}}
# CHECK:       qop.integrator = "magnus"
# CHECK-LABEL: // CASE: integrator crank_nicolson{{$}}
# CHECK:       qop.integrator = "crank_nicolson"


# ── three-level transmons ──

lowered = on(_qudit_target(0.0, 0.0), _jit_test_kernel, Q[0])
pulse.simulate(lowered, dt_ns=0.25, levels=3)
mlir = lowered.mlir()
case("three_levels pulse", mlir)
case("three_levels qop", MLIRPipeline().run_pulse_to_qop(mlir))

# CHECK-LABEL: // CASE: three_levels pulse{{$}}
# CHECK:       level_counts = [3]
# CHECK-LABEL: // CASE: three_levels qop{{$}}
# CHECK-DAG:   qop.mode_extents = array<i64: 3>
# CHECK-DAG:   tensor<3x3x2xf64>
