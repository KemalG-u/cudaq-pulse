# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck --strict-whitespace %s

# A kernel of two drives lowered to every level, and its module in a shared
# context, whose pipeline to LLVM runs on a module parsed from its text.
# Replaces, from tests/test_context_dialects.py, the module checks of:
#   test_every_level_lowers_and_the_module_stays_as_it_was
#   test_a_shared_context_refuses_a_pipeline_that_needs_another_dialect

import os
import sys
from pathlib import Path

import cudaq_pulse as pulse
from cudaq_pulse._native import _cudaq_pulse_native as native
from cudaq_pulse.compiler import IRLevel
from cudaq_pulse.quantum_systems._registry import ENV_VAR, register_quantum_system

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tests._handles import Q, ladder_target  # noqa: E402

# As the suite does, the process quantum system is the ladder of 8192 qudits.
register_quantum_system("ladder", lambda arg: ladder_target(int(arg) if arg else 64))
os.environ[ENV_VAR] = "ladder:8192"
os.environ.setdefault("CUDAQ_PULSE_VERIFY", "1")

TO_LLVM = ["pulse-to-qop", "qop-to-cudm", "cudm-to-llvm"]


def _compile(amplitude=0.2):
    @pulse.kernel
    def pulses(q0, q1):
        d0 = get_drive_line(q0)
        d1 = get_drive_line(q1)
        drive(d0, gaussian(40, 0.3, 10.0))
        sync(d0, d1)
        drive(d1, square(16, amplitude))

    return pulses.lower(Q[0], Q[1])


def case(name, text):
    print(f"// CASE: {name}")
    print(text)


# Every level lowers.
lowered = _compile()
levels = {level: lowered.mlir(level) for level in IRLevel}
case("level_qop", levels[IRLevel.QOP])
case("level_cudm", levels[IRLevel.CUDM])
case("level_llvm", levels[IRLevel.LLVM])
case("level_llvm_not", levels[IRLevel.LLVM])

# CHECK-LABEL: // CASE: level_qop{{$}}
# CHECK:       qop.
# CHECK-LABEL: // CASE: level_cudm{{$}}
# CHECK:       cudm.
# CHECK-LABEL: // CASE: level_llvm{{$}}
# CHECK:       llvm.func @main
# CHECK-LABEL: // CASE: level_llvm_not{{$}}
# CHECK-NOT:   {{^}}    cudm.

# A shared context refuses the pipeline to LLVM; a module parsed from the
# text runs it, and the shared context still runs its own dialects' passes.
module = _compile()._concrete().resolve_selects()
text = module.print()
try:
    module.run_passes(TO_LLVM)
except RuntimeError:
    pass
parsed = native.MLIRPipeline().parse_to_module(text)
parsed.run_passes(TO_LLVM)
case("shared_parsed", parsed.print())
module.run_passes(["pulse-verify", "pulse-to-qop"])
case("shared_qop", module.print())

# CHECK-LABEL: // CASE: shared_parsed{{$}}
# CHECK:       llvm.call @cudm_evolve
# CHECK-LABEL: // CASE: shared_qop{{$}}
# CHECK:       qop.
