# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck --strict-whitespace %s

# A Rabi pulse then a wait, dumped at each IR level. Replaces the IR checks
# of, from tests/test_small_helpers.py:
#   test_the_ir_dump_takes_a_level

import cudaq_pulse as pulse


@pulse.kernel
def _rabi_then_wait(q, tau: float):
    d = get_drive_line(q)
    drive(d, gaussian(64, 0.1, 16.0))
    wait(d, tau)


def case(name, text):
    print(f"// CASE: {name}")
    print(text)


lowered = _rabi_then_wait.lower(pulse.quantum_system("transmon_surface17").qudits[0], 6.0)
case("pulse", lowered.mlir())
case("qop", lowered.mlir("qop"))
case("qop_not", lowered.mlir("qop"))
case("llvm", lowered.mlir("llvm"))

# CHECK-LABEL: // CASE: pulse{{$}}
# CHECK:       pulse.drive

# CHECK-LABEL: // CASE: qop{{$}}
# CHECK:       qop.

# CHECK-LABEL: // CASE: qop_not{{$}}
# CHECK-NOT:   pulse.drive

# CHECK-LABEL: // CASE: llvm{{$}}
# CHECK:       llvm.func
