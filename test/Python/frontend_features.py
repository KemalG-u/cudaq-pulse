# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck %s

# A loop that drives a line and a tone held in lists stays rolled: the
# traced program has one scf.for, and the scheduled program ends after the
# six drives and the wait. Replaces test_loop_over_a_list_held_line_stays_rolled
# (tests/test_frontend_features.py). As the suite does, the process quantum
# system is the ladder of 8192 qudits and the handles are those of the
# ladder of 256 (tests/conftest.py, tests/_handles.py).

import os

import cudaq_pulse as pulse
from cudaq_pulse.kernel.bytecode_bridge import compile_kernel_bytecode
from cudaq_pulse.quantum_systems import PhysicalQudit
from cudaq_pulse.quantum_systems._registry import ENV_VAR, register_quantum_system


def ladder_target(n: int) -> pulse.QuantumSystem:
    return pulse.quantum_system(
        name=f"ladder:{n}",
        qudits={
            i: PhysicalQudit(i, 5.0e9 + 1.0e8 * i, 50.0, 30.0, anharmonicity_hz=-300e6)
            for i in range(n)
        },
    )


register_quantum_system("ladder", lambda arg: ladder_target(int(arg) if arg else 64))
os.environ[ENV_VAR] = "ladder:8192"
os.environ.setdefault("CUDAQ_PULSE_VERIFY", "1")
Q = ladder_target(256).qudits


def dump(ir) -> None:
    """One line per traced op: `%id:type, ... = kind(%id, ...) {attrs}`."""
    for op in ir.ops:
        res = ", ".join(f"%{r.vid}:{r.vtype}" for r in op.results)
        opr = ", ".join(f"%{o.vid}" for o in op.operands)
        attrs = ", ".join(f"{k}: {op.attrs[k]!r}" for k in sorted(op.attrs))
        print(f"{res} = {op.kind}({opr}) {{{attrs}}}".lstrip())


@pulse.kernel
def k(q0):
    line = get_drive_line(q0)
    lines, tones = [line], [line.tone]
    x = square(40, 0.1)
    for _ in range(6):
        drive(lines[0], x, tone=tones[0])
    wait(lines[0], 10)


print("// CASE: traced")
dump(compile_kernel_bytecode(k.__wrapped__, unroll_threshold=0)(Q[0]))
compiled = pulse.compile(k, schedule="asap", unroll_threshold=0).lower(Q[0])
print("// CASE: scheduled")
print(f"end: {max(e.start_cycles + e.duration_cycles for e in compiled.schedule)}")
print("// END")

# CHECK-LABEL: // CASE: traced
# CHECK:       scf.for(
# CHECK-NOT:   scf.for(
# CHECK-LABEL: // CASE: scheduled
# 6 * 40 + 10
# CHECK:       end: 250
# CHECK-LABEL: // END
