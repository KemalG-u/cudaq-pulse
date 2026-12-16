# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck --strict-whitespace %s

# The 600 random programs of tests/test_without_coupling_lines.py, in its
# four parts, each with its policy, loop threshold and control system. A
# line per program it compiles says whether its module holds an scf.for, an
# scf.if, and whether the program without its coupling lines holds a
# pulse.sync: in each part, five programs at least of each. Replaces, from
# that file, the module checks of:
#   test_random_programs_without_their_coupling_lines_are_their_other_events

import os
import random
import sys
from pathlib import Path

import cudaq_pulse as pulse
from cudaq_pulse import backends
from cudaq_pulse.quantum_systems._registry import ENV_VAR, register_quantum_system

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tests._handles import ladder_target  # noqa: E402

# As tests/conftest.py does, before the tests' modules are imported.
register_quantum_system("ladder", lambda arg: ladder_target(int(arg) if arg else 64))
os.environ[ENV_VAR] = "ladder:8192"
os.environ.setdefault("CUDAQ_PULSE_VERIFY", "1")

from tests.test_without_coupling_lines import (  # noqa: E402
    PARTS,
    POLICIES,
    SWEEP,
    _control,
    _kernel,
    _program,
    _system,
)


def yes(found: bool) -> str:
    return "yes" if found else "no"


for part in range(PARTS):
    loops, ifs, syncs = [], [], []
    for seed in range(part, SWEEP, PARTS):
        # As the pytest draws them.
        rng = random.Random(seed)
        program = _program(rng)
        control = _control(rng)
        policy = rng.choice(POLICIES)
        threshold = rng.choice([0, 0, 10**6])
        system = _system(control)
        try:
            lowered = pulse.compile(
                _kernel(program),
                quantum_system=system,
                control_system=control,
                schedule=policy,
                unroll_threshold=threshold,
            ).lower(*system.qudits[:3])
        except (pulse.controller.ControllerLimitError, pulse.InvalidValueError):
            continue
        text = lowered.mlir()
        loops.append(f"scf.for: {yes('scf.for' in text)}")
        ifs.append(f"scf.if: {yes('scf.if' in text)}")
        twin = backends._without_coupling_lines(lowered)
        syncs.append(f"pulse.sync: {yes('pulse.sync' in twin.mlir())}")
    for fact, lines in (("loops", loops), ("ifs", ifs), ("syncs", syncs)):
        print(f"// CASE: part_{part}_{fact}")
        print("\n".join(lines))

# CHECK-LABEL:  // CASE: part_0_loops{{$}}
# CHECK-COUNT-5: {{^}}scf.for: yes{{$}}
# CHECK-LABEL:  // CASE: part_0_ifs{{$}}
# CHECK-COUNT-5: {{^}}scf.if: yes{{$}}
# CHECK-LABEL:  // CASE: part_0_syncs{{$}}
# CHECK-COUNT-5: {{^}}pulse.sync: yes{{$}}
# CHECK-LABEL:  // CASE: part_1_loops{{$}}
# CHECK-COUNT-5: {{^}}scf.for: yes{{$}}
# CHECK-LABEL:  // CASE: part_1_ifs{{$}}
# CHECK-COUNT-5: {{^}}scf.if: yes{{$}}
# CHECK-LABEL:  // CASE: part_1_syncs{{$}}
# CHECK-COUNT-5: {{^}}pulse.sync: yes{{$}}
# CHECK-LABEL:  // CASE: part_2_loops{{$}}
# CHECK-COUNT-5: {{^}}scf.for: yes{{$}}
# CHECK-LABEL:  // CASE: part_2_ifs{{$}}
# CHECK-COUNT-5: {{^}}scf.if: yes{{$}}
# CHECK-LABEL:  // CASE: part_2_syncs{{$}}
# CHECK-COUNT-5: {{^}}pulse.sync: yes{{$}}
# CHECK-LABEL:  // CASE: part_3_loops{{$}}
# CHECK-COUNT-5: {{^}}scf.for: yes{{$}}
# CHECK-LABEL:  // CASE: part_3_ifs{{$}}
# CHECK-COUNT-5: {{^}}scf.if: yes{{$}}
# CHECK-LABEL:  // CASE: part_3_syncs{{$}}
# CHECK-COUNT-5: {{^}}pulse.sync: yes{{$}}
