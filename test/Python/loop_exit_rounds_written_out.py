# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck --strict-whitespace %s

# Loops left while the program runs, kept with loop_exit="run_out", and the
# same rounds written out by hand: their modules. The kernels are those of
# the pytest. Replaces, from tests/test_loop_exit_rounds.py:
#   test_a_kept_loop_counts_the_depth_its_rounds_written_out_reach
#   test_a_loop_left_on_what_an_earlier_branch_gave_counts_its_rounds_written_out
#   test_a_tone_change_not_affine_in_the_float_arguments_is_passed_over

import sys
from pathlib import Path

import cudaq_pulse as pulse

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tests.test_loop_exit_rounds import (  # noqa: E402
    _READ_AGAIN_KEPT,
    _READ_AGAIN_WRITTEN_OUT,
    CS,
    Q0,
    ROUNDS,
    _kept,
    _program,
    _written_out,
)


def case(name, text):
    print(f"// CASE: {name}")
    print(text)


# Each round of ROUNDS, in its order, at budgets 1 to 4: the kept loop runs
# out, the written-out rounds hold no loop.
for index, (pre, condition, post, go_on) in enumerate(ROUNDS.values()):
    for budget in (1, 2, 3, 4):
        kept = _program(_kept(pre, condition, post), 1, (budget,))
        flat = _program(_written_out(pre, go_on, post, budget), 1, ())
        case(f"rounds_{index}_{budget}_kept", kept.mlir())
        case(f"rounds_{index}_{budget}_flat", flat.mlir())

# CHECK-LABEL: // CASE: rounds_0_1_kept{{$}}
# CHECK:       pulse.run_out
# CHECK-LABEL: // CASE: rounds_0_1_flat{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: rounds_0_2_kept{{$}}
# CHECK:       pulse.run_out
# CHECK-LABEL: // CASE: rounds_0_2_flat{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: rounds_0_3_kept{{$}}
# CHECK:       pulse.run_out
# CHECK-LABEL: // CASE: rounds_0_3_flat{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: rounds_0_4_kept{{$}}
# CHECK:       pulse.run_out
# CHECK-LABEL: // CASE: rounds_0_4_flat{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: rounds_1_1_kept{{$}}
# CHECK:       pulse.run_out
# CHECK-LABEL: // CASE: rounds_1_1_flat{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: rounds_1_2_kept{{$}}
# CHECK:       pulse.run_out
# CHECK-LABEL: // CASE: rounds_1_2_flat{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: rounds_1_3_kept{{$}}
# CHECK:       pulse.run_out
# CHECK-LABEL: // CASE: rounds_1_3_flat{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: rounds_1_4_kept{{$}}
# CHECK:       pulse.run_out
# CHECK-LABEL: // CASE: rounds_1_4_flat{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: rounds_2_1_kept{{$}}
# CHECK:       pulse.run_out
# CHECK-LABEL: // CASE: rounds_2_1_flat{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: rounds_2_2_kept{{$}}
# CHECK:       pulse.run_out
# CHECK-LABEL: // CASE: rounds_2_2_flat{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: rounds_2_3_kept{{$}}
# CHECK:       pulse.run_out
# CHECK-LABEL: // CASE: rounds_2_3_flat{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: rounds_2_4_kept{{$}}
# CHECK:       pulse.run_out
# CHECK-LABEL: // CASE: rounds_2_4_flat{{$}}
# CHECK-NOT:   scf.for

# A loop left on what an earlier branch gave.
case("read_again_kept", _program(_READ_AGAIN_KEPT, 1, (3,)).mlir())
case("read_again_flat", _program(_READ_AGAIN_WRITTEN_OUT, 1, ()).mlir())

# CHECK-LABEL: // CASE: read_again_kept{{$}}
# CHECK:       pulse.run_out
# CHECK-LABEL: // CASE: read_again_flat{{$}}
# CHECK-NOT:   scf.for


# A phase change by a product of float arguments.
@pulse.kernel(loop_exit="run_out")
def turned(qudit, a: float, b: float, tries: int):
    d = get_drive_line(qudit)
    r = get_readout_line(qudit)
    for _ in range(tries):
        shift_phase(d.tone, a * b * 10.0)
        drive(d, square(16, 0.2))
        sync(d, r)
        m = readout(r, square(64, 0.05))
        sync(d, r)
        if not m:
            break


program = pulse.compile(turned, control_system=CS).lower(Q0, 0.3, 0.7, 3)
case("turned_generic", program.generic.mlir())

# CHECK-LABEL: // CASE: turned_generic{{$}}
# CHECK:       arith.mulf
