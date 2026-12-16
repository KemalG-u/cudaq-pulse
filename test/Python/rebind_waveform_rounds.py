# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck --strict-whitespace %s

# A float that sets a waveform's length: rounds kept as a loop or written
# out, and a custom waveform whose int length is specialized on. Replaces,
# from tests/test_rebind_waveform_lengths.py:
#   test_rounds_follow_a_new_waveform_length
#   test_a_custom_waveform_takes_its_length_while_tracing_as_before

import os
import sys
from pathlib import Path

import cudaq_pulse as pulse
from cudaq_pulse.ops import drive, get_drive_line, get_readout_line, readout, square, sync
from cudaq_pulse.quantum_systems._registry import ENV_VAR, register_quantum_system

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tests._handles import Q, ladder_target  # noqa: E402

# As tests/conftest.py does.
register_quantum_system("ladder", lambda arg: ladder_target(int(arg) if arg else 64))
os.environ[ENV_VAR] = "ladder:8192"
os.environ.setdefault("CUDAQ_PULSE_VERIFY", "1")

POLICIES = ("asap", "alap", "rcp", "alap_rcp")


def case(name, text):
    print(f"// CASE: {name}")
    print(text)


def _rounds(kept: bool, n: float | None = None):
    trips = range(3) if kept else tuple(range(3))

    @pulse.kernel
    def rounds(a, b, length: float, amplitude: float):
        for _ in trips:
            d = get_drive_line(a)
            r = get_readout_line(b)
            drive(d, square((length if n is None else n) * pulse.ns, amplitude))
            sync(d, r)
            readout(r, square(100, 0.05))

    return rounds


def _flat(t: float) -> float:
    return 0.1


@pulse.kernel
def _sampled_int(a, length: int):
    d = get_drive_line(a)
    drive(d, pulse.ops.custom(length * pulse.ns, _flat))


# test_rounds_follow_a_new_waveform_length: a loop kept is an scf.for.
for policy in POLICIES:
    for kept, ids in ((True, "kept_loop"), (False, "written_out")):
        call = pulse.compile(_rounds(kept), schedule=policy).lower(Q[0], Q[1], 20.0, 0.25)
        case(f"rounds_{policy}_{ids}", call.mlir())
# CHECK-LABEL: // CASE: rounds_asap_kept_loop{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: rounds_asap_written_out{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: rounds_alap_kept_loop{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: rounds_alap_written_out{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: rounds_rcp_kept_loop{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: rounds_rcp_written_out{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: rounds_alap_rcp_kept_loop{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: rounds_alap_rcp_written_out{{$}}
# CHECK-NOT:   scf.for

# test_a_custom_waveform_takes_its_length_while_tracing_as_before: 12 ns
# is 24 cycles.
compiled = pulse.compile(_sampled_int)
compiled.lower(Q[0], 8)
case("custom_int_length", compiled.lower(Q[0], 12).mlir())
# CHECK-LABEL: // CASE: custom_int_length{{$}}
# CHECK:       duration_cycles = 24{{([^[:alnum:]_]|$)}}
