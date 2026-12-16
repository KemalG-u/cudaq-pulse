# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck --strict-whitespace %s

# Three rounds of a drive, a wait of a float length and a readout, kept as
# a loop (range) or written out (a tuple), under every schedule policy on
# transmon_surface17. Replaces the text check of, from
# tests/test_rebind_lengths.py:
#   test_rounds_follow_a_new_wait_length

import os

import cudaq_pulse as pulse
from cudaq_pulse.ops import drive, get_drive_line, get_readout_line, readout, square, sync, wait

os.environ.setdefault("CUDAQ_PULSE_VERIFY", "1")

system = pulse.quantum_system("transmon_surface17")


def _rounds(kept):
    trips = range(3) if kept else tuple(range(3))

    @pulse.kernel
    def rounds(a, b, tau: float, amplitude: float):
        for _ in trips:
            d = get_drive_line(a)
            drive(d, square(40, amplitude))
            wait(d, tau * pulse.ns)
            r = get_readout_line(b)
            sync(d, r)
            readout(r, square(100, 0.1))

    return rounds


a, b = system.qudits[0], system.qudits[1]
for policy in ("asap", "alap", "rcp", "alap_rcp"):
    for kept, label in ((True, "kept_loop"), (False, "written_out")):
        compiled = pulse.compile(_rounds(kept), quantum_system=system, schedule=policy)
        print(f"// CASE: {policy}_{label}")
        print(compiled.lower(a, b, 20.0, 0.25).mlir())
# CHECK-LABEL: // CASE: asap_kept_loop{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: asap_written_out{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: alap_kept_loop{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: alap_written_out{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: rcp_kept_loop{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: rcp_written_out{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: alap_rcp_kept_loop{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: alap_rcp_written_out{{$}}
# CHECK-NOT:   scf.for
