# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck --strict-whitespace %s

# Sixteen kernels traced first on sixteen threads at once, with the
# tracer's table of pulse functions emptied: each drives once. Replaces,
# from tests/test_threads.py:
#   test_concurrent_first_traces_see_every_pulse_operation
# As the suite does, the process quantum system is the ladder of 8192 qudits.

import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cudaq_pulse as pulse
from cudaq_pulse.kernel import _emitter
from cudaq_pulse.quantum_systems._registry import ENV_VAR, register_quantum_system

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tests._handles import Q, ladder_target  # noqa: E402

register_quantum_system("ladder", lambda arg: ladder_target(int(arg) if arg else 64))
os.environ[ENV_VAR] = "ladder:8192"
os.environ.setdefault("CUDAQ_PULSE_VERIFY", "1")


def _together(n, work):
    """Run *work(i)* on *n* threads released at once; return the results."""
    barrier = threading.Barrier(n)

    def run(i):
        barrier.wait()
        return work(i)

    with ThreadPoolExecutor(n) as pool:
        return list(pool.map(run, range(n)))


_emitter._PULSE_FUNCTIONS = {}
# The drive function under another name: found by what it is.
send = pulse.ops.drive


def work(i):
    @pulse.kernel
    def k(q):
        line = get_drive_line(q)
        send(line, square(8 + i, 0.1))

    return k.lower(Q[0]).mlir()


for i, text in enumerate(_together(16, work)):
    print(f"// CASE: thread_{i}")
    print(text)
# CHECK-LABEL: // CASE: thread_0{{$}}
# CHECK:       pulse.drive %
# CHECK-NOT:   pulse.drive %
# CHECK-LABEL: // CASE: thread_1{{$}}
# CHECK:       pulse.drive %
# CHECK-NOT:   pulse.drive %
# CHECK-LABEL: // CASE: thread_2{{$}}
# CHECK:       pulse.drive %
# CHECK-NOT:   pulse.drive %
# CHECK-LABEL: // CASE: thread_3{{$}}
# CHECK:       pulse.drive %
# CHECK-NOT:   pulse.drive %
# CHECK-LABEL: // CASE: thread_4{{$}}
# CHECK:       pulse.drive %
# CHECK-NOT:   pulse.drive %
# CHECK-LABEL: // CASE: thread_5{{$}}
# CHECK:       pulse.drive %
# CHECK-NOT:   pulse.drive %
# CHECK-LABEL: // CASE: thread_6{{$}}
# CHECK:       pulse.drive %
# CHECK-NOT:   pulse.drive %
# CHECK-LABEL: // CASE: thread_7{{$}}
# CHECK:       pulse.drive %
# CHECK-NOT:   pulse.drive %
# CHECK-LABEL: // CASE: thread_8{{$}}
# CHECK:       pulse.drive %
# CHECK-NOT:   pulse.drive %
# CHECK-LABEL: // CASE: thread_9{{$}}
# CHECK:       pulse.drive %
# CHECK-NOT:   pulse.drive %
# CHECK-LABEL: // CASE: thread_10{{$}}
# CHECK:       pulse.drive %
# CHECK-NOT:   pulse.drive %
# CHECK-LABEL: // CASE: thread_11{{$}}
# CHECK:       pulse.drive %
# CHECK-NOT:   pulse.drive %
# CHECK-LABEL: // CASE: thread_12{{$}}
# CHECK:       pulse.drive %
# CHECK-NOT:   pulse.drive %
# CHECK-LABEL: // CASE: thread_13{{$}}
# CHECK:       pulse.drive %
# CHECK-NOT:   pulse.drive %
# CHECK-LABEL: // CASE: thread_14{{$}}
# CHECK:       pulse.drive %
# CHECK-NOT:   pulse.drive %
# CHECK-LABEL: // CASE: thread_15{{$}}
# CHECK:       pulse.drive %
# CHECK-NOT:   pulse.drive %
