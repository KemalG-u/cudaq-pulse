# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck --strict-whitespace %s

# A cat kernel whose pump tone is first taken between two idle windows and
# then in a loop kept as one body, with and without its fills. Replaces,
# from tests/test_idle_fill_coupling_line.py:
#   test_an_undone_fill_leaves_the_kernels_first_take_counted

import math
import os
import sys
from pathlib import Path

import cudaq_pulse as pulse
from cudaq_pulse.quantum_systems._registry import ENV_VAR, register_quantum_system
from cudaq_pulse.quantum_systems.cat import CatModel

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tests._handles import ladder_target  # noqa: E402

# As tests/conftest.py does.
register_quantum_system("ladder", lambda arg: ladder_target(int(arg) if arg else 64))
os.environ[ENV_VAR] = "ladder:8192"
os.environ.setdefault("CUDAQ_PULSE_VERIFY", "1")


def case(name, text):
    print(f"// CASE: {name}")
    print(text)


_TWO = pulse.quantum_system("cat_chain:2")
SYSTEM = _TWO.replace(
    model=CatModel(
        cats={0: 1, 2: 3},
        photons=4.0,
        levels={0: 20, 1: 4, 2: 20, 3: 4, 4: 2},
        buffer="eliminated",
    )
)
C0, B0, C1, B1 = (SYSTEM.qudit(label) for label in ("C0", "B0", "C1", "B1"))
CATS = (C0, B0, C1, B1)
BUFFER_OF = {C0: B0, C1: B1}
PUMP = 1.0
# The buffer drive that holds the cat at the model's photons: eps_d = photons g2.
_SCALE = SYSTEM.physical_qudits[1].drive.amplitude_scale_rad_per_ns
BUFFER = -4.0 * SYSTEM.couplings[0].control(1.0) / (_SCALE / 2 / (2 * math.pi) * 1e9)
IDLE = 2000


@pulse.kernel
def hold(s, b, duration):
    d, e, p = get_drive_line(s), get_drive_line(b), get_coupling_line(s, b)  # noqa: F821
    sync(d, e, p)  # noqa: F821
    drive(p, square(duration, PUMP), tone=p.tone)  # noqa: F821
    drive(e, square(duration, BUFFER))  # noqa: F821
    sync(d, e, p)  # noqa: F821


def _filled(kernel, fill, **settings):
    # The storage's line holds no operation before its last pulse: its
    # windows are leading ones.
    defaults = {"threshold": 100, "qudits": [C0], "leading": True}
    rule = pulse.IdleReplacement(fill, **(defaults | settings))
    return pulse.compile(kernel).replace_idle(rule).lower(*CATS)


@pulse.kernel
def pump_only(storage, window):
    line = get_coupling_line(storage, BUFFER_OF[storage])  # noqa: F821
    drive(line, square(window, PUMP), tone=line.tone)  # noqa: F821


@pulse.kernel
def takes_between_windows(s0, b0, s1, b1):
    # The fill of C0's first window makes C0's pump tone; the kernel takes
    # it first between two windows, whose fill is traced once to learn its
    # length and undone, and again in a loop kept as one body.
    d0, d1 = get_drive_line(s0), get_drive_line(s1)  # noqa: F821
    p0 = get_coupling_line(s0, b0)  # noqa: F821
    sync(d0, d1, p0)  # noqa: F821
    hold(s1, b1, IDLE)
    sync(d0, d1, p0)  # noqa: F821
    drive(d0, square(4, 0.0))  # noqa: F821
    sync(d0, d1, p0)  # noqa: F821
    tone = p0.tone  # noqa: F841
    hold(s1, b1, 1000)
    sync(d0, d1, p0)  # noqa: F821
    for _ in range(2):
        drive(p0, square(100, PUMP), tone=p0.tone)  # noqa: F821
        drive(d0, square(100, 0.0))  # noqa: F821
        drive(d1, square(100, 0.0))  # noqa: F821
        sync(d0, d1, p0)  # noqa: F821
    drive(d0, square(4, 0.0))  # noqa: F821


for align in ["start", "center", "end"]:
    program = _filled(takes_between_windows, fill=pump_only, align=align)
    plain = pulse.compile(takes_between_windows).lower(*CATS)
    case(f"filled_{align}", program.mlir())
    case(f"plain_{align}", plain.mlir())
# CHECK-LABEL: // CASE: filled_start{{$}}
# CHECK:       scf.for
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: plain_start{{$}}
# CHECK:       scf.for
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: filled_center{{$}}
# CHECK:       scf.for
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: plain_center{{$}}
# CHECK:       scf.for
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: filled_end{{$}}
# CHECK:       scf.for
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: plain_end{{$}}
# CHECK:       scf.for
# CHECK-NOT:   scf.for
