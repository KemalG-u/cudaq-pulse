# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck --strict-whitespace %s

# A drive at another line's tone, at another transition's tone, and at the
# tones of a model whose default transition is (1, 2). Replaces, from
# tests/kernel/test_line_tones.py:
#   test_another_line_s_tone_retunes_a_drive
#   test_another_transition_s_tone_starts_at_its_frequency
#   test_the_default_transition_comes_from_the_model
# As the suite does, the process quantum system is the ladder of 8192 qudits.

import os
import sys
from pathlib import Path
from typing import ClassVar

import cudaq_pulse as pulse
from cudaq_pulse.quantum_systems import PhysicalQudit, SimulationModel
from cudaq_pulse.quantum_systems._registry import ENV_VAR, register_quantum_system

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tests._handles import Q, ladder_target  # noqa: E402

register_quantum_system("ladder", lambda arg: ladder_target(int(arg) if arg else 64))
os.environ[ENV_VAR] = "ladder:8192"
os.environ.setdefault("CUDAQ_PULSE_VERIFY", "1")


def case(name, text):
    print(f"// CASE: {name}")
    print(text)


# d0 drives at d1's tone, which d1's drive then continues from.
@pulse.kernel
def by_keyword(q0, q1):
    d0 = get_drive_line(q0)
    d1 = get_drive_line(q1)
    drive(d0, square(40, 0.1), tone=d1.tone)
    drive(d1, square(40, 0.1))


case("by_keyword", pulse.compile(by_keyword).lower(Q[0], Q[1]).mlir())
# CHECK-LABEL: // CASE: by_keyword{{$}}
# CHECK-DAG:   pulse.drive %line, %2, %tone_2{{ }}
# CHECK-DAG:   pulse.drive %line_1, %3, %updated_tone{{ }}


# One tone made, once, for the (1, 2) transition: Q[0] is at 5 GHz with an
# anharmonicity of -300 MHz.
@pulse.kernel
def second(q):
    d = get_drive_line(q)
    drive(d, square(40, 0.1))
    drive(d, square(40, 0.1), tone=d.tones[(1, 2)])
    shift_phase(d.tones[(1, 2)], 0.25)
    drive(d, square(40, 0.1), tone=d.tones[(1, 2)])


text = pulse.compile(second).lower(Q[0]).mlir()
for label in ("one_tone", "tone_type", "values"):
    case(f"second_{label}", text)
# One line makes a tone.
# CHECK-LABEL: // CASE: second_one_tone{{$}}
# CHECK:       {{^.*= pulse\.tone .*$}}
# CHECK-NOT:   = pulse.tone{{ }}
# That line makes it of two f64.
# CHECK-LABEL: // CASE: second_tone_type{{$}}
# CHECK:       {{^.*(= pulse\.tone .*f64, f64 -> !pulse\.tone|f64, f64 -> !pulse\.tone.*= pulse\.tone ).*$}}
# CHECK-LABEL: // CASE: second_values{{$}}
# CHECK-DAG:   4.700000e+09
# CHECK-DAG:   frame_phase_offset = 2.500000e-01


class _UpperQudit(SimulationModel):
    """A model whose lines' own tones drive levels 1 and 2."""

    levels: ClassVar[int] = 3
    default_transition: ClassVar[tuple[int, int]] = (1, 2)


# (1, 2) is the line's own tone; (0, 1) is made, at the model's evenly
# spaced 0-1 frequency.
@pulse.kernel
def both(q):
    d = get_drive_line(q)
    drive(d, square(40, 0.1), tone=d.tones[(1, 2)])
    drive(d, square(40, 0.1), tone=d.tones[(0, 1)])


dev = pulse.quantum_system(
    name="tones-test",
    qudits={0: PhysicalQudit(0, 5.0e9, 50.0, 30.0, anharmonicity_hz=-200e6)},
    model=_UpperQudit,
)
text = pulse.compile(both).lower(dev.qudits[0]).mlir()
case("upper_one_tone", text)
case("upper_values", text)
# CHECK-LABEL: // CASE: upper_one_tone{{$}}
# CHECK:       {{^.*= pulse\.tone .*$}}
# CHECK-NOT:   = pulse.tone{{ }}
# CHECK-LABEL: // CASE: upper_values{{$}}
# CHECK-DAG:   5.000000e+09
# CHECK-DAG:   pulse.drive %line, %1, %tone{{ }}
