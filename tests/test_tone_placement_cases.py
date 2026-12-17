# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Scheduled programs in tests/tone_placement_cases: under every policy each
tone change starts no earlier than its line and its tone are free, and no
later than the next drive or readout of its tone.

s686 and s1312 come from generated programs whose copy, with its loops'
rounds walked one by one, started a tone change before the previous op of
its tone (s1312 at cycle 504 against about 3.19 million)."""

from __future__ import annotations

from pathlib import Path

import pytest
from cudaq_pulse._native import _cudaq_pulse_native as native

from tests.test_tone_change_after_line_ready import POLICIES, _early, _past
from tests.test_tone_change_late_lines import _walked

_CASES = Path(__file__).parent / "tone_placement_cases"
# The limits each program was generated with; the rcp policies take them.
_LIMITS = {
    "s686": {"max_drives": 2, "max_readouts": 2, "switch_penalty": 1},
    "s1312": {"max_drives": 2, "max_readouts": 1, "switch_penalty": 1},
}
# The rounds the checks write out, past which a program is not checked.
_WALK_LIMIT = 3_000_000


class _Scheduled:
    def __init__(self, module):
        self._module = module


@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("case", sorted(_LIMITS))
def test_no_tone_change_before_its_line_or_past_its_pulse(case, policy):
    module = native.MLIRPipeline().parse_to_module((_CASES / f"{case}.mlir").read_text())
    module.schedule(policy, **(_LIMITS[case] if "rcp" in policy else {}))
    module.run_passes(["pulse-verify"])
    assert _walked(module.site_tree()[1]) <= _WALK_LIMIT
    scheduled = _Scheduled(module)
    assert not _early(scheduled, {}), _early(scheduled, {})[:3]
    assert not _past(scheduled), _past(scheduled)[:3]
