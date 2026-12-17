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

import cudaq_pulse as pulse
import pytest
from cudaq_pulse._native import _cudaq_pulse_native as native
from cudaq_pulse.compiler import DEFAULT_PASSES

from tests import test_kept_retunes_as_written_out as retunes
from tests._tone_placement import misplaced, walked
from tests.test_tone_change_after_line_ready import POLICIES, _early, _past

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
    assert walked(module.site_tree()[1]) <= _WALK_LIMIT
    scheduled = _Scheduled(module)
    assert not _early(scheduled, {}), _early(scheduled, {})[:3]
    assert not _past(scheduled), _past(scheduled)[:3]


@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize(
    "body",
    [
        retunes.shift_wait_drive_shift_back,
        retunes.sync_with_a_line_late_from_the_round_before,
        retunes.held_back_beside_two_rounds,
        retunes.held_back_in_an_inner_loop,
        retunes.held_back_in_a_measured_branch,
        retunes.held_back_in_some_rounds,
    ],
    ids=lambda body: body.__name__,
)
def test_kept_retunes_pass_every_check_of_the_harness(body, policy):
    # Kept == written out, version 1 == version 2, nulls alike in both, and
    # no change early or past its pulse (tests/_tone_placement.py).
    qudits = retunes.TARGET.qudits[: body.__code__.co_argcount]
    found = misplaced(
        pulse.kernel(body),
        policy,
        retunes.TARGET,
        qudits,
        control_system=retunes.SYSTEM,
        passes=[p for p in DEFAULT_PASSES if p is not pulse.Pass.FUSE_PULSES],
    )
    assert not found, found
