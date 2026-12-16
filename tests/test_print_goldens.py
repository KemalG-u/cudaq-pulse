# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The drawn prints match their golden text in tests/prints/.

Each case of tests/_print_cases.py prints with Unicode and with ASCII
characters, at 80 and at 120 columns. After a deliberate change to a
drawing, ``python tools/print-goldens.py`` writes the files again; review
their diff as the change a reader sees.
"""

from __future__ import annotations

from functools import cache
from typing import Any

import pytest

from tests._print_cases import CASES, VARIANTS, golden, printed


@cache
def _built(case: str) -> Any:
    return CASES[case]()


@pytest.mark.parametrize("variant", list(VARIANTS))
@pytest.mark.parametrize("case", list(CASES))
def test_a_drawing_prints_as_its_golden_text(case, variant):
    path = golden(case, variant)
    assert path.exists(), f"no golden {path.name}: run python tools/print-goldens.py {case}"
    text = printed(_built(case), variant)
    assert text == path.read_text(encoding="utf-8"), (
        f"{case} prints differently ({variant}); if that is intended, run "
        f"python tools/print-goldens.py {case} and review the diff"
    )
    width = int(variant.rsplit("-", 1)[1])
    lines = text.splitlines()
    assert all(len(line) <= width for line in lines)
    assert len(lines) <= 61
    if variant.startswith("ascii"):
        assert text.isascii()
