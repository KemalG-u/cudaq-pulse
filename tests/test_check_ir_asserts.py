# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""tools/check-ir-asserts.py refuses a pytest that checks IR text, and lets
a comparison of whole modules and a check of an error message pass."""

import importlib.util
import textwrap
from pathlib import Path

import pytest

_TOOL = Path(__file__).resolve().parents[1] / "tools" / "check-ir-asserts.py"
pytestmark = pytest.mark.skipif(not _TOOL.exists(), reason="needs the source tree's tools/")


def _tool():
    spec = importlib.util.spec_from_file_location("check_ir_asserts", _TOOL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_REFUSED = {
    "contains": 'assert "scf.for" in k.mlir()',
    "count": 'assert k.mlir().count("pulse.call @") == 3',
    "timing": 'assert "start_cycles = 64 : i64" in text',
    "value": 'assert "%arg0" not in text',
    "type": 'assert text.count("!pulse.measurement") == 1',
    "function": 'assert "func.func @main" in text',
    "regex": 'loops = re.findall(r"scf\\.for [^\\n]*", text)\nassert len(loops) == 2',
    "found before": 'n = text.count("= pulse.drive ")\nassert n == 2',
    "attribute": 'assert "pulse.max_cycles" not in text',
}

_PASSED = {
    "whole modules": "assert a.mlir() == b.mlir()",
    "an error": 'assert "pulse.round_duration(line, 0.3 * pulse.ns)" in str(error)',
    "a python name": 'assert "pulse.compile" in page',
    "no ir": "assert k.schedule[0].start_cycles == 64",
}


def _offenders(tmp_path, body):
    path = tmp_path / "test_x.py"
    path.write_text("import re\n\n\ndef test_x():\n" + textwrap.indent(body, "    ") + "\n")
    return _tool().offenders(path)


@pytest.mark.parametrize("body", _REFUSED.values(), ids=_REFUSED.keys())
def test_a_check_of_ir_text_is_refused(body, tmp_path):
    assert _offenders(tmp_path, body) == ["test_x"]


@pytest.mark.parametrize("body", _PASSED.values(), ids=_PASSED.keys())
def test_what_is_not_a_check_of_ir_text_passes(body, tmp_path):
    assert _offenders(tmp_path, body) == []


def test_a_test_in_a_class_is_named_with_it(tmp_path):
    path = tmp_path / "test_x.py"
    path.write_text('class TestA:\n    def test_b(self):\n        assert "scf.if" in t\n')
    assert _tool().offenders(path) == ["TestA::test_b"]


def test_the_suite_checks_no_more_ir_text_than_the_allowlist_holds():
    tool = _tool()
    found = tool.scan()
    allowed = tool._allowlist()
    assert sorted(set(found) - set(allowed)) == []
    assert sorted(set(allowed) - set(found)) == []
