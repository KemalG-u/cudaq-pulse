# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Refuse a pytest that checks the text of the IR.

The IR's text is checked in lit, by FileCheck: a pass on an .mlir file in
test/, and a program the frontend builds in test/Python, a script that
prints its IR (``# RUN: %python %s | FileCheck %s``). A test under tests/
that matches or counts IR text is refused:

- an ``assert`` that holds a string of IR: an op name (``"scf.for"``,
  ``"pulse.drive "``), an attribute (``"start_cycles = 64"``), a value
  (``"%arg0"``) or a dialect type (``"!pulse.tone"``);
- anywhere in the test, such a string looked for in text: ``"scf.for" in
  text``, ``text.count("pulse.call @")``, ``re.findall(r"scf\\.for ", text)``.

Comparing two modules whole (two traces that must be the same program) is
no check of the IR's text, and the golden corpus of the frontend
(tests/kernel/test_ir_golden.py) is its own check: neither is refused.

The tests that did so when this check came are listed in
tools/ir-asserts-allowlist.txt, as ``file::test``; the list only shrinks.
An entry whose test no longer checks IR text, or no longer exists, is an
error too, so the list is cut as each test moves to lit.

    python tools/check-ir-asserts.py [--write-allowlist]
"""

from __future__ import annotations

import argparse
import ast
import re
import sys
from collections.abc import Iterator
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TESTS = ROOT / "tests"
ALLOWLIST = ROOT / "tools" / "ir-asserts-allowlist.txt"
# Its own check of the IR (a golden file per corpus kernel), and the tests
# of the pages, whose text names ops as prose does.
EXEMPT = {"tests/kernel/test_ir_golden.py"}
EXEMPT_PREFIXES = ("tests/test_docs_", "tests/test_tutorials", "tests/test_calibrations_page")

# The dialects of this project, whose ops and attributes are named in its
# sources (`pulse.drive`, `pulse.max_cycles`), and upstream dialects (with
# `classical`, whose names Python does not use), any lower-case name after
# whose prefix is an op.
_OWN = ("pulse", "simulation", "qop", "cudm")
_UPSTREAM = (
    "classical",
    "scf",
    "func",
    "arith",
    "llvm",
    "ub",
    "cf",
    "math",
    "builtin",
    "memref",
    "tensor",
)


def _mnemonics() -> frozenset[str]:
    """The names of this project's ops and attributes, from the .td files
    (`Op<"drive"`) and the C++ (`"pulse.max_cycles"`)."""
    names = set()
    sources = ROOT / "core" / "mlir"
    for path in sources.rglob("*"):
        if path.suffix == ".td":
            text = path.read_text("utf-8")
            names.update(re.findall(r'Op<(?:\w+,\s*)?"([a-z_][a-z0-9_]*)"', text))
        elif path.suffix in (".cpp", ".h", ".td"):
            text = path.read_text("utf-8", errors="replace")
        else:
            continue
        names.update(re.findall(rf'"(?:{"|".join(_OWN)})\.([a-z_][a-z0-9_]*)"', text))
    # Also names of the Python API (pulse.quantum_system(...)): as IR they
    # are attributes, written with their `=`.
    return frozenset(names - {"quantum_system", "control_system"})


_MNEMONICS = _mnemonics()
# A dialect name, a dot (or an escaped one) and a lower-case name, not a
# Python call of it: `pulse.drive ` or `scf\\.for`, never `pulse.drive(`.
_NAME = re.compile(
    rf"(?<![\w.])({'|'.join(_OWN + _UPSTREAM)})\\?\.([a-z][a-z0-9_]*)(?![\w('])(\s*=)?"
)
IR_TEXT = re.compile(
    "|".join(
        [
            # A scheduled op's timing, as printed.
            r"\b(?:start|duration|period|submit)_cycles(?:\s*=|\\s)",
            # An SSA value.
            r"(?:^|[\s(,\[=])%(?:arg|c|cst|\d|[a-z_]+\d)",
            # A dialect type or attribute.
            rf"[!#](?:{'|'.join(_OWN)})\.",
            r"\bunrealized_conversion_cast\b",
            r"\biter_args\(",
        ]
    )
)


def is_ir_text(text: str) -> bool:
    """Whether *text* holds a piece of printed IR."""
    if IR_TEXT.search(text):
        return True
    for dialect, name, attribute in _NAME.findall(text):
        if dialect in _UPSTREAM or name in _MNEMONICS or attribute:
            return True
    return False


_REGEX_CALLS = {"search", "match", "fullmatch", "findall", "finditer", "sub", "subn", "split"}


def _strings(node: ast.AST) -> Iterator[str]:
    """The string constants in *node*, f-strings' literal parts included."""
    for child in ast.walk(node):
        if isinstance(child, ast.Constant) and isinstance(child.value, str):
            yield child.value


def _ir(node: ast.AST | None) -> bool:
    return node is not None and any(is_ir_text(s) for s in _strings(node))


def _looks_for_ir(node: ast.AST) -> bool:
    """Whether *node* looks for IR text in a string: ``"x" in text``,
    ``text.count("x")``, ``text.index("x")``, ``re.findall("x", text)``."""
    if isinstance(node, ast.Compare):
        return any(isinstance(op, (ast.In, ast.NotIn)) for op in node.ops) and _ir(node.left)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
        name = node.func.attr
        if name in {"count", "index", "find", "rfind", "startswith", "endswith", "split"}:
            return bool(node.args) and _ir(node.args[0])
        if name in _REGEX_CALLS and isinstance(node.func.value, ast.Name):
            return node.func.value.id == "re" and bool(node.args) and _ir(node.args[0])
    return False


def offenders(path: Path) -> list[str]:
    """The tests of *path* that check IR text, as ``Class::test`` or ``test``."""
    tree = ast.parse(path.read_text(encoding="utf-8"), str(path))
    found = []

    def visit(body: list[ast.stmt], prefix: str) -> None:
        for node in body:
            if isinstance(node, ast.ClassDef) and node.name.startswith("Test"):
                visit(node.body, f"{prefix}{node.name}::")
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and (
                node.name.startswith("test")
            ):
                if any(
                    (isinstance(n, ast.Assert) and _ir(n.test)) or _looks_for_ir(n)
                    for n in ast.walk(node)
                ):
                    found.append(prefix + node.name)

    visit(tree.body, "")
    return found


def scan() -> list[str]:
    entries = []
    for path in sorted(TESTS.rglob("test_*.py")):
        rel = path.relative_to(ROOT).as_posix()
        if rel in EXEMPT or rel.startswith(EXEMPT_PREFIXES):
            continue
        entries += [f"{rel}::{name}" for name in offenders(path)]
    return entries


def _allowlist() -> list[str]:
    if not ALLOWLIST.exists():
        return []
    lines = ALLOWLIST.read_text(encoding="utf-8").splitlines()
    return [line.strip() for line in lines if line.strip() and not line.startswith("#")]


_HEADER = """\
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# The pytests that check IR text, which tools/check-ir-asserts.py lets pass
# until they move to lit (test/, test/Python). One `file::test` a line. The
# list only shrinks: a test that moves goes from it, and a new one is never
# added (write it as a lit test).
"""


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--write-allowlist",
        action="store_true",
        help="write today's offenders to the allowlist (only to cut it: review the diff)",
    )
    args = parser.parse_args(argv)
    found = scan()
    if args.write_allowlist:
        ALLOWLIST.write_text(_HEADER + "".join(f"{e}\n" for e in found), encoding="utf-8")
        print(f"{ALLOWLIST.relative_to(ROOT)}: {len(found)} entries")
        return 0
    allowed = _allowlist()
    errors = []
    seen = set()
    for entry in allowed:
        if entry in seen:
            errors.append(f"{entry}: listed twice in {ALLOWLIST.name}")
        seen.add(entry)
    for entry in found:
        if entry not in seen:
            errors.append(
                f"{entry}: checks IR text in pytest; check it with FileCheck in a lit "
                "test instead (an .mlir file in test/, or a script in test/Python)"
            )
    current = set(found)
    for entry in allowed:
        if entry not in current:
            errors.append(
                f"{entry}: in {ALLOWLIST.name} but checks no IR text (or is gone); remove its line"
            )
    for error in errors:
        print(error, file=sys.stderr)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
