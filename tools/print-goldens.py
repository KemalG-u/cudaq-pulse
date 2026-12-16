# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Write the golden prints of tests/prints/ again, after a deliberate change
to how an object prints.

Usage: python tools/print-goldens.py [CASE ...] [--check]

The cases and the four ways each prints (Unicode and ASCII, at 80 and 120
columns) are in tests/_print_cases.py. With no CASE, every case is written.
With --check, write nothing and exit 1 if a file is missing or differs.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT / "tests"))

import _print_cases as cases  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("case", nargs="*", help="cases to write (default: all)")
    parser.add_argument("--check", action="store_true", help="write nothing; exit 1 on a change")
    args = parser.parse_args()
    unknown = sorted(set(args.case) - set(cases.CASES))
    if unknown:
        parser.error(f"unknown cases {', '.join(unknown)}; the cases are {', '.join(cases.CASES)}")
    stale = []
    cases.GOLDENS.mkdir(exist_ok=True)
    for name in args.case or list(cases.CASES):
        obj = cases.CASES[name]()
        for variant in cases.VARIANTS:
            path = cases.golden(name, variant)
            text = cases.printed(obj, variant)
            if path.exists() and path.read_text(encoding="utf-8") == text:
                continue
            stale.append(path)
            if not args.check:
                path.write_text(text, encoding="utf-8")
    for path in stale:
        print(f"{'differs' if args.check else 'wrote'}: {path.relative_to(_ROOT)}")
    return 1 if args.check and stale else 0


if __name__ == "__main__":
    sys.exit(main())
