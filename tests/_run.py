# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run pytest, then run the tests that failed once more.

``python tests/_run.py ARGS...`` runs ``python -m pytest ARGS...``. When tests
fail (exit status 1), it runs only those again, in a fresh process
(``--last-failed``), and its result is the second run's: a test that failed
from timing or order noise passes the second time, and a test that fails
twice still fails the run. A collection or usage error (any other status) is
not run again.

A brittle test can also be marked ``@pytest.mark.quarantine``: it still runs
and is reported, but its failure never fails the run (tests/conftest.py).

Only the standard library is imported: CI runs this from a wheel's copy of
the tests (tests/_sources.py) as from the checkout.
"""

from __future__ import annotations

import subprocess
import sys

# pytest's status when tests ran and some failed.
TESTS_FAILED = 1


def main(argv: list[str]) -> int:
    pytest = [sys.executable, "-m", "pytest", *argv]
    first = subprocess.call(pytest)
    if first != TESTS_FAILED:
        return first
    print("\n=== tests/_run.py: running the failed tests once more ===\n", flush=True)
    return subprocess.call([*pytest, "--last-failed", "--last-failed-no-failures", "none"])


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
