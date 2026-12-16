# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Random-seed sweeps: a few fixed seeds in CI, every seed at night.

A test that checks generated programs, one per seed, runs a fixed list of
seeds as its own cases, about 20 (the seeds a past bug was found with among
them), and beside it one level 3 case that runs the test at every seed of
the sweep, as the nightly run does (CONTRIBUTING.md, Test levels)::

    _RULES_SEEDS = [*range(20)]

    @pytest.mark.parametrize("seed", _RULES_SEEDS)
    def test_rules_against_every_run(seed): ...

    @pytest.mark.level3
    def test_rules_against_every_run_at_every_seed():
        _seeds.every_seed(test_rules_against_every_run, range(3000), keep="_RULES_SEEDS")

The level 3 case runs every seed even after one fails and then fails,
naming each failing seed, its error, the command that replays it, and the
list to add it to so that CI runs it from then on.
"""

from __future__ import annotations

import itertools
import os
import shlex
import traceback
from collections.abc import Callable, Iterable

import pytest

#: Set to a seed, or seeds separated by commas, a level 3 sweep runs only
#: those: the replay of a seed the nightly run found failing.
ONLY = "CUDAQ_PULSE_SEEDS"
#: The failing seeds a report shows with their errors; it names all of them.
_SHOWN = 10


def _only() -> set[int] | None:
    text = os.environ.get(ONLY, "").strip()
    if not text:
        return None
    return {int(part) for part in text.split(",") if part.strip()}


def every_seed(
    check: Callable[..., object],
    seeds: Iterable[int],
    *,
    keep: str,
    over: dict[str, Iterable[object]] | None = None,
    monkeypatch: bool = False,
    **fixtures: object,
) -> None:
    """Call ``check(seed=seed, **fixtures)`` for each seed, with each
    combination of the values *over* gives the test's other parameters, and
    fail once at the end with every seed that failed. *keep* names the test
    file's list of fixed seeds. With *monkeypatch*, each call gets a
    ``monkeypatch`` of its own, undone after it, so that a seed that fails
    halfway leaves nothing patched for the next."""
    only = _only()
    test = os.environ.get("PYTEST_CURRENT_TEST", "").rsplit(" ", 1)[0]
    path = test.split("::", 1)[0]
    names = list(over or {})
    failed: dict[int, list[str]] = {}
    ran = 0
    for seed in seeds:
        if only is not None and seed not in only:
            continue
        for values in itertools.product(*(over or {}).values()):
            params = dict(zip(names, values, strict=True))
            ran += 1
            try:
                with pytest.MonkeyPatch.context() as patch:
                    given = {**fixtures, "monkeypatch": patch} if monkeypatch else fixtures
                    check(seed=seed, **params, **given)
            except pytest.skip.Exception:
                continue
            except (Exception, pytest.fail.Exception) as error:
                text = " ".join("".join(traceback.format_exception_only(error)).split())
                where = "".join(f"{k}={v!r} " for k, v in params.items())
                failed.setdefault(seed, []).append(f"{where}{text[:400]}")
    if only is not None and not ran:
        pytest.skip(f"{ONLY}={','.join(map(str, sorted(only)))}: no seed of this sweep")
    if not failed:
        return
    lines = [f"{len(failed)} seeds failed: {', '.join(map(str, failed))}"]
    for seed, errors in itertools.islice(failed.items(), _SHOWN):
        lines.append(f"seed {seed}:")
        lines.extend(f"    {error}" for error in errors)
    if len(failed) > _SHOWN:
        lines.append(f"(the errors of the other {len(failed) - _SHOWN} are not shown)")
    first = next(iter(failed))
    lines.append(f"replay one: {ONLY}={first} python -m pytest {shlex.quote(test)}")
    lines.append(f"keep it in CI: add the seed to {keep} in {path}")
    pytest.fail("\n".join(lines), pytrace=False)
