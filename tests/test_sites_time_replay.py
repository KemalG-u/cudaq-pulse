# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Sites over time against a replay, with an independent reader's generator.

The generator, the replay of every run and the rules as the replay reads
them were written by an independent read of cudaq_pulse._sites_time
(exec probe read_probe.py), apart from the tests: programs that are
consistent as written (sites per path; kept loop bodies that undo their
moves), peeled loops, nesting to depth 3, measured ifs in loops, moves to
the same site, per-op shifts. Added since: readouts on the zone line
(rule 4 holds them too), and the refusals the module documents as
conservative.
"""

# The reader's code is kept as it was written (one name changed).
# ruff: noqa: B007, B905, E741

from __future__ import annotations

import random
import types

import pytest
from cudaq_pulse import _idle_windows
from cudaq_pulse._errors import CompilationError, UnsupportedError
from cudaq_pulse._sites_time import ZoneLine, confirm, segments

from tests import _seeds

ANY = -1
Q = (0, 1, 2)
NSITES = 6
ZONE = frozenset({4, 5})
LINES = [
    ("drive", 0),
    ("drive", 1),
    ("drive", 2),
    ("move", 0, "aod"),
    ("drive", (0, 1, 2), "rydberg"),
    ("readout", 0),
    ("move", 1, "slm"),
    ("drive", 1),  # line 7: drives qudit 1, sometimes with qudit 0's tone (line 0)
    ("readout", (0, 1, 2), "camera"),
]
AOD, RYD, RO0, SLM, D1B, CAM = 3, 4, 5, 6, 7, 8
ZONED = (RYD, CAM)
ZONES = {RYD: ZoneLine("z", ZONE, Q), CAM: ZoneLine("z", ZONE, Q)}
START = {0: 0, 1: 1, 2: 2}


class Gen:
    def __init__(self, rng, dense):
        self.rng = rng
        self.dense = dense
        self.budget = 14

    def t(self, shifts):
        r = self.rng
        start = r.randint(0, self.dense)
        dur = r.randint(1, 12)
        sh = []
        for p in shifts:
            x = r.random()
            sh.append(p if x < 0.7 else (p + r.randint(1, 6) if x < 0.9 else 0))
        return start, dur, sh

    def move(self, maps, shifts, definite_only):
        r = self.rng
        qs = sorted(r.sample(Q, r.randint(1, 2)))
        frm = []
        for q in qs:
            s = {m[q] for m in maps}
            if len(s) > 1:
                if definite_only:
                    return None
                frm.append(ANY)
            else:
                frm.append(next(iter(s)))
        # targets free in every map (not held by a qudit this move leaves in place)
        busy = {m[q] for m in maps for q in Q if q not in qs}
        free = [s for s in range(NSITES) if s not in busy]
        if len(free) < len(qs):
            return None
        to = []
        for q, f in zip(qs, frm):
            choices = [s for s in free if s not in to]
            if f != ANY and f in choices and r.random() < 0.15:
                to.append(f)  # a move that ends where it starts
            else:
                c = [s for s in choices if s != f] or choices
                to.append(r.choice(c))
        start, dur, sh = self.t(shifts)
        line = r.choice([AOD, SLM])
        node = ("move", None, line, -1, start, dur, sh, False, tuple(qs), tuple(frm), tuple(to))
        new = set()
        for m in maps:
            m2 = list(m)
            for q, s in zip(qs, to):
                m2[q] = s
            new.add(tuple(m2))
        return node, frozenset(new)

    def drive_or_readout(self, maps, shifts):
        r = self.rng
        line = r.choice([0, 1, 2, RYD, RYD, RO0, D1B, CAM])
        start, dur, sh = self.t(shifts)
        kind = "readout" if line in (RO0, CAM) else "drive"
        tone = line
        if line == D1B and r.random() < 0.5:
            tone = 0
        node = [kind, None, line, tone, start, dur, sh, False]
        if line in ZONED:
            reach = sorted({tuple(q for q in Q if m[q] in ZONE) for m in maps})
            node.append(tuple(reach))
        return tuple(node)

    def undo(self, moves, shifts):
        out = []
        for mv in reversed(moves):
            start, dur, sh = self.t(shifts)
            out.append(("move", None, mv[2], -1, start, dur, sh, False, mv[8], mv[10], mv[9]))
        return out

    def block(self, maps, shifts, in_loop, depth):
        """nodes, maps after; in a loop every move is undone at the block's end."""
        r = self.rng
        nodes = []
        moved = []
        for _ in range(r.randint(1, 4)):
            if self.budget <= 0:
                break
            self.budget -= 1
            x = r.random()
            if x < 0.17 and depth < 3:
                rounds = r.choice([1, 2, 2, 3, 3, 4])
                period = r.choice([0, 3, 8, 15, 25, 40])
                body, _ = self.block(maps, (*shifts, period), True, depth + 1)
                if not body:
                    continue
                if r.random() < 0.25 and rounds > 1:
                    # peeled: the first round written out, the rest kept
                    nodes += [
                        _shift_first(n, len(shifts)) for n in _strip_loop_level(body, len(shifts))
                    ]
                    nodes.append(("for", rounds - 1, _advance(body, len(shifts))))
                else:
                    nodes.append(("for", rounds, body))
            elif x < 0.3:
                a, ma = self.block(maps, shifts, in_loop, depth)
                b, mb = self.block(maps, shifts, in_loop, depth)
                nodes.append(("if", a, b))
                maps = ma | mb
            elif x < 0.62:
                got = self.move(maps, shifts, in_loop)
                if got is None:
                    continue
                node, maps = got
                nodes.append(node)
                moved.append(node)
            else:
                nodes.append(self.drive_or_readout(maps, shifts))
        if in_loop and moved:
            # interleave the undo moves with a drive or readout or two
            undo = self.undo(moved, shifts)
            for u in undo:
                if r.random() < 0.3:
                    nodes.append(self.drive_or_readout(maps, shifts))
                nodes.append(u)
                new = set()
                for m in maps:
                    m2 = list(m)
                    for q, s in zip(u[8], u[10]):
                        m2[q] = s
                    new.add(tuple(m2))
                maps = frozenset(new)
        return nodes, maps


def _strip_loop_level(body, level):
    return body


def _shift_first(node, level):
    # a node of the peeled first round: drop the loop's shift (round 0)
    if node[0] == "for":
        return ("for", node[1], [_drop(n, level) for n in node[2]])
    if node[0] == "if":
        return (
            "if",
            [_shift_first(n, level) for n in node[1]],
            [_shift_first(n, level) for n in node[2]],
        )
    return _drop(node, level)


def _drop(node, level):
    if node[0] == "for":
        return ("for", node[1], [_drop(n, level) for n in node[2]])
    if node[0] == "if":
        return ("if", [_drop(n, level) for n in node[1]], [_drop(n, level) for n in node[2]])
    sh = list(node[6])
    del sh[level]
    return (*node[:6], sh, *node[7:])


def _advance(body, level):
    # the kept rest: round k of the rest is round k+1 of the loop
    out = []
    for node in body:
        if node[0] == "for":
            out.append(("for", node[1], _advance(node[2], level)))
        elif node[0] == "if":
            out.append(("if", _advance(node[1], level), _advance(node[2], level)))
        else:
            out.append((*node[:4], node[4] + node[6][level], *node[5:]))
    return out


def runs(nodes, rounds=(), limit=3000):
    """Every run: list of executions (node, t0, t1), program order; the arm
    per execution of each if."""
    paths = [[]]
    for node in nodes:
        if node[0] == "for":
            for k in range(node[1]):
                subs = runs(node[2], (*rounds, k), limit)
                paths = [p + q for p in paths for q in subs]
                if len(paths) > limit:
                    raise OverflowError
        elif node[0] == "if":
            subs = runs(node[1], rounds, limit) + runs(node[2], rounds, limit)
            paths = [p + q for p in paths for q in subs]
            if len(paths) > limit:
                raise OverflowError
        else:
            t0 = node[4] + sum(k * s for k, s in zip(rounds, node[6]))
            paths = [p + [(node, t0, t0 + node[5])] for p in paths]
    return paths


def line_reach(node):
    out = set()
    for ln in (node[2], node[3]):
        if 0 <= ln < len(LINES) and LINES[ln][0] in ("drive", "readout") and ln not in ZONED:
            out.add(LINES[ln][1])
    return out


def violations(run, moving_ok):
    """The rules, from the module's docstring, every pair of executions."""
    sites = dict(START)
    ex = []  # (node, t0, t1, actual from per qudit, zone reach as written)
    for node, t0, t1 in run:
        if node[0] == "move":
            frm = tuple(sites[q] for q in node[8])
            for q, f, s in zip(node[8], node[9], node[10]):
                assert f == ANY or f == sites[q], (node, sites)
                sites[q] = s
            ex.append((node, t0, t1, frm, None))
        else:
            zr = {q for q in Q if sites[q] in ZONE} if node[2] in ZONED else None
            ex.append((node, t0, t1, None, zr))
    found = set()
    moves = [e for e in ex if e[0][0] == "move"]
    # 1: no drive/readout reaches a qudit in transit (strict overlap)
    for i, (n, a0, a1, _, zr) in enumerate(ex):
        if n[0] not in ("drive", "readout") or n[2] in moving_ok:
            continue
        reach = zr if zr is not None else line_reach(n)
        for m, b0, b1, frm, _ in moves:
            if set(m[8]) & reach and a0 < b1 and b0 < a1:
                kind = "transit"
                if n[2] in ZONED:
                    kind = (
                        "transit-zone-samesite"
                        if all(f == t for q, f, t in zip(m[8], frm, m[10]) if q in reach)
                        else "transit-zone"
                    )
                found.add(kind)
    # 3: one qudit's moves in run order
    for q in Q:
        mine = [e for e in moves if q in e[0][8]]
        for a, b in zip(mine, mine[1:]):
            if b[1] < a[2]:
                found.add("order")
    # 4: zone drive vs moves of candidates into/out of the zone (actual sites)
    for i, a in enumerate(ex):
        for j, b in enumerate(ex):
            if i >= j:
                continue
            for x, y, first_is_drive in ((a, b, True), (b, a, False)):
                if x[0][0] in ("drive", "readout") and x[0][2] in ZONED and y[0][0] == "move":
                    touch = any(
                        f != t and (f in ZONE or t in ZONE)
                        for q, f, t in zip(y[0][8], y[3], y[0][10])
                    )
                    if not touch:
                        continue
                    if first_is_drive:  # drive written first
                        if y[1] < x[2]:
                            found.add("zone")
                    else:  # move written first
                        if x[1] < y[2]:
                            found.add("zone")
    # 2: an arrival ends no sooner than each departure since the arrival before
    for s in range(NSITES):
        leaves = []
        for m, b0, b1, frm, _ in moves:
            arrives = any(t == s and f != s for f, t in zip(frm, m[10]))
            if arrives:
                if any(l is not m and e > b1 for l, e in leaves):
                    found.add("site")
                leaves = []
            if any(f == s and t != s for f, t in zip(frm, m[10])):
                leaves.append((m, b1))
    return found


def program(seed, dense):
    rng = random.Random(seed)
    g = Gen(rng, dense)
    maps = frozenset({(0, 1, 2)})
    tree, _ = g.block(maps, (), False, 0)
    moving_ok = set(rng.sample([0, 1, 2, RYD, RO0, D1B], rng.choice([0, 0, 0, 1, 2])))
    return tree, moving_ok


def numbered_runs(tree, choose):
    count = [0]

    def num(nodes):
        out = []
        for n in nodes:
            if n[0] == "for":
                out.append(("for", n[1], num(n[2])))
            elif n[0] == "if":
                k = count[0]
                count[0] += 1
                out.append(("if", k, num(n[1]), num(n[2])))
            else:
                out.append(n)
        return out

    def run(nodes, rounds):
        out = []
        for n in nodes:
            if n[0] == "for":
                for k in range(n[1]):
                    out += run(n[2], (*rounds, k))
            elif n[0] == "if":
                out += run(n[2] if choose(n[1], rounds) else n[3], rounds)
            else:
                t0 = n[4] + sum(k * s for k, s in zip(rounds, n[6]))
                out.append((n, t0, t0 + n[5]))
        return out

    return run(num(tree), ())


def my_segments(tree, start, choose):
    ex = numbered_runs(tree, choose)
    end = max((e[2] for e in ex), default=0)
    events = []
    for i, (n, t0, t1) in enumerate(ex):
        if n[0] == "move":
            events.append((t0, 1, i, "s", n, t0, t1))
            events.append((t1, 0, i, "e", n, t0, t1))
    events.sort(key=lambda e: (e[0], e[1], e[2]))
    at = dict(start)
    carried = {}
    out = []
    now = 0
    for t, _, _, what, n, t0, t1 in events:
        if t > now:
            out.append((now, t, dict(at), dict(carried)))
            now = t
        for q, s in zip(n[8], n[10]):
            if what == "s":
                carried[q] = (at.pop(q, ANY), s, n[2], t0, t1)
            else:
                carried.pop(q, None)
                at[q] = s
    if end > now:
        out.append((now, end, dict(at), dict(carried)))
    return out


def expected(tree, moving_ok):
    found = set()
    for run in runs(tree):
        found |= violations(run, moving_ok)
    return found


# The refusals the module documents as conservative: a departure from a
# site that depends on the path.
CONSERVATIVE = ("a site that depends on the path", "has left it")


_RULES_SEEDS = list(range(20))


@pytest.mark.parametrize("seed", _RULES_SEEDS)
def test_rules_against_every_run(seed):
    tree, moving_ok = program(seed, [20, 50, 120][seed % 3])
    try:
        wanted = expected(tree, moving_ok)
    except OverflowError:
        pytest.skip("more than 3000 runs")
    try:
        confirm(LINES, tree, zones=ZONES, reaches_moving=moving_ok)
    except CompilationError as e:
        assert wanted or any(c in str(e) for c in CONSERVATIVE), (seed, str(e))
    else:
        assert not wanted, (seed, sorted(wanted))


@pytest.mark.level3
def test_rules_against_every_run_at_every_seed():
    _seeds.every_seed(test_rules_against_every_run, range(3000), keep="_RULES_SEEDS")


_SEGMENTS_SEEDS = list(range(20))


@pytest.mark.parametrize("seed", _SEGMENTS_SEEDS)
def test_segments_against_every_choice_of_arms(seed):
    tree, _ = program(seed, [20, 50, 120][seed % 3])
    try:
        confirm(LINES, tree, zones=ZONES)
    except (CompilationError, UnsupportedError):
        return
    for c in range(4):

        def choose(branch, rounds, salt=seed * 31 + c):
            return random.Random(str((salt, branch, rounds))).random() < 0.5

        mine = my_segments(tree, START, choose)
        assert list(segments(tree, START, choose)) == mine, (seed, c)


@pytest.mark.level3
def test_segments_against_every_choice_of_arms_at_every_seed():
    _seeds.every_seed(
        test_segments_against_every_choice_of_arms,
        range(1500),
        keep="_SEGMENTS_SEEDS",
    )


def _relabel(tree):
    # For idle replacement: zone lines become qudit 0's line, the second
    # drive line of qudit 1 its own; move lines keep their places.
    m = {AOD: 3, SLM: 5, RYD: 0, RO0: 4, D1B: 1, CAM: 4}
    out = []
    for n in tree:
        if n[0] == "for":
            out.append(("for", n[1], _relabel(n[2])))
        elif n[0] == "if":
            out.append(("if", _relabel(n[1]), _relabel(n[2])))
        else:
            line = m.get(n[2], n[2])
            tone = m.get(n[3], n[3]) if n[3] >= 0 else n[3]
            kind = "readout" if line == 4 else n[0]
            out.append((kind, n[1], line, tone, *n[4:8], *(n[8:] if n[0] == "move" else ())))
    return out


def _numbers(tree, counter):
    out = []
    for n in tree:
        if n[0] == "for":
            out.append(("for", n[1], _numbers(n[2], counter)))
        elif n[0] == "if":
            out.append(("if", _numbers(n[1], counter), _numbers(n[2], counter)))
        else:
            counter[0] += 1
            out.append((n[0], counter[0], *n[2:]))
    return out


class _Tree:
    def __init__(self, lines, tree):
        self.found = (lines, tree)

    def site_tree(self):
        return self.found


_TRANSIT_SEEDS = list(range(20))


@pytest.mark.parametrize("seed", _TRANSIT_SEEDS)
def test_no_idle_part_left_to_fill_holds_a_transit(seed):
    lines = [("drive", 0), ("drive", 1), ("drive", 2), ("move", 0), ("readout", 0), ("move", 1)]
    rng = random.Random(seed)
    orig, _ = Gen(rng, 60).block(frozenset({(0, 1, 2)}), (), False, 0)
    try:
        confirm(LINES, orig, zones=ZONES)
    except (CompilationError, UnsupportedError):
        return
    tree = _numbers(_relabel(orig), [0])
    read_lines, items = _idle_windows.read(_Tree(lines, tree))
    found = _idle_windows.gaps(read_lines, items)
    try:
        every = runs(tree)
    except OverflowError:
        return
    transits = {q: set() for q in Q}
    for run in every:
        for node, t0, t1 in run:
            if node[0] == "move":
                for q in node[8]:
                    transits[q].add((t0, t1))
    rule = types.SimpleNamespace(leading=True, trailing=True)
    for q, gaps in found.items():
        for gap in gaps:
            for execution in gap.executions:
                for a, b in execution.idle():
                    hit = [(t0, t1) for t0, t1 in transits[q] if a < t1 and t0 < b]
                    if hit:
                        why = _idle_windows.kept(gap, (a, b), rule, [], True)
                        assert why is not None, (seed, q, (a, b), hit)


@pytest.mark.level3
def test_no_idle_part_left_to_fill_holds_a_transit_at_every_seed():
    _seeds.every_seed(
        test_no_idle_part_left_to_fill_holds_a_transit,
        range(4000),
        keep="_TRANSIT_SEEDS",
    )
