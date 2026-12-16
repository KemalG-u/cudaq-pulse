"""Consistency fuzz: v1 vs expanded v2, kept vs written out, check vs export.

python -m _tc_read.fuzz1 FIRST LAST OUT.jsonl
One JSON line per seed: the rows of each export (for a main/branch diff)
and the problems found.
"""

from __future__ import annotations

import json
import math
import sys
import traceback

import cudaq_pulse as pulse
from cudaq_pulse.compiler import DEFAULT_PASSES
from cudaq_pulse.controller import ControllerLimitError

from _tc_read.gen import program
from tests._handles import ladder_target

HEADER = "import cudaq_pulse as pulse\nfrom cudaq_pulse.ops import *\nfrom cudaq_pulse.ops import set_phase, set_frequency, shift_frequency\n"
NO_TONE = ["play", "readout", "wait", "sync", "branch", "loop"]
VALUES = (1e5, -3.7e4)
PASSES = [p for p in DEFAULT_PASSES if p is not pulse.Pass.FUSE_PULSES]
SYS = {c: ladder_target(2, clock_ghz=c) for c in (1.0, 2.0)}


def lower(src, clock, threshold, supports, values=VALUES):
    scope = {}
    exec(HEADER + src, scope)
    t = SYS[clock]
    c = pulse.compile(
        pulse.kernel(scope["k"], unroll_threshold=threshold),
        control_system=pulse.ControlSystem(
            controllers=[pulse.Controller(drive_lines=[0, 1], readout_lines=[0, 1], supports=supports)]
        ),
        quantum_system=t,
        passes=PASSES,
    )
    return c, c.lower(*t.qudits[:2], *values)


def v1rows(low):
    out = {}
    for e in low.export_to_controller(version=1)["events"]:
        if e["kind"] in ("drive", "readout"):
            out.setdefault((e["start_cycles"], e["line"], e["kind"]), []).append((e.get("frequency_hz"), e.get("phase_rad")))
    return {k: sorted(v, key=lambda x: x[0] or 0.0) for k, v in out.items()}


def v2rows(low):
    out = {}

    def walk(events, offset, steps):
        for e in events:
            if e["kind"] == "loop":
                first = e.get("first_iteration", 0)
                for k in range(e["trips"]):
                    walk(e["body"], offset + k * e["period_cycles"], (*steps, k))
            elif e["kind"] in ("play", "readout"):
                for tone in e.get("tones") or ():
                    ph = tone.get("phase_rad")
                    fr = tone.get("frequency_hz")
                    for k, st in zip(steps, tone.get("phase_step_rad") or (), strict=False):
                        ph = None if ph is None or st is None else ph + k * st
                    fsteps = tone.get("frequency_step_hz") or ()
                    for k, st in zip(steps, fsteps, strict=False):
                        fr = None if fr is None or st is None else fr + k * st
                    kind = "drive" if e["kind"] == "play" else "readout"
                    out.setdefault((e["start_cycles"] + offset, e["line"], kind), []).append((fr, ph))
                    break

    walk(low.export_to_controller(version=2)["events"], 0, ())
    return {k: sorted(v, key=lambda x: x[0] or 0.0) for k, v in out.items()}


def ph_eq(a, b, tol=1e-6):
    return abs(math.remainder(a - b, 2 * math.pi)) <= tol


def fr_eq(a, b):
    return abs(a - b) <= 1e-3


def compare(name, x, y, problems, strict_keys=True):
    """x is the reference; problems where both known and differ, or y knows what x does not."""
    if strict_keys and set(x) != set(y):
        problems.append(f"{name}: keys differ {sorted(set(x) ^ set(y))[:4]}")
        return
    for key in sorted(set(x) & set(y)):
      if len(x[key]) != len(y[key]):
        problems.append(f"{name}: count {key}")
        continue
      for (fx, px), (fy, py) in zip(x[key], y[key]):
        if fx is not None and fy is not None and not fr_eq(fx, fy):
            problems.append(f"{name}: freq {key} {fx} vs {fy}")
        if px is not None and py is not None and not ph_eq(px, py):
            problems.append(f"{name}: phase {key} {px} vs {py}")
        if px is None and py is not None:
            problems.append(f"{name}: second knows {key} phase {py}")


def truth(low, name, rec, paths=16, rows=None):
    import random as _r
    from _tc_read.truth import Path
    text = low.mlir()
    lines = low.export_to_controller(version=1)["lines"]
    rows = v1rows(low) if rows is None else rows
    rng = _r.Random(rec["seed"])
    bad = 0
    for k in range(paths):
        mode = k % 4
        choose = (lambda: True) if mode == 0 else (lambda: False) if mode == 1 else (lambda: rng.random() < 0.5)
        path = Path(text, lines, choose)
        got = path.run()
        if path.overlap:
            rec.setdefault("overlap", []).append(name)
        for key, (f, ph) in got.items():
            if key not in rows:
                rec.setdefault("truth_missing", []).append([name, list(key)])
                continue
            cands = [(ef, ep) for ef, ep in rows[key] if ef is None or fr_eq(ef, f)]
            if not cands:
                rec["problems"].append(f"truth {name}: freq {key} export {rows[key]} truth {f}")
                bad += 1
            elif not any(ep is None or ph_eq(ep, ph) for _, ep in cands):
                rec["problems"].append(f"truth {name}: phase {key} export {rows[key]} truth {ph} path {k}")
                bad += 1
            if bad > 6:
                return


def ser(rows):
    return sorted([list(k) + [None if v[0] is None else round(v[0], 3), None if v[1] is None else round(math.remainder(v[1], 2 * math.pi), 6)] for k, vs in rows.items() for v in vs], key=str)


def one(seed):
    src, clock = program(seed)
    rec = {"seed": seed, "problems": []}
    p = rec["problems"]
    try:
        _, kept = lower(src, clock, 0, None)
        k1 = v1rows(kept)
        k2 = v2rows(kept)
        rec["kept_v1"] = ser(k1)
        rec["kept_v2"] = ser(k2)
        compare("v1~v2", k1, k2, p)
        truth(kept, "kept", rec)
        truth(kept, "kept_v2", rec, rows=k2)
        _, wo = lower(src, clock, 10**7, None)
        w1 = v1rows(wo)
        rec["wo_v1"] = ser(w1)
        truth(wo, "wo", rec)
        if set(w1) == set(k1):
            # Same drive schedule: a phase known kept is the written-out one.
            for key in k1:
              for (fk, pk), (fw, pw) in zip(k1[key], w1[key]):
                if pk is not None and pw is not None and not ph_eq(pk, pw):
                    rec.setdefault("kept_vs_wo", []).append([list(key), pk, pw])
                if pk is not None and pw is None:
                    rec.setdefault("kept_knows_more", []).append(list(key))
        else:
            rec["schedules_differ"] = True
        # The lacking controller: lower() accepts only if every tone is known.
        try:
            _, lack = lower(src, clock, 0, NO_TONE)
            rec["lack_lower"] = "ok"
            l1 = v1rows(lack)
            if any(v[0] is None or v[1] is None for vs in l1.values() for v in vs):
                p.append("lack: lower ok but v1 has unknown tone")
            try:
                l2 = v2rows(lack)
                rec["lack_v2"] = "ok"
                if any(v[0] is None or v[1] is None for vs in l2.values() for v in vs):
                    p.append("lack: v2 ok but has unknown tone")
            except ControllerLimitError as e:
                rec["lack_v2"] = "refused"
                rec["lack_v2_msg"] = str(e)[:200]
            if set(l1) == set(k1):
                compare("lack~full v1", k1, l1, p)
        except ControllerLimitError as e:
            rec["lack_lower"] = "refused"
            # Refused: the full controller's export should hold an unknown tone.
            if all(v[0] is not None and v[1] is not None for vs in k1.values() for v in vs):
                rec["lack_refused_but_full_known"] = True
        # Generic bind: lower at 0 then bind gives the same rows as lowered at the values.
        c, _ = lower(src, clock, 0, None, values=(0.0, 0.0))
        t = SYS[clock]
        g = c.lower(*t.qudits[:2], 0.0, 0.0).generic
        b = g.bind(list(VALUES))
        compare("bind~lower v1", k1, v1rows(b), p)
        compare("bind~lower v2", k2, v2rows(b), p)
    except Exception as e:  # noqa: BLE001
        rec["error"] = f"{type(e).__name__}: {str(e)[:300]}"
        rec["tb"] = traceback.format_exc()[-800:]
    return rec


def main():
    first, last, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
    with open(out, "w") as f:
        for seed in range(first, last):
            f.write(json.dumps(one(seed)) + "\n")
            f.flush()


if __name__ == "__main__":
    main()
