"""Hand-written shapes over trip counts: conditional resets (drive-only arms),
nested ifs, a change on one arm, change right after the if, first/last rounds.
Truth (per outcome path) against v1 and expanded v2; lacking controller."""

import itertools
import json

from _tc_read import fuzz1
from _tc_read.fuzz1 import NO_TONE, lower, truth, v1rows, v2rows, compare
from cudaq_pulse.controller import ControllerLimitError

SHAPES = {
    "reset": """
def k(a, b, f: float, g: float):
    da = get_drive_line(a); db = get_drive_line(b); ra = get_readout_line(a); rb = get_readout_line(b)
    shift_frequency(da.tone, f); shift_frequency(db.tone, g)
    for _ in range(TRIPS):
        drive(da, square(16, 0.1)); drive(db, square(16, 0.1))
        sync(da, db, ra, rb)
        m = readout(ra, square(40, 0.05))
        sync(da, ra)
        if m:
            drive(da, square(32, 0.2))
        sync(da, db, ra, rb)
    drive(da, square(4, 0.1)); drive(db, square(4, 0.1))
""",
    "reset_no_sync_after": """
def k(a, b, f: float, g: float):
    da = get_drive_line(a); db = get_drive_line(b); ra = get_readout_line(a)
    shift_frequency(da.tone, f)
    for _ in range(TRIPS):
        drive(da, square(16, 0.1))
        m = readout(ra, square(20, 0.05))
        sync(da, ra)
        if m:
            drive(da, square(32, 0.2))
        shift_frequency(da.tone, 5e4)
        set_phase(da.tone, 0.7)
    drive(da, square(4, 0.1))
""",
    "nested": """
def k(a, b, f: float, g: float):
    da = get_drive_line(a); db = get_drive_line(b); ra = get_readout_line(a); rb = get_readout_line(b)
    V = da.tones[(0, 2)]
    shift_frequency(da.tone, f); shift_frequency(V, g)
    for _ in range(TRIPS):
        drive(da, square(8, 0.1))
        m = readout(ra, square(20, 0.05))
        sync(da, ra, rb)
        if m:
            drive(da, square(12, 0.2), tone=V)
            n = readout(rb, square(10, 0.05))
            sync(da, rb)
            if n:
                drive(da, square(20, 0.2))
        else:
            drive(da, square(6, 0.2))
        shift_phase(V, 0.25)
        drive(db, square(4, 0.1), tone=V)
    drive(da, square(4, 0.1)); drive(da, square(4, 0.1), tone=V)
""",
    "one_arm_change": """
def k(a, b, f: float, g: float):
    da = get_drive_line(a); db = get_drive_line(b); ra = get_readout_line(a)
    shift_frequency(da.tone, f)
    for _ in range(TRIPS):
        drive(da, square(8, 0.1))
        m = readout(ra, square(20, 0.05))
        sync(da, ra)
        if m:
            drive(da, square(12, 0.2))
            shift_frequency(da.tone, 2e4)
        wait(da, 5)
        set_frequency(da.tone, 5.0001e9)
        set_phase(da.tone, 0.1)
    drive(da, square(4, 0.1))
""",
    "change_inside_reach": """
def k(a, b, f: float, g: float):
    da = get_drive_line(a); db = get_drive_line(b); ra = get_readout_line(a); rb = get_readout_line(b)
    V = da.tones[(0, 2)]
    shift_frequency(V, f)
    for _ in range(TRIPS):
        m = readout(rb, square(10, 0.05))
        sync(rb, da)
        if m:
            drive(da, square(12, 0.125), tone=V)
        drive(db, square(8, 0.05))
        shift_frequency(V, 5e4)
        set_phase(V, 0.3)
        drive(db, square(5, 0.1))
    drive(da, square(4, 0.1), tone=V)
""",
}


def run(name, src_t, trips):
    src = src_t.replace("TRIPS", str(trips))
    rec = {"seed": trips, "problems": [], "shape": name, "trips": trips}
    try:
        _, kept = lower(src, 1.0, 0, None)
        k1, k2 = v1rows(kept), v2rows(kept)
        compare("v1~v2", k1, k2, rec["problems"])
        truth(kept, "kept", rec, paths=24)
        truth(kept, "kept_v2", rec, paths=24, rows=k2)
        _, wo = lower(src, 1.0, 10**7, None)
        truth(wo, "wo", rec, paths=24)
        rec["unknown_v2"] = sum(v[1] is None for vs in k2.values() for v in vs)
        rec["rows_v2"] = sum(len(vs) for vs in k2.values())
        try:
            _, lack = lower(src, 1.0, 0, NO_TONE)
            rec["lack"] = "lower ok"
            try:
                lack.export_to_controller(version=2)
                rec["lack"] += ", v2 ok"
            except ControllerLimitError:
                rec["lack"] += ", v2 REFUSED"
        except ControllerLimitError as e:
            rec["lack"] = "lower refused: " + str(e).splitlines()[-1][:120]
    except Exception as e:  # noqa: BLE001
        rec["error"] = f"{type(e).__name__}: {str(e)[:200]}"
    return rec


if __name__ == "__main__":
  for name, src in SHAPES.items():
    for trips in (1, 2, 3, 4, 5, 63, 64, 65, 66):
        r = run(name, src, trips)
        print(json.dumps({k: r.get(k) for k in ("shape", "trips", "problems", "unknown_v2", "rows_v2", "lack", "error", "truth_missing", "overlap") if r.get(k) not in (None, [], "")})[:600])
