"""Seed 249 reduced: a kept nested loop whose inner rounds retune and shift TB
while TB's 40-cycle drive of the previous outer round may still play."""
import math
from _tc_read.fuzz1 import lower, v1rows, v2rows, truth, NO_TONE
from cudaq_pulse.controller import ControllerLimitError

BASE = """
def k(a, b, f: float, g: float):
    da = get_drive_line(a)
    db = get_drive_line(b)
    ra = get_readout_line(a)
    TB = db.tone
    shift_frequency(TB, f)
    for _ in range(OUTER):
        for _ in range(INNER):
IFBLOCK            set_frequency(TB, 9.7001e9)
            drive(da, square(12, 0.022))
            shift_phase(TB, 0.627)
        drive(db, square(40, 0.09))
    drive(db, square(4, 0.1))
"""
IF = """            m1 = readout(ra, square(10, 0.05))
            sync(ra, da, db)
            if m1:
                drive(da, square(10, 0.067))
"""
for name, ifb in (("with_if", IF), ("no_if", "")):
    for outer, inner in ((7, 65), (3, 65), (3, 4), (2, 3)):
        src = BASE.replace("IFBLOCK", ifb).replace("OUTER", str(outer)).replace("INNER", str(inner))
        _, full = lower(src, 1.0, 0, None)
        r2 = v2rows(full)
        nulls = sum(v[1] is None for vs in r2.values() for v in vs)
        rec = {"seed": 0, "problems": []}
        truth(full, "kept_v2", rec, paths=8, rows=r2)
        try:
            _, lack = lower(src, 1.0, 0, NO_TONE)
            st = "lower ok"
            try:
                lack.export_to_controller(version=2); st += ", v2 ok"
            except ControllerLimitError as e:
                st += ", v2 REFUSED: " + str(e).splitlines()[-1].strip()[:90]
        except ControllerLimitError as e:
            st = "lower refused"
        print(name, outer, inner, "v2 null phases:", nulls, "of", sum(map(len, r2.values())), "| truth problems:", len(rec["problems"]), "| lacking:", st)
