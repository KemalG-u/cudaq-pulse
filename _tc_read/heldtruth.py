"""Truth for the branch's held-back tests' kernels, on whichever build runs this."""
import math
from _tc_read.fuzz1 import lower, v1rows, v2rows, truth

K = {
"round_zero": """
def k(a, b, f: float, g: float):
    da = get_drive_line(a)
    db = get_drive_line(b)
    ra = get_readout_line(a)
    rb = get_readout_line(b)
    ta = da.tone
    tb = db.tone
    v = da.tones[(0, 2)]
    shift_frequency(ta, -70000.0)
    shift_frequency(tb, f)
    shift_frequency(v, f)
    m = readout(ra, square(20, 0.05))
    if m:
        wait(da, 4)
    shift_frequency(tb, 150000.0)
    set_phase(tb, 2.145)
    drive(da, square(12, 0.042), tone=v)
    drive(db, square(12, 0.157))
    for _ in range(2):
        wait(db, 40)
        for _ in range(4):
            wait(db, 1)
            shift_phase(v, -0.478)
            sync(da, db, ra, rb)
        shift_frequency(v, -20000.0)
    drive(da, square(6, 0.162))
    drive(db, square(4, 0.098))
    drive(da, square(12, 0.039), tone=v)
""",
"set_then_retune": """
def k(a, b, f: float, g: float):
    d = get_drive_line(a)
    shift_frequency(d.tone, f)
    for _ in range(4):
        drive(d, square(10, 0.1))
        set_phase(d.tone, 0.5)
        wait(d, 8)
        set_frequency(d.tone, 5.05e9)
        wait(d, 12)
    drive(d, square(10, 0.1))
""",
"round_one_65": """
def k(a, b, f: float, g: float):
    da = get_drive_line(a)
    db = get_drive_line(b)
    ta = da.tone
    tb = db.tone
    v = da.tones[(0, 2)]
    shift_frequency(ta, g)
    shift_frequency(tb, f)
    shift_frequency(v, g)
    drive(da, square(12, 0.184))
    for _ in range(65):
        wait(db, 13)
        set_phase(ta, 0.654)
    shift_phase(ta, 2.377)
    drive(da, square(4, 0.126))
    drive(da, square(6, 0.094), tone=tb)
    drive(da, square(20, 0.059), tone=v)
""",
}
for name, src in K.items():
    _, low = lower(src, 1.0, 0, None)
    rec = {"seed": 1, "problems": []}
    truth(low, "v1", rec, paths=8)
    truth(low, "v2", rec, paths=8, rows=v2rows(low))
    nulls = sum(v[1] is None for vs in v2rows(low).values() for v in vs)
    print(name, "v2 nulls", nulls, "problems", len(rec["problems"]), [p[:160] for p in rec["problems"][:3]])
