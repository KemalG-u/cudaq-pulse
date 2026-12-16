"""Does the check walk play a held-back-unlike loop out (time grows with trips)?"""
import time
from _tc_read.fuzz1 import lower, NO_TONE

SRC = """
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
    for _ in range(TRIPS):
        wait(db, 13)
        set_phase(ta, 0.654)
    shift_phase(ta, 2.377)
    drive(da, square(4, 0.126))
    drive(da, square(6, 0.094), tone=tb)
    drive(da, square(20, 0.059), tone=v)
"""
for sup, name in ((None, "full"), (NO_TONE, "lacking")):
    for trips in (int(__import__('sys').argv[1]),):
        src = SRC.replace("TRIPS", str(trips))
        t = time.perf_counter()
        try:
            _, low = lower(src, 1.0, 0, sup)
            low.schedule
            t1 = time.perf_counter()
            low.export_to_controller(version=2)
            st = f"ok (v2 export {time.perf_counter() - t1:.3f}s)"
        except Exception as e:
            st = type(e).__name__ + ": " + str(e)[:300].replace("\n", " | ")
        print(name, trips, st, f"{time.perf_counter() - t:.3f}s", flush=True)
