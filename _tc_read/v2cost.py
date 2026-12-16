"""Time export_to_controller(version=2) of 20,000 drives, lacking controller."""
import time, statistics
from _tc_read.fuzz1 import lower, NO_TONE
SRC = """
def k(a, b, f: float, g: float):
    da = get_drive_line(a)
    db = get_drive_line(b)
    shift_frequency(da.tone, f)
    for _ in range(20000):
        drive(da, square(4, 0.1))
        drive(db, square(4, 0.1))
"""
_, low = lower(SRC, 1.0, 10**6, NO_TONE)
low.schedule
ts = []
for _ in range(15):
    t = time.perf_counter(); ev = low.export_to_controller(version=2); ts.append(time.perf_counter() - t)
print("events", len(ev["events"]), "median ms", round(statistics.median(ts) * 1e3, 2), "min ms", round(min(ts) * 1e3, 2))
