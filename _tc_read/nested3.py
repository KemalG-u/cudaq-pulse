"""Seed of finding: the 'nested' shape at 3 trips."""
import math, sys
from _tc_read.focused import SHAPES
from _tc_read.fuzz1 import lower, v1rows, v2rows
from _tc_read.truth import Path

trips = int(sys.argv[1]) if len(sys.argv) > 1 else 3
thr = int(sys.argv[2]) if len(sys.argv) > 2 else 0
src = SHAPES["nested"].replace("TRIPS", str(trips))
_, low = lower(src, 1.0, thr, None)
r1, r2 = v1rows(low), v2rows(low)
lines = low.export_to_controller(version=1)["lines"]
truths = {}
for a in (True, False):
    for b in (True, False):
        seq = iter([a, b] * 1000)
        got = Path(low.mlir(), lines, lambda: next(seq)).run()
        for k, v in got.items():
            truths.setdefault(k, set()).add(round(math.remainder(v[1], 2 * math.pi), 6))
def show(x):
    return None if x is None else round(math.remainder(x, 2 * math.pi), 6)
for k in sorted(set(r1) | set(r2) | set(truths)):
    if k[1] in (0, 1):
        print(k, "v1", [show(p) for _, p in r1.get(k, [])], "v2", [show(p) for _, p in r2.get(k, [])], "truth", sorted(truths.get(k, [])))
if "-m" in sys.argv:
    print(low.mlir())
