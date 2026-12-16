"""inner_flips: lower/export at N, last drives in v1 (N<=6000) and v2: python -m _tc_readG1b.inner N [K]"""
import sys, time
from _tc_readG1b.probe import SHAPES, build, last_drives, NO
N = int(sys.argv[1]); K = int(sys.argv[2]) if len(sys.argv) > 2 else 2
src = SHAPES["inner_flips"](N, K)
for name, sup in (("full", None), ("lacking", NO)):
    t0 = time.perf_counter()
    try:
        low = build(src, K + 1, sup); low.schedule
        t1 = time.perf_counter()
        v2 = last_drives(low, 2, K); t2 = time.perf_counter()
        print(f"N={N} {name}: lower {t1-t0:.3f}s v2 {t2-t1:.3f}s v2 last {v2}", flush=True)
        if N <= 6000:
            print(f"   v1 last {last_drives(low, 1, K)}", flush=True)
    except Exception as e:
        print(f"N={N} {name}: {type(e).__name__} after {time.perf_counter()-t0:.3f}s: {str(e)[:200]}", flush=True)
