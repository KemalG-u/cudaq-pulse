"""Large N: v2 vs v1 at 5000 (past the 4096 walk-out bound), then 1e8 timing/refusal."""
import sys
from _tc_readG1c.probe import check, big
C = {
 "d2": ({}, [2, 3, 4, 9, 70]),
 "d2_long": ({"holds": [200, 700]}, [2, 3, 4, 9, 70]),
 "d2_sf": ({"change": "set_frequency", "holds": [200, 700]}, [2, 3, 4, 9]),
 "d2_rep": ({"repeat": True, "holds": [200, 700]}, [2, 3, 4]),
 "d2_mix": ({"outer_change": True, "holds": [200, 700]}, [2, 3, 4]),
 "d2_mif": ({"mif": True, "holds": [200, 700]}, [2, 3, 4]),
 "d3": ({"holds": [200, 700]}, [(2, 2), (2, 3), (3, 4), (4, 2)]),
 "d4": ({"holds": [200, 700]}, [(2, 2, 2), (3, 2, 4)]),
}
which = sys.argv[1:] or list(C)
for name in which:
    kw, inners = C[name]
    for inner in inners:
        inner = list(inner) if isinstance(inner, tuple) else [inner]
        check(name, kw, [[5000, *inner]])
        big(name, kw, [100_000_000, *inner])
