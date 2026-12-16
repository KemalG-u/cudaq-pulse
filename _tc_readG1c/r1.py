"""Small-N correctness against the unrolled reference."""
import sys
from _tc_readG1c.probe import check
which = sys.argv[1:]
C = {
 # depth 2, inner trips 1..5, holding spanning several outer rounds
 "d2": ({}, [[n, m] for n in (3, 4, 5, 7, 13, 37) for m in (1, 2, 3, 4, 5)]),
 "d2_sf": ({"change": "set_frequency"}, [[n, m] for n in (4, 7, 13, 37) for m in (1, 2, 3, 4)]),
 "d2_shp": ({"change": "shift_phase"}, [[n, m] for n in (4, 7, 13, 37) for m in (1, 2, 3, 4)]),
 "d2_rep": ({"repeat": True}, [[n, m] for n in (4, 7, 13, 37) for m in (1, 2, 3, 4)]),
 "d2_mix": ({"outer_change": True}, [[n, m] for n in (4, 7, 13, 37) for m in (1, 2, 3, 4)]),
 "d2_mif": ({"mif": True}, [[n, m] for n in (4, 7, 13, 37) for m in (1, 2, 3, 4)]),
 "d2_drv": ({"drive_in": True}, [[n, m] for n in (4, 7, 13, 37) for m in (1, 2, 3, 4)]),
 "d2_long": ({"holds": [200, 700]}, [[n, m] for n in (13, 37, 80) for m in (2, 3, 4, 9)]),
 "d3": ({}, [[n, a, b] for n in (4, 7, 37) for a in (1, 2, 3) for b in (2, 3, 4)]),
 "d3_mix": ({"outer_change": True, "holds": [40, 300]}, [[n, a, b] for n in (4, 13, 37) for a in (2, 3) for b in (2, 3)]),
 "d3_mif": ({"mif": True}, [[n, a, b] for n in (4, 13) for a in (2, 3) for b in (2, 3)]),
 "d4": ({"holds": [60, 300]}, [[n, a, b, c] for n in (4, 13, 37) for a in (2, 3) for b in (2,) for c in (2, 3)]),
}
for name in which or C:
    kw, variants = C[name]
    check(name, kw, variants)
