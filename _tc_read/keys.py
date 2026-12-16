"""All JSON key paths of v1/v2 exports over the focused shapes and fuzz seeds 0-150."""
import json
from _tc_read.focused import SHAPES
from _tc_read.fuzz1 import lower
from _tc_read.gen import program

paths = set()
def walk(x, p):
    if isinstance(x, dict):
        for k, v in x.items():
            paths.add(p + "/" + k); walk(v, p + "/" + k)
    elif isinstance(x, list):
        for v in x: walk(v, p + "[]")
srcs = [(s.replace("TRIPS", str(t)), 1.0) for s in SHAPES.values() for t in (1, 3, 65)]
srcs += [program(s) for s in range(150)]
for src, clock in srcs:
    for thr in (0, 10**7):
        try:
            _, low = lower(src, clock, thr, None)
            for v in (1, 2):
                walk(low.export_to_controller(version=v), f"v{v}")
        except Exception:
            pass
print(json.dumps(sorted(paths)))
