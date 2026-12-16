import json, sys
from _tc_read.fuzz1 import one
for s in map(int, sys.argv[1].split(",")):
    r = one(s)
    print(s, r.get("error", "")[:200], r["problems"][:3], r.get("truth_missing", [])[:3], bool(r.get("overlap")), r.get("lack_lower"), r.get("lack_v2"))
