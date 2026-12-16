"""fzcmp.py A B: compare fuzz1 records of two runs, seed by seed."""
import json, sys, glob, collections
def load(d):
    out = {}
    for f in glob.glob(d + "/c*.jsonl"):
        for l in open(f):
            r = json.loads(l); out[r["seed"]] = r
    return out
a, b = load(sys.argv[1]), load(sys.argv[2])
common = sorted(set(a) & set(b))
c = collections.Counter(); ex = collections.defaultdict(list)
for s in common:
    ra, rb = a[s], b[s]
    if ra == rb:
        c["identical"] += 1; continue
    keys = sorted(k for k in set(ra) | set(rb) if ra.get(k) != rb.get(k))
    for k in keys:
        c["differs:" + k] += 1; ex[k].append(s)
pa = sorted(s for s in common if a[s].get("problems")); pb = sorted(s for s in common if b[s].get("problems"))
print("common", len(common), "only A", len(set(a) - set(b)), "only B", len(set(b) - set(a)))
for k, v in sorted(c.items()): print(f"  {v:5d} {k} e.g. {ex.get(k.split(':',1)[-1], [])[:8]}")
print("problems A", pa[:20], "B", pb[:20])
