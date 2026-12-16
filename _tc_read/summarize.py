"""Summarize fuzz1 output of branch (br) and main (mn)."""
import json, sys, collections
base = sys.argv[3] if len(sys.argv) > 3 else "."
import glob
def load(t):
    out = {}
    for f in glob.glob(f"{base}/{t}/c*.jsonl"):
        for l in open(f):
            r = json.loads(l); out[r["seed"]] = r
    return out
br, mn = load(sys.argv[1]), load(sys.argv[2])
for name, d in (("branch", br), ("main", mn)):
    c = collections.Counter()
    ex = collections.defaultdict(list)
    for s, r in d.items():
        if "error" in r:
            c["error:" + r["error"][:60]] += 1; ex["error"].append(s)
        for p in r["problems"]:
            k = p.split(":")[0]; c[k] += 1; ex[k].append(s)
        c["lack_lower=" + str(r.get("lack_lower"))] += 1
        if r.get("lack_v2") == "refused": c["lack lower ok, v2 refused"] += 1; ex["lackv2"].append(s)
        if r.get("lack_refused_but_full_known"): c["lack refused but full export all known"] += 1; ex["lackref"].append(s)
        if r.get("overlap"): c["overlap paths"] += 1
        if r.get("truth_missing"): c["truth key missing"] += 1; ex["tm"].append(s)
        if r.get("schedules_differ"): c["kept/wo schedules differ"] += 1
    print("==", name, len(d))
    for k, v in sorted(c.items()): print(f"  {v:6d} {k}  e.g. {sorted(set(ex.get(k.split(':')[0] if not k.startswith('error') else 'error', [])))[:6]}")
    for k in ("lackv2", "lackref", "tm"):
        if ex[k]: print("  ", k, sorted(set(ex[k]))[:10])
# main vs branch on kept v1 / v2 rows
cat = collections.Counter(); exs = collections.defaultdict(list)
for s in br:
    a, b = mn.get(s), br[s]
    if not a or "kept_v1" not in a or "kept_v1" not in b: continue
    for fmt in ("kept_v1", "kept_v2", "wo_v1"):
        if fmt not in a or fmt not in b: continue
        if a[fmt] == b[fmt]: cat[fmt + " same"] += 1; continue
        ra = {tuple(x[:3]) + (i,): x[3:] for i, x in enumerate(a[fmt])}
        rb = {tuple(x[:3]) + (i,): x[3:] for i, x in enumerate(b[fmt])}
        if [x[:3] for x in a[fmt]] != [x[:3] for x in b[fmt]]:
            cat[fmt + " rows differ"] += 1; exs[fmt + " rows differ"].append(s); continue
        lost = gained = changed = 0
        for k in ra:
            (fa, pa), (fb, pb) = ra[k], rb[k]
            for x, y in ((fa, fb), (pa, pb)):
                if x is not None and y is None: lost += 1
                elif x is None and y is not None: gained += 1
                elif x is not None and y is not None and abs(x - y) > 1e-5: changed += 1
        key = fmt + f" lost={lost>0} gained={gained>0} changed={changed>0}"
        cat[key] += 1; exs[key].append(s)
print("== main vs branch")
for k, v in sorted(cat.items()): print(f"  {v:6d} {k}  e.g. {exs[k][:8]}")
