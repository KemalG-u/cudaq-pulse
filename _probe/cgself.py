"""cgself.py A.out B.out [N]: self instruction cost per function, B - A, largest differences."""
import re, sys, collections
def load(path):
    names, cost = {}, collections.Counter()
    fn = None; skip = False
    for line in open(path, errors="replace"):
        if line.startswith("fn="):
            m = re.match(r"fn=\((\d+)\)(?: (.*))?", line.strip())
            if m.group(2): names[m.group(1)] = m.group(2)
            fn = m.group(1); continue
        if line.startswith("cfn="):
            m = re.match(r"cfn=\((\d+)\)(?: (.*))?", line.strip())
            if m and m.group(2): names[m.group(1)] = m.group(2)
            continue
        if line.startswith("calls="):
            skip = True; continue
        if line[:1].isdigit() or line[:1] in "+-*":
            if skip:
                skip = False; continue
            parts = line.split()
            if len(parts) >= 2 and fn is not None:
                cost[fn] += int(parts[1])
            continue
        if re.match(r"c?fn=|cfi=|cfl=|fi=|fe=|fl=|ob=|cob=", line):
            if line.startswith(("cfn=", "cfi=", "cfl=", "cob=")):
                pass
    return collections.Counter({names.get(k, k): v for k, v in cost.items()})
a, b = load(sys.argv[1]), load(sys.argv[2])
n = int(sys.argv[3]) if len(sys.argv) > 3 else 25
print("total A", sum(a.values()), "B", sum(b.values()), "diff", sum(b.values()) - sum(a.values()))
d = sorted(set(a) | set(b), key=lambda k: -abs(b[k] - a[k]))
for k in d[:n]:
    print(f"{b[k]-a[k]:>+12,} A {a[k]:>12,} B {b[k]:>12,}  {k[:150]}")
