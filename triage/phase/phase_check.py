"""REVISIT 2026-12-09: phase residuals of +-2pi*2^-128 in exports. Export the
memory-gadgets example (branch syndrome-fill-port 75ea1af99) at 2 rounds and
count phase values that are not 0 but below 1e-20 in size."""
import json
import subprocess
import sys

out = "/tmp/triage_gadgets.json"
r = subprocess.run([sys.executable, sys.argv[1], sys.argv[2], out], capture_output=True, text=True)
if r.returncode:
    print("example_dump failed:", r.stderr[-1500:])
    sys.exit(0)
tiny, zero, total = [], 0, 0


def scan(x, key=None):
    global zero, total
    if isinstance(x, dict):
        for k, v in x.items():
            scan(v, k)
    elif isinstance(x, list):
        for v in x:
            scan(v, key)
    elif isinstance(x, float) and key and "phase" in key:
        total += 1
        if x == 0.0:
            zero += 1
        elif abs(x) < 1e-20:
            tiny.append(x)


scan(json.load(open(out)))
print(f"phase values: {total}, exact 0.0: {zero}, tiny nonzero (|x| < 1e-20): {len(tiny)}, distinct {sorted(set(tiny))[:4]}")
