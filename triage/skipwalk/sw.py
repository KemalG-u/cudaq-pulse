"""sw.py SPEC...: schedule each case twice, as main does (skipping loop
iterations) and walking every iteration (CUDAQ_PULSE_TEST_NO_SKIP, the
test-only switch of triage/walk_switch.patch), and print whether the two
agree. SPEC: file:<mlir>:<policy>:<limits json>  or  S:<seed>[:<label>]."""
import hashlib
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
TIMEOUT = int(os.environ.get("SW_TIMEOUT", "300"))


def cases(spec):
    kind, rest = spec.split(":", 1)
    if kind == "file":
        path, pol, lim = rest.split(":", 2)
        text = open(os.path.join(HERE, path)).read()
        return [(os.path.basename(path), pol, text, json.loads(lim))]
    sys.path.insert(0, HERE)
    import pgen

    parts = rest.split(":")
    seed = int(parts[0])
    want = parts[1] if len(parts) > 1 else None
    text, found = getattr(pgen, f"program_{kind.lower()}")(seed)
    out, seen = [], {}
    for pol, lim in found:
        seen[pol] = seen.get(pol, 0) + 1
        label = pol if seen[pol] == 1 else f"{pol}#{seen[pol]}"
        if want is None or want == label:
            out.append((f"{kind}{seed}", label, text, lim))
    return out


WORKER = r"""
import hashlib, json, sys
from cudaq_pulse._native import _cudaq_pulse_native as native
text, pol, lim = json.load(sys.stdin)
pol = pol.split("#")[0]
rec = {}
try:
    m = native.MLIRPipeline().parse_to_module(text)
    m.schedule(pol, **lim)
    m.run_passes(["pulse-verify"])
    w = native.MLIRPipeline().parse_to_module(m.print())
    w.run_passes(["pulse-expand-calls"])
    n = w.event_count(3_000_000)
    rec["n"] = n
    if n <= 3_000_000:
        ev = sorted(tuple(e) for e in w.events())
        rec["ev"] = hashlib.sha256(repr(ev).encode()).hexdigest()[:16]
        rec["events"] = [list(e) for e in ev]
except Exception as ex:
    rec["err"] = (type(ex).__name__ + ": " + str(ex))[:400]
print(json.dumps(rec))
"""


def run(text, pol, lim, walk):
    env = dict(os.environ)
    env.pop("CUDAQ_PULSE_TEST_NO_SKIP", None)
    if walk:
        env["CUDAQ_PULSE_TEST_NO_SKIP"] = "1"
    try:
        p = subprocess.run([sys.executable, "-c", WORKER], input=json.dumps([text, pol, lim]),
                           capture_output=True, text=True, env=env, timeout=TIMEOUT)
    except subprocess.TimeoutExpired:
        return {"err": f"timeout {TIMEOUT}s"}
    if p.returncode != 0:
        return {"err": f"rc {p.returncode}: {p.stderr[-300:]}"}
    return json.loads(p.stdout.strip().splitlines()[-1])


def main():
    for spec in sys.argv[1:]:
        for name, label, text, lim in cases(spec):
            skip, walk = run(text, label, lim, False), run(text, label, lim, True)
            head = f"{name} {label} {json.dumps(lim)}:"
            if "err" in skip or "err" in walk:
                if "err" in skip and "err" in walk:
                    print(head, "both refuse;", "same text" if skip["err"] == walk["err"] else "texts differ",
                          "| skip:", skip["err"][:160])
                else:
                    print(head, "DIFFER: skip", "refuses" if "err" in skip else "accepts",
                          "walk", "refuses" if "err" in walk else "accepts",
                          "|", (skip.get("err") or walk.get("err"))[:240])
                continue
            if skip.get("ev") == walk.get("ev"):
                print(head, f"agree ({skip['n']} events)")
                continue
            a, b = set(map(tuple, skip.get("events", []))), set(map(tuple, walk.get("events", [])))
            print(head, f"DIFFER: schedules ({skip['n']} vs {walk['n']} events; {len(a - b)} only skip,"
                  f" {len(b - a)} only walk)")
            print("    only skip:", sorted(a - b)[:4])
            print("    only walk:", sorted(b - a)[:4])


if __name__ == "__main__":
    main()
