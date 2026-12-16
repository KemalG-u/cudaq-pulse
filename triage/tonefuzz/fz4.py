"""fz2.py <seed> <outdir> <mode>: READ1's fz.py programs and oracle, plus per run: error text, a hash of the
flat export's events, the v2 export size, and the change starts (for branch vs main comparison)."""
import hashlib
import importlib.util
import json
import sys
import traceback
from pathlib import Path

sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__))); sys.path.insert(0, ".rd_tsr1")
import fz  # noqa: E402
import late  # noqa: E402
_g = fz.gen
fz.gen = lambda seed, mode: late.gen(seed, mode) if mode.startswith("late") else _g(seed, mode)
import cudaq_pulse as pulse  # noqa: E402
from tests._handles import ladder_target, with_line_delays  # noqa: E402

h = lambda s: hashlib.sha256(s.encode()).hexdigest()[:16]



def past_drive(tree_nodes):
    """Changes whose start is after the start of the next drive or readout on their tone, in execution order."""
    n = [0]; past = []
    def run(nodes, rounds, pend, path):
        for i, node in enumerate(nodes):
            n[0] += 1
            if n[0] > 400000: raise OverflowError
            kind = node[0]
            if kind == "for":
                for k in range(node[1]): run(node[2], (*rounds, k), pend, path + (i, k))
            elif kind == "if":
                a, b = dict(pend), dict(pend)
                run(node[1], rounds, a, path + (i, "t")); run(node[2], rounds, b, path + (i, "e"))
                for key in set(a) | set(b): pend[key] = max(a.get(key, (-1, None)), b.get(key, (-1, None)))
            elif kind in ("drive", "readout") or kind in fz.CHANGES:
                start = node[4] + sum(k * s for k, s in zip(rounds, node[6]))
                tone = node[3]
                if kind in fz.CHANGES:
                    pend[tone] = max(pend.get(tone, (-1, None)), (start, path + (i,)))
                elif tone is not None and tone >= 0 and tone in pend:
                    if pend[tone][0] > start: past.append((list(map(str, pend[tone][1])), pend[tone][0], start))
                    del pend[tone]
    run(tree_nodes, (), {}, ())
    return past


def main():
    seed, outdir, mode = int(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
    src, delays = fz.gen(seed, mode)
    path = outdir / f"p_{mode}_{seed}.py"
    path.write_text(src)
    spec = importlib.util.spec_from_file_location(path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    kernel = pulse.kernel(mod.program)
    if mode == "coupled":
        from tests.test_coupling_lines_fuzz import QS as qpu
    elif delays:
        controllers = [pulse.Controller(drive_lines=[0, 1, 2, 3], readout_lines=[0, 1, 2, 3])]
        system = pulse.ControlSystem(controllers=with_line_delays(controllers, delays))
        qpu = ladder_target(4, control_system=system)
    else:
        qpu = ladder_target(4)
    qs = qpu.qudits[:3]
    clock = qpu.clock_ghz
    rec = {"seed": seed, "mode": mode, "runs": []}
    CH = {}
    for policy in fz.POLICIES:
        for name, thr in (("rolled", fz.ROLLED), ("default", None), ("written", fz.WRITTEN)):
            r = {"policy": policy, "form": name}
            try:
                s = fz.lowered(kernel, thr, policy, qpu, qs)
                _m = s.mlir(); r["mlir_ops"] = _m.count("pulse."); r["mh"] = h(_m)
                try:
                    v2 = json.dumps(s.export_to_controller(version=2))
                    r["v2"] = len(v2)
                    r["v2h"] = h(v2)
                except Exception as e:  # noqa: BLE001
                    r["v2err"] = f"{type(e).__name__}: {str(e)[:200]}"
                try:
                    if r.get("v2", 0) < 30_000_000:
                        ev = s.export_to_controller()["events"]
                        r["evh"] = h(json.dumps(ev))
                        r["span"] = max((e["start_cycles"] + (e.get("duration_cycles") or 0) for e in ev), default=0)
                        r["dr"] = h(json.dumps(sorted((e["line"], e["start_cycles"], round(e.get("phase_rad", 0), 9),
                                                        e.get("frequency_hz")) for e in ev if e["kind"] == "drive")))
                except Exception as e:  # noqa: BLE001
                    r["everr"] = f"{type(e).__name__}: {str(e)[:200]}"
                lines, nodes = s._module.site_tree()[:2]
                ld = {}
                for idx, ln in enumerate(lines):
                    ld[idx] = round(delays.get((ln[0], ln[1]), 0.0) * clock) if isinstance(ln, tuple) and len(ln) == 2 else 0
                try:
                    ch, merr, size = fz.walk_tree(nodes, ld)
                    CH[(policy, name)] = [(c[1], c[2], c[3]) for c in ch]
                    r["ch"] = h(json.dumps(CH[(policy, name)]))
                    early = [(list(map(str, p)), k, t, st, rd) for p, k, t, st, rd in ch if st < rd]
                    r.update(n=len(ch), early=early[:3], n_early=len(early), n_model=len(merr))
                    pd = past_drive(nodes)
                    r.update(n_past=len(pd), past=pd[:3])
                except OverflowError:
                    r["skip"] = "too large"
                except ValueError as e:
                    r["skip"] = str(e)
            except Exception as e:  # noqa: BLE001
                r["error"] = f"{type(e).__name__}: {str(e)[:300]}"
            rec["runs"].append(r)
    kw = {}
    for policy in fz.POLICIES:
        a, b = CH.get((policy, "rolled")), CH.get((policy, "written"))
        if a is not None and b is not None:
            if len(a) != len(b):
                kw[policy] = ["count", len(a), len(b)]
            else:
                e = [(i, x[0], x[1], x[2], y[2]) for i, (x, y) in enumerate(zip(a, b)) if x[2] < y[2]]
                l = sum(1 for x, y in zip(a, b) if x[2] > y[2])
                kw[policy] = [len(e), l, e[:3]]
    rec["kw"] = kw
    print(json.dumps(rec))


if __name__ == "__main__":
    try:
        main()
    except Exception:
        print(json.dumps({"seed": int(sys.argv[1]), "fatal": traceback.format_exc()[-800:]}))
