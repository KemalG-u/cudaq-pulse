"""Fuzz: is any tone change's start (rolled or written out) before its line or
tone is ready, from the tree's own timings? Usage: fz.py <seed> <outdir> [mode]
mode: base (2 drive lines + readout, ifs, calls, delays) | deep (4-5 nested
loops, big trips) | huge (one or two loops of 300..5000 rounds)."""
import collections
import importlib.util
import json
import random
import sys
import traceback
from pathlib import Path

import cudaq_pulse as pulse
import cudaq_pulse.controller as ctl
from tests._handles import ladder_target, with_line_delays

ROLLED, WRITTEN = 0, 10**6
CHANGES = ("shift_frequency", "set_frequency", "shift_phase", "set_phase")
POLICIES = ("asap", "alap", "rcp", "alap_rcp")


def gen(seed, mode):
    rng = random.Random(seed)
    body = []
    lines = ["d0", "d1", "d2", "ro"] + (["cp", "cq"] if mode == "coupled" else [])
    tones = ["d0", "d1", "d2", "ro"]
    use_if = mode in ("base", "coupled") and rng.random() < 0.4
    use_call = mode == "base" and rng.random() < 0.35
    maxdepth = {"base": 3, "deep": 5, "huge": 2, "coupled": 3}[mode]
    trips_pool = {
        "base": (1, 1, 2, 3, 4, 7),
        "deep": (1, 2, 2, 3, 5),
        "huge": (300, 700, 1500, 5000, 2, 3),
        "coupled": (1, 1, 2, 3, 4, 7),
    }[mode]

    def change(indent, line):
        kind = rng.choice(CHANGES)
        if kind == "shift_frequency":
            v = round(rng.choice((-1, 1)) * rng.uniform(1e5, 5e6), 1)
        elif kind == "set_frequency":
            base = {"d0": 5.0e9, "d1": 5.1e9, "d2": 5.2e9, "ro": 5.1e9}[line]
            v = round(base + rng.uniform(-4e6, 4e6), 1)
        else:
            v = round(rng.uniform(-3, 3), 3)
        body.append(f"{indent}{kind}({line}.tone, {v!r})")

    def stmts(depth, indent, n, in_if=False):
        for _ in range(n):
            p = rng.random()
            line = rng.choice(lines)
            if p < 0.22:
                if line in ("cp", "cq"):
                    body.append(f"{indent}drive({line}, square({rng.choice((4, 10, 30))}, {rng.choice((-0.2, 0.3))}))")
                elif line == "ro":
                    body.append(f"{indent}readout(ro, square({rng.choice((16, 32))}, 0.05))")
                else:
                    body.append(f"{indent}drive({line}, square({rng.choice((8, 16, 24, 40))}, 0.1))")
            elif p < 0.40:
                body.append(f"{indent}wait({line}, {rng.choice((8, 16, 32, 56))})")
            elif p < 0.52:
                k = rng.choice((2, 2, 3, 4))
                body.append(f"{indent}sync({', '.join(sorted(rng.sample(lines, k)))})")
            elif p < 0.80:
                change(indent, rng.choice(tones))
            elif p < 0.86 and use_call:
                body.append(f"{indent}gate(a)")
            elif p < 0.92 and use_if and not in_if:
                body.append(f"{indent}if readout(ro, square(16, 0.05)):")
                stmts(depth, indent + "    ", rng.randint(1, 3), True)
                body.append(f"{indent}else:")
                stmts(depth, indent + "    ", rng.randint(1, 3), True)
            elif depth < maxdepth and not in_if:
                body.append(f"{indent}for _ in range({rng.choice(trips_pool)}):")
                stmts(depth + 1, indent + "    ", rng.randint(1, 5))
            else:
                body.append(f"{indent}drive({rng.choice(lines[:3])}, square(24, 0.1))")

    stmts(0, "    ", rng.randint(3, 8))
    src = [
        "import cudaq_pulse as pulse",
        "from cudaq_pulse.ops import drive, get_drive_line, get_readout_line, readout, "
        "set_frequency, set_phase, shift_frequency, shift_phase, square, sync, wait",
        "",
        '@pulse.kernel(schedule="asap")',
        "def gate(q):",
        "    d = get_drive_line(q)",
        "    drive(d, square(24, 0.2))",
        "    wait(d, 16)",
        "    shift_frequency(d.tone, 1.5e6)",
        "    drive(d, square(16, 0.2))",
        "    wait(d, 8)",
        "",
        "def program(a, b, c):",
        "    d0 = get_drive_line(a)",
        "    d1 = get_drive_line(b)",
        "    d2 = get_drive_line(c)",
        "    ro = get_readout_line(b)",
        *(["    cp = get_coupling_line(a, b)", "    cq = get_coupling_line(a)"] if mode == "coupled" else []),
        *body,
        "    drive(d0, square(16, 0.1))",
        "    drive(d1, square(16, 0.1))",
        "    drive(d2, square(16, 0.1))",
        "    readout(ro, square(16, 0.05))",
        "",
    ]
    delays = {}
    if mode == "base" and rng.random() < 0.35:
        for key in (("drive", 0), ("drive", 1), ("drive", 2), ("readout", 1)):
            if rng.random() < 0.5:
                delays[key] = float(rng.choice((4, 8, 16, 24)))
    return "\n".join(src), delays


def walk_tree(tree_nodes, line_index_delay):
    """Expand the tree; return (changes [(path, kind, tone, start, ready)], model_errors, size)."""
    out = []
    model_err = []
    count = [0]
    ops = []

    def run(nodes, rounds, st, path):
        free, tfree = st
        for i, node in enumerate(nodes):
            count[0] += 1
            if count[0] > 400000:
                raise OverflowError
            kind = node[0]
            if kind == "for":
                if node[1] is None:
                    raise ValueError("unknown trips")
                for k in range(node[1]):
                    run(node[2], (*rounds, k), st, path + (i, k))
            elif kind == "if":
                a = (dict(free), dict(tfree))
                b = (dict(free), dict(tfree))
                run(node[1], rounds, a, path + (i, "t"))
                run(node[2], rounds, b, path + (i, "e"))
                for key in set(a[0]) | set(b[0]):
                    free[key] = max(a[0].get(key, 0), b[0].get(key, 0))
                for key in set(a[1]) | set(b[1]):
                    tfree[key] = max(a[1].get(key, 0), b[1].get(key, 0))
            elif kind == "sync":
                ls = node[2]
                met = max(free.get(l, line_index_delay[l]) - line_index_delay[l] for l in ls)
                for l in ls:
                    free[l] = met + line_index_delay[l]
            elif kind in ("drive", "readout", "wait") or kind in CHANGES:
                if node[7]:
                    raise ValueError("variable")
                start = node[4] + sum(k * s for k, s in zip(rounds, node[6]))
                if kind in CHANGES:
                    tone = node[3]
                    ready = max(free.get(tone, line_index_delay.get(tone, 0)), tfree.get(tone, 0))
                    out.append((path + (i,), kind, tone, start, ready))
                    tfree[tone] = max(tfree.get(tone, 0), start)
                else:
                    line = node[2]
                    ops.append((kind, line, start))
                    lf = free.get(line, line_index_delay[line])
                    if start < lf:
                        model_err.append((kind, line, start, lf))
                    free[line] = max(lf, start + node[5])
                    if kind != "wait" and node[3] >= 0:
                        tfree[node[3]] = max(tfree.get(node[3], 0), start + node[5])
            else:
                raise ValueError(f"node {kind}")

    run(tree_nodes, (), ({}, {}), ())
    walk_tree.ops = ops
    return out, model_err, count[0]


def lowered(kernel, threshold, policy, qpu, qs):
    extra = {"flatten_schedules": True} if "rcp" in policy else {}
    return pulse.compile(kernel, schedule=policy, unroll_threshold=threshold, quantum_system=qpu, **extra).lower(*qs)


def main():
    seed, outdir = int(sys.argv[1]), Path(sys.argv[2])
    mode = sys.argv[3] if len(sys.argv) > 3 else "base"
    src, delays = gen(seed, mode)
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
    rec = {"seed": seed, "mode": mode, "delays": {f"{k[0]}{k[1]}": v for k, v in delays.items()}, "runs": []}
    for policy in POLICIES:
        forms = {}
        for name, thr in (("rolled", ROLLED), ("default", None), ("written", WRITTEN)):
            r = {"policy": policy, "form": name}
            try:
                s = lowered(kernel, thr, policy, qpu, qs)
                lines, nodes = s._module.site_tree()[:2]
                ld = {}
                for idx, ln in enumerate(lines):
                    ld[idx] = round(delays.get((ln[0], ln[1]), 0.0) * clock) if isinstance(ln, tuple) and len(ln) == 2 else 0
                ch, merr, size = walk_tree(nodes, ld)
                early = [(list(map(str, p)), k, t, st, rd) for p, k, t, st, rd in ch if st < rd]
                r.update(n=len(ch), early=early[:5], n_early=len(early), model_err=merr[:3], n_model=len(merr), size=size)
                forms[name] = ([c[3] for c in ch], sorted(walk_tree.ops))
                if name == "rolled":
                    r["trips"] = None
            except OverflowError:
                r["skip"] = "too large"
            except ValueError as e:
                r["skip"] = str(e)
            except Exception as e:  # noqa: BLE001
                r["error"] = f"{type(e).__name__}: {str(e)[:300]}"
            rec["runs"].append(r)
        if "rolled" in forms and "written" in forms and len(forms["rolled"][0]) == len(forms["written"][0]):
            same_ops = forms["rolled"][1] == forms["written"][1]
            diff = [(i, a, b) for i, (a, b) in enumerate(zip(forms["rolled"][0], forms["written"][0])) if a != b]
            rec["runs"].append({"policy": policy, "form": "cmp", "same_ops": same_ops, "n_diff": len(diff) if same_ops else 0,
                                "n_diff_any": len(diff),
                                "rolled_earlier": sum(1 for _, a, b in diff if a < b) if same_ops else 0, "first": diff[:3]})
    print(json.dumps(rec))


if __name__ == "__main__":
    try:
        main()
    except Exception:
        print(json.dumps({"seed": int(sys.argv[1]), "fatal": traceback.format_exc()[-800:]}))
