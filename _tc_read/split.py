"""Attacks on the held-back splitting (head 24de88016).

python -m _tc_read.split SHAPE TRIPS [K] [truth]

Shapes (K = how many tones / flips):
  flips   K detuned tones, each driven before the loop for 12 + 13 i cycles;
          every round sets each tone's phase: tone i is held back in rounds
          0..i and not after, so the held status changes K times.
  inner   the round-one test shape with the change in an inner loop of 2.
  nest    flips (K tones) inside an outer loop of 3 rounds.
Prints: lower/export timings, nulls in v2, lacking-controller verdicts,
and (with "truth") the truth model's disagreements with v1 and expanded v2.
"""

import sys
import time

import cudaq_pulse as pulse
from cudaq_pulse.compiler import DEFAULT_PASSES
from cudaq_pulse.controller import ControllerLimitError

from _tc_read.fuzz1 import truth, v1rows, v2rows
from tests._handles import ladder_target

HEADER = "import cudaq_pulse as pulse\nfrom cudaq_pulse.ops import *\nfrom cudaq_pulse.ops import set_phase, set_frequency, shift_frequency\n"
NO = ["play", "readout", "wait", "sync", "branch", "loop"]
PASSES = [p for p in DEFAULT_PASSES if p is not pulse.Pass.FUSE_PULSES]


def source(shape, trips, k):
    n = k + 1
    lines = [f"def kern(qs):", f"    d = [get_drive_line(qs[i]) for i in range({n})]", "    clock = d[-1]"]
    if shape in ("flips", "nest", "fflips", "fnest"):
        for i in range(k):
            lines.append(f"    shift_frequency(d[{i}].tone, {1e5 + 1e3 * i!r})")
        for i in range(k):
            space = int(__import__("os").environ.get("SPACE", "1"))
            lines.append(f"    drive(d[{i}], square({12 + 13 * space * i}, 0.05))")
        ind = "    "
        if shape in ("nest", "fnest"):
            lines.append("    for _ in range(3):")
            ind = "        "
        lines.append(f"{ind}for _ in range({trips}):")
        lines.append(f"{ind}    wait(clock, 13)")
        for i in range(k):
            if shape in ("fflips", "fnest"):
                lines.append(f"{ind}    shift_frequency(d[{i}].tone, 1000.0)")
            else:
                lines.append(f"{ind}    set_phase(d[{i}].tone, 0.654)")
        if shape in ("nest", "fnest"):
            lines.append(f"{ind}drive(clock, square(4, 0.1))")
        lines.append("    sync(*d)" if not __import__("os").environ.get("NOSYNC") else "    pass")
        for i in range(k):
            lines.append(f"    shift_phase(d[{i}].tone, 0.5)")
            lines.append(f"    drive(d[{i}], square(4, 0.1))")
    elif shape == "inner":
        lines += [
            "    ta = d[0].tone",
            "    shift_frequency(ta, -3.7e4)",
            "    drive(d[0], square(40, 0.184))",
            f"    for _ in range({trips}):",
            "        for _ in range(2):",
            "            wait(clock, 13)",
            "            set_phase(ta, 0.654)",
            "    shift_phase(ta, 2.377)",
            "    drive(d[0], square(4, 0.126))",
        ]
    return "\n".join(lines) + "\n", n


def build(src, n, supports):
    scope = {}
    exec(HEADER + src, scope)
    target = ladder_target(n, clock_ghz=1.0)
    c = pulse.compile(
        pulse.kernel(scope["kern"], unroll_threshold=0),
        control_system=pulse.ControlSystem(
            controllers=[pulse.Controller(drive_lines=list(range(n)), readout_lines=list(range(n)), supports=supports)]
        ),
        quantum_system=target,
        passes=PASSES,
        schedule=__import__("os").environ.get("SCHED", "asap"),
    )
    return c, target.qudits[:n]


def main():
    shape, trips = sys.argv[1], int(sys.argv[2])
    k = int(sys.argv[3]) if len(sys.argv) > 3 and sys.argv[3].isdigit() else 1
    want_truth = "truth" in sys.argv
    src, n = source(shape, trips, k)
    out = [shape, f"trips={trips}", f"K={k}"]
    for name, sup in (("full", None), ("lacking", NO)):
        t0 = time.perf_counter()
        stage = "lower"
        try:
            c, qs = build(src, n, sup)
            low = c.lower(qs)
            low.schedule
            t1 = time.perf_counter()
            stage = f"v2 export (lower ok in {t1 - t0:.3f}s)"
            low.export_to_controller(version=2)
            t2 = time.perf_counter()
            r2 = v2rows(low) if trips <= 10**6 else {}
            nulls = sum(v[1] is None for vs in r2.values() for v in vs)
            ev = low.export_to_controller(version=2)["events"]
            def loops(es):
                return sum(1 + loops(e["body"]) for e in es if e["kind"] == "loop")
            out.append(f"{name}: v2 top events {len(ev)}, loops {loops(ev)}")
            out.append(f"{name}: lower {t1 - t0:.3f}s v2 {t2 - t1:.3f}s v2-nulls {nulls}/{sum(map(len, r2.values()))}")
            if name == "full" and want_truth:
                rec = {"seed": 0, "problems": []}
                truth(low, "v1", rec, paths=1)
                truth(low, "v2", rec, paths=1, rows=r2)
                r1 = v1rows(low)
                out.append(f"v1-nulls {sum(v[1] is None for vs in r1.values() for v in vs)} truth-problems {len(rec['problems'])} {rec['problems'][:2]}")
        except ControllerLimitError as e:
            out.append(f"{name}: REFUSED at {stage} after {time.perf_counter() - t0:.3f}s: {str(e).splitlines()[-1].strip()[:110]}")
        except Exception as e:  # noqa: BLE001
            out.append(f"{name}: {type(e).__name__} at {stage} after {time.perf_counter() - t0:.3f}s: {str(e)[:160]}")
    print(" | ".join(out), flush=True)


if __name__ == "__main__":
    main()
