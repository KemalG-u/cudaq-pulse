"""G1c probes: kept (unroll 0) vs fully unrolled reference, v1 and expanded v2.

python -m _tc_readG1c.probe <case> ...   (see CASES)
"""
import math, os, sys, time
import cudaq_pulse as pulse
from cudaq_pulse.compiler import DEFAULT_PASSES
from tests._handles import ladder_target

HEADER = ("import cudaq_pulse as pulse\nfrom cudaq_pulse.ops import *\n"
          "from cudaq_pulse.ops import set_phase, set_frequency, shift_frequency\n")
NO = ["play", "readout", "wait", "sync", "branch", "loop"]
PASSES = [p for p in DEFAULT_PASSES if p is not pulse.Pass.FUSE_PULSES]


def gen(trips, K=2, holds=None, change="set_phase", outer_change=False, mif=False,
        repeat=False, inner_wait=7, drive_in=False, mid=None):
    """trips: list of trip counts, outermost first. K held tones (detuned), tone i driven
    holds[i] cycles before the loop. Innermost body: wait on spare line, change each tone.
    outer_change: tone K-? gets a set_phase in the outermost body (tone index K, own hold).
    mif: measured if in the innermost body driving the spare line.
    mid: (level, text) extra line at loop level `level` before its inner loop."""
    holds = holds or [12 + 65 * i for i in range(K)]
    T = K + (1 if outer_change else 0)
    L = [f"def k(qs):", f"    d = [get_drive_line(qs[i]) for i in range({T + 1})]",
         "    r = get_readout_line(qs[0])"]
    for i in range(T):
        L.append(f"    shift_frequency(d[{i}].tone, {1e5 + 1e3 * i})")
    for i in range(K):
        L.append(f"    drive(d[{i}], square({holds[i]}, 0.05))")
    if outer_change:
        L.append(f"    drive(d[{K}], square(400, 0.05))")
    pad = "    "
    for lvl, n in enumerate(trips):
        L.append(f"{pad}for _ in range({n}):")
        pad += "    "
        if lvl == 0 and outer_change:
            L.append(f"{pad}wait(d[{T}], 3)")
            L.append(f"{pad}set_phase(d[{K}].tone, 0.25)")
        if mid and mid[0] == lvl:
            L.append(pad + mid[1])
    L.append(f"{pad}wait(d[{T}], {inner_wait})")
    vals = {"set_phase": "0.654", "set_frequency": "5.1e9", "shift_phase": "0.1"}
    for i in range(K):
        L.append(f"{pad}{change}(d[{i}].tone, {vals[change]})")
        if repeat:
            L.append(f"{pad}wait(d[{T}], 3)")
            L.append(f"{pad}{change}(d[{i}].tone, {vals[change]})")
    if mif:
        L.append(f"{pad}m = readout(r, square(10, 0.05))")
        L.append(f"{pad}if m:")
        L.append(f"{pad}    drive(d[{T}], square(9, 0.1))")
    if drive_in:
        L.append(f"    {' ' * (4 * (len(trips) - 1))}drive(d[0], square(3, 0.1))")
    L.append(f"    sync(*d, r)")
    for i in range(T):
        L.append(f"    wait(d[{i}], {5 + 3 * i})\n    drive(d[{i}], square(4, 0.1))")
    return "\n".join(L) + "\n", T + 1


def build(src, n, supports=None, unroll=0, sched="asap"):
    scope = {}
    exec(HEADER + src, scope)
    t = ladder_target(n, clock_ghz=1.0)
    c = pulse.compile(pulse.kernel(scope["k"], unroll_threshold=unroll),
                      control_system=pulse.ControlSystem(controllers=[pulse.Controller(
                          drive_lines=list(range(n)), readout_lines=list(range(n)), supports=supports)]),
                      quantum_system=t, passes=PASSES, schedule=sched)
    return c.lower(t.qudits[:n])


def v1rows(low):
    out = {}
    for e in low.export_to_controller(version=1)["events"]:
        if e["kind"] in ("drive", "readout"):
            out.setdefault((e["start_cycles"], e["line"], e["kind"]), []).append(
                (e.get("frequency_hz"), e.get("phase_rad")))
    return out


def v2rows(low):
    out = {}
    def walk(events, offset, steps):
        for e in events:
            if e["kind"] == "loop":
                for k in range(e["trips"]):
                    walk(e["body"], offset + k * e["period_cycles"], (*steps, k))
            elif e["kind"] in ("play", "readout"):
                tone = (e.get("tones") or [{}])[0]
                ph, fr = tone.get("phase_rad"), tone.get("frequency_hz")
                for k, st in zip(steps, tone.get("phase_step_rad") or ()):
                    ph = None if ph is None or st is None else ph + k * st
                for k, st in zip(steps, tone.get("frequency_step_hz") or ()):
                    fr = None if fr is None or st is None else fr + k * st
                kind = "drive" if e["kind"] == "play" else "readout"
                out.setdefault((e["start_cycles"] + offset, e["line"], kind), []).append((fr, ph))
    walk(low.export_to_controller(version=2)["events"], 0, ())
    return out


def cmp(ref, got, label):
    probs = []
    if set(ref) != set(got):
        d = sorted(set(ref) ^ set(got))
        probs.append(f"{label} keys differ ({len(d)}) {d[:3]}")
    for key in sorted(set(ref) & set(got)):
        for (f1, p1), (f2, p2) in zip(ref[key], got[key]):
            if (f1 is None) != (f2 is None) or (p1 is None) != (p2 is None):
                probs.append(f"{label} null {key} ref {f1},{p1} got {f2},{p2}")
            elif f1 is not None and abs(f1 - f2) > 1e-3:
                probs.append(f"{label} freq {key} ref {f1} got {f2}")
            elif p1 is not None and abs(math.remainder(p1 - p2, 2 * math.pi)) > 1e-6:
                probs.append(f"{label} phase {key} ref {p1:.6f} got {p2:.6f}")
    return probs


def last(low, n):
    ev = [e for e in low.export_to_controller(version=2)["events"] if e["kind"] == "play"]
    return [(e["line"], (e.get("tones") or [{}])[0].get("frequency_hz"),
             round((e.get("tones") or [{}])[0].get("phase_rad") or 0, 6)
             if (e.get("tones") or [{}])[0].get("phase_rad") is not None else None) for e in ev[-n:]]


def check(tag, kw, Ns_inner_variants, sups=((("full", None)), ("lacking", NO)), sched="asap"):
    bad = 0
    for trips in Ns_inner_variants:
        src, n = gen(trips, **kw)
        try:
            ref = v1rows(build(src, n, None, sched=sched))
        except Exception as e:
            print(f"{tag} {trips}: REF {type(e).__name__}: {str(e)[:120]}", flush=True)
            continue
        for name, sup in sups:
            t0 = time.perf_counter(); stage = "lower"
            try:
                low = build(src, n, sup, sched=sched); low.schedule
                stage = "v1"; r1 = v1rows(low)
                stage = "v2"; r2 = v2rows(low)
                probs = cmp(ref, r1, "v1") + cmp(ref, r2, "v2")
                nn = sum(1 for v in r2.values() for f, p in v if p is None or f is None)
                if nn: probs.append(f"v2 null count {nn}")
                dt = time.perf_counter() - t0
                if probs:
                    bad += 1
                    print(f"{tag} {trips} {name}: {len(probs)} probs ({dt:.2f}s): {probs[:4]}", flush=True)
            except Exception as e:
                print(f"{tag} {trips} {name}: {type(e).__name__} at {stage}: {str(e).splitlines()[-1][:160]}", flush=True)
                bad += 1
    print(f"{tag}: done, {bad} bad", flush=True)


def big(tag, kw, trips, sups=(("full", None), ("lacking", NO)), sched="asap"):
    src, n = gen(trips, **kw)
    for name, sup in sups:
        t0 = time.perf_counter(); stage = "lower"
        try:
            low = build(src, n, sup, sched=sched); low.schedule
            t1 = time.perf_counter(); stage = "v2"
            ev = low.export_to_controller(version=2)["events"]
            t2 = time.perf_counter()
            print(f"{tag} {trips} {name}: lower {t1-t0:.3f}s v2 {t2-t1:.3f}s top-events {len(ev)} last {last(low, n - 1)}", flush=True)
        except Exception as e:
            print(f"{tag} {trips} {name}: {type(e).__name__} at {stage} after {time.perf_counter()-t0:.2f}s: {str(e).splitlines()[-1][:160]}", flush=True)
