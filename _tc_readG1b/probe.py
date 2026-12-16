"""G1b probes: python -m _tc_readG1b.probe [shape ...]"""
import math, sys, time, os
import cudaq_pulse as pulse
from cudaq_pulse.compiler import DEFAULT_PASSES
from cudaq_pulse.controller import ControllerLimitError
from tests._handles import ladder_target

HEADER = "import cudaq_pulse as pulse\nfrom cudaq_pulse.ops import *\nfrom cudaq_pulse.ops import set_phase, set_frequency, shift_frequency\n"
NO = ["play", "readout", "wait", "sync", "branch", "loop"]
PASSES = [p for p in DEFAULT_PASSES if p is not pulse.Pass.FUSE_PULSES]

SHAPES = {
# set_frequency to one value each round, tone i held for ~5i rounds (no retune after round 0)
"sf_flips": lambda N, K=4: "\n".join([
  "def k(qs):", f"    d = [get_drive_line(qs[i]) for i in range({K+1})]",
  *(f"    shift_frequency(d[{i}].tone, {1e5+1e3*i})" for i in range(K)),
  *(f"    drive(d[{i}], square({12+65*i}, 0.05))" for i in range(K)),
  f"    for _ in range({N}):", f"        wait(d[{K}], 13)",
  *(f"        set_frequency(d[{i}].tone, {5.1e9+1e6*i})" for i in range(K)),
  "    sync(*d)", *(f"    wait(d[{i}], {5+3*i})\n    drive(d[{i}], square(4, 0.1))" for i in range(K))]),
# same change twice per round on the same tone (repeats)
"twice": lambda N, K=3: "\n".join([
  "def k(qs):", f"    d = [get_drive_line(qs[i]) for i in range({K+1})]",
  *(f"    shift_frequency(d[{i}].tone, {1e5+1e3*i})" for i in range(K)),
  *(f"    drive(d[{i}], square({12+65*i}, 0.05))" for i in range(K)),
  f"    for _ in range({N}):", f"        wait(d[{K}], 7)",
  *(f"        set_phase(d[{i}].tone, 0.654)" for i in range(K)),
  f"        wait(d[{K}], 6)",
  *(f"        set_phase(d[{i}].tone, 0.3)" for i in range(K)),
  "    sync(*d)", *(f"    wait(d[{i}], {5+3*i})\n    drive(d[{i}], square(4, 0.1))" for i in range(K))]),
# held back by the in-loop drive of the round before: every round but round 0
"self_held": lambda N, K=1: "\n".join([
  "def k(qs):", "    d = [get_drive_line(qs[i]) for i in range(2)]",
  "    shift_frequency(d[0].tone, 1e5)",
  f"    for _ in range({N}):",
  "        set_frequency(d[0].tone, 5.1e9)",
  "        wait(d[1], 5)",
  "        drive(d[0], square(30, 0.1))",
  "        wait(d[1], 20)",
  "    sync(*d)", "    drive(d[0], square(4, 0.1))"]),
"self_held_sp": lambda N, K=1: "\n".join([
  "def k(qs):", "    d = [get_drive_line(qs[i]) for i in range(2)]",
  "    shift_frequency(d[0].tone, 1e5)",
  f"    for _ in range({N}):",
  "        set_phase(d[0].tone, 0.4)",
  "        wait(d[1], 5)",
  "        drive(d[0], square(30, 0.1))",
  "        wait(d[1], 20)",
  "    sync(*d)", "    drive(d[0], square(4, 0.1))"]),
# conditional reset arm drives the detuned tone, then a held-back phase set
"mif": lambda N, K=1: "\n".join([
  "def k(qs):", "    d = [get_drive_line(qs[i]) for i in range(2)]", "    r = get_readout_line(qs[0])",
  "    shift_frequency(d[0].tone, 1e5)",
  "    drive(d[0], square(200, 0.05))",
  f"    for _ in range({N}):",
  "        m = readout(r, square(20, 0.05))",
  "        if m:",
  "            drive(d[0], square(12, 0.1))",
  "        wait(d[1], 13)",
  "        set_phase(d[0].tone, 0.654)",
  "        drive(d[0], square(8, 0.1))",
  "    sync(*d, r)", "    drive(d[0], square(4, 0.1))"]),
# flips + measured if on another tone
"flips_mif": lambda N, K=3: "\n".join([
  "def k(qs):", f"    d = [get_drive_line(qs[i]) for i in range({K+1})]", "    r = get_readout_line(qs[0])",
  *(f"    shift_frequency(d[{i}].tone, {1e5+1e3*i})" for i in range(K)),
  *(f"    drive(d[{i}], square({12+65*i}, 0.05))" for i in range(K)),
  f"    for _ in range({N}):", f"        wait(d[{K}], 13)",
  *(f"        set_phase(d[{i}].tone, 0.654)" for i in range(K)),
  "        m = readout(r, square(10, 0.05))",
  "        if m:",
  "            drive(d[0], square(30, 0.1))",
  "    sync(*d, r)", *(f"    wait(d[{i}], {5+3*i})\n    drive(d[{i}], square(4, 0.1))" for i in range(K))]),
# flips where two tones stop at the same round plus shift_frequency mixture
"mixed": lambda N, K=4: "\n".join([
  "def k(qs):", f"    d = [get_drive_line(qs[i]) for i in range({K+1})]",
  *(f"    shift_frequency(d[{i}].tone, {1e5+1e3*i})" for i in range(K)),
  *(f"    drive(d[{i}], square({12+65*(i//2)}, 0.05))" for i in range(K)),
  f"    for _ in range({N}):", f"        wait(d[{K}], 13)",
  *(f"        set_phase(d[{i}].tone, 0.654)\n        shift_phase(d[{i}].tone, 0.1)" for i in range(K)),
  "    sync(*d)", *(f"    wait(d[{i}], {5+3*i})\n    drive(d[{i}], square(4, 0.1))" for i in range(K))]),
# flips inside nested loop where inner loop holds the change (iteration depth > depth+1)
"inner_flips": lambda N, K=2: "\n".join([
  "def k(qs):", f"    d = [get_drive_line(qs[i]) for i in range({K+1})]",
  *(f"    shift_frequency(d[{i}].tone, {1e5+1e3*i})" for i in range(K)),
  *(f"    drive(d[{i}], square({12+65*i}, 0.05))" for i in range(K)),
  f"    for _ in range({N}):", "        for _ in range(2):", f"            wait(d[{K}], 7)",
  *(f"            set_phase(d[{i}].tone, 0.654)" for i in range(K)),
  "    sync(*d)", *(f"    wait(d[{i}], {5+3*i})\n    drive(d[{i}], square(4, 0.1))" for i in range(K))]),
# tone tb held by a long drive on db, then driven on da inside the loop
"crossline": lambda N, K=1: "\n".join([
  "def k(qs):", "    d = [get_drive_line(qs[i]) for i in range(3)]",
  "    tb = d[1].tone",
  "    shift_frequency(tb, 1e5)",
  "    drive(d[1], square(300, 0.05))",
  f"    for _ in range({N}):",
  "        wait(d[2], 13)",
  "        set_phase(tb, 0.654)",
  "        drive(d[0], square(8, 0.1), tone=tb)",
  "    sync(*d)", "    drive(d[1], square(4, 0.1))", "    drive(d[0], square(4, 0.1), tone=tb)"]),
# set_phase on a detuned tone held back, then shift_frequency (retune) same round
"sp_then_sf": lambda N, K=3: "\n".join([
  "def k(qs):", f"    d = [get_drive_line(qs[i]) for i in range({K+1})]",
  *(f"    shift_frequency(d[{i}].tone, {1e5+1e3*i})" for i in range(K)),
  *(f"    drive(d[{i}], square({12+65*i}, 0.05))" for i in range(K)),
  f"    for _ in range({N}):", f"        wait(d[{K}], 13)",
  *(f"        set_phase(d[{i}].tone, 0.654)\n        shift_frequency(d[{i}].tone, 10.0)" for i in range(K)),
  "    sync(*d)", *(f"    wait(d[{i}], {5+3*i})\n    drive(d[{i}], square(4, 0.1))" for i in range(K))]),
# held change in a loop that follows a measured if with arm-dependent reach before the loop
"mif_pre": lambda N, K=2: "\n".join([
  "def k(qs):", f"    d = [get_drive_line(qs[i]) for i in range({K+1})]", "    r = get_readout_line(qs[0])",
  *(f"    shift_frequency(d[{i}].tone, {1e5+1e3*i})" for i in range(K)),
  "    m = readout(r, square(10, 0.05))",
  "    if m:",
  *(f"        drive(d[{i}], square({40+65*i}, 0.05))" for i in range(K)),
  f"    for _ in range({N}):", f"        wait(d[{K}], 13)",
  *(f"        set_phase(d[{i}].tone, 0.654)" for i in range(K)),
  "    sync(*d, r)", *(f"    wait(d[{i}], {5+3*i})\n    drive(d[{i}], square(4, 0.1))" for i in range(K))]),

}


def build(src, n, supports, sched="asap"):
    scope = {}
    exec(HEADER + src, scope)
    t = ladder_target(n, clock_ghz=1.0)
    c = pulse.compile(pulse.kernel(scope["k"], unroll_threshold=0),
        control_system=pulse.ControlSystem(controllers=[pulse.Controller(drive_lines=list(range(n)), readout_lines=list(range(n)), supports=supports)]),
        quantum_system=t, passes=PASSES, schedule=sched)
    return c.lower(t.qudits[:n])


def v1rows(low):
    out = {}
    for e in low.export_to_controller(version=1)["events"]:
        if e["kind"] in ("drive", "readout"):
            out.setdefault((e["start_cycles"], e["line"], e["kind"]), []).append((e.get("frequency_hz"), e.get("phase_rad")))
    return out


def v2rows(low, cap=10**6):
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


def cmp(r1, r2):
    probs = []
    if set(r1) != set(r2):
        probs.append(f"keys differ {sorted(set(r1) ^ set(r2))[:3]}")
    nulls = 0
    for key in sorted(set(r1) & set(r2)):
        for (f1, p1), (f2, p2) in zip(r1[key], r2[key]):
            if f1 is not None and f2 is not None and abs(f1 - f2) > 1e-3:
                probs.append(f"freq {key} v1 {f1} v2 {f2}")
            if p1 is not None and p2 is not None and abs(math.remainder(p1 - p2, 2 * math.pi)) > 1e-6:
                probs.append(f"phase {key} v1 {p1:.6f} v2 {p2:.6f}")
            if (p1 is not None and p2 is None) or (f1 is not None and f2 is None):
                nulls += 1
                probs.append(f"v2-null {key} v1 {f1},{p1}")
    return probs, nulls


def last_drives(low, version, n):
    if version == 1:
        ev = [e for e in low.export_to_controller(version=1)["events"] if e["kind"] == "drive"]
        return [(e["line"], e.get("frequency_hz"), e.get("phase_rad")) for e in ev[-n:]]
    ev = [e for e in low.export_to_controller(version=2)["events"] if e["kind"] == "play"]
    return [(e["line"], (e.get("tones") or [{}])[0].get("frequency_hz"), (e.get("tones") or [{}])[0].get("phase_rad")) for e in ev[-n:]]


def run(shape, Ns, big=None):
    for N in Ns:
        src = SHAPES[shape](N)
        n = src.count("get_drive_line") and int(src.split("range(")[1].split(")")[0])
        for name, sup in (("full", None), ("lacking", NO)):
            t0 = time.perf_counter(); stage = "lower"
            try:
                low = build(src, n, sup); low.schedule
                t1 = time.perf_counter(); stage = "v1"
                r1 = v1rows(low) if N <= 5000 else None
                stage = "v2"; t2 = time.perf_counter()
                low.export_to_controller(version=2); t3 = time.perf_counter()
                msg = f"lower {t1-t0:.3f}s v2 {t3-t2:.3f}s"
                if r1 is not None:
                    probs, nulls = cmp(r1, v2rows(low))
                    msg += f" probs {len(probs)} nulls {nulls} {probs[:3]}"
                else:
                    msg += f" last v2 {last_drives(low, 2, 4)}"
                print(f"{shape} N={N} {name}: {msg}", flush=True)
            except ControllerLimitError as e:
                print(f"{shape} N={N} {name}: REFUSED at {stage} {time.perf_counter()-t0:.3f}s: {str(e).splitlines()[-1][:140]}", flush=True)
            except Exception as e:
                print(f"{shape} N={N} {name}: {type(e).__name__} at {stage} {time.perf_counter()-t0:.3f}s: {str(e)[:160]}", flush=True)


if __name__ == "__main__":
    Ns = [int(x) for x in os.environ.get("NS", "3,4,5,7,13,37,200,4097,100000000").split(",")]
    for s in sys.argv[1:] or SHAPES:
        run(s, Ns)
