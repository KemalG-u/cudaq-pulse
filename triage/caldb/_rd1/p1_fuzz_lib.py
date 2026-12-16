"""Shared helpers of p1 probes."""

import sys

sys.path.insert(0, ".")
from cudaq_pulse._native import _cudaq_pulse_native as native  # noqa: E402

LIMITS = {"max_drives": 2, "max_readouts": 1}


def sched(text, policy, lat):
    m = native.MLIRPipeline().parse_to_module(text)
    kw = dict(LIMITS) if "rcp" in policy else {}
    if lat:
        kw["readout_latency"] = lat
    m.schedule(policy, **kw)
    m.run_passes(["pulse-verify"])
    return m


def written_out(m):
    w = native.MLIRPipeline().parse_to_module(m.print())
    w.run_passes(["pulse-expand-calls"])
    return w


def diff(prog, mach, pol, lat):
    ev = sorted(written_out(sched(prog.text("kept", mach), pol, lat)).events())
    ip = sorted(sched(prog.text("in_place", mach), pol, lat).events())
    if ev == ip:
        return False
    return [(a, b) for a, b in zip(ev, ip) if a != b][:6]
