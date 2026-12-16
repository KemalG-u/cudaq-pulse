"""The four ways of the rebind test agree on the branch? (all accept, same rows)"""
import cudaq_pulse as pulse
from tests._handles import ladder_target
from tests.test_rebind_waveform_lengths import _offset_kernel, POLICIES

target = ladder_target(8)
system = pulse.ControlSystem(controllers=[pulse.Controller(max_frequency_offset_hz=2e7)])
q = target.qudits[:3]
past = (60.0, 24.0, 0.45)
for policy in POLICIES:
    for waveform in (True, False):
        k = _offset_kernel(waveform)
        comp = lambda: pulse.compile(k, quantum_system=target, control_system=system, schedule=policy)
        shared = comp()
        first = shared.lower(*q, 12.0, 10.0, 0.0)
        for _ in range(4):
            shared.lower(*q, 12.0, 10.0, 0.0)
        ways = {
            "lower": lambda: shared.lower(*q, *past),
            "rebind": lambda: first.rebind(dict(zip(("first", "second", "amp"), past))),
            "generic.bind": lambda: first.generic.bind(list(past)),
            "fresh": lambda: comp().lower(*q, *past),
        }
        out = {}
        for w, call in ways.items():
            try:
                low = call(); low.schedule
                out[w] = str([(e["line"], e["start_cycles"], e["frequency_hz"], e["phase_rad"]) for e in low.export_to_controller()["events"] if e["kind"] == "drive"])
            except Exception as e:
                out[w] = "REFUSED " + type(e).__name__
        print(policy, waveform, "AGREE" if len(set(out.values())) == 1 else "DISAGREE", out["lower"][:120] if len(set(out.values())) == 1 else out)
