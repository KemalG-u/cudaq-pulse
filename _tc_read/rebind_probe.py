"""Why test_a_frequency_offset_past_the_limit_is_refused_every_way differs."""
import cudaq_pulse as pulse
from tests._handles import ladder_target
from tests.test_rebind_waveform_lengths import _offset_kernel

target = ladder_target(8)
system = pulse.ControlSystem(controllers=[pulse.Controller(max_frequency_offset_hz=2e7)])
for waveform in (True, False):
    c = pulse.compile(_offset_kernel(waveform), quantum_system=target, control_system=system, schedule="asap")
    try:
        low = c.lower(*target.qudits[:3], 60.0, 24.0, 0.45)
        low.schedule
        ev = [e for e in low.export_to_controller()["events"] if e["kind"] == "drive"]
        print(waveform, "ACCEPTED", [(e["line"], e["start_cycles"], e["frequency_hz"], e["phase_rad"]) for e in ev])
    except Exception as e:
        print(waveform, "REFUSED", type(e).__name__, str(e)[:400])
