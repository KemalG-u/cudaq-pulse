"""Iteration labels of a short loop holding one call, against the same loop of drives."""
import warnings
warnings.simplefilter("ignore")
import cudaq_pulse as pulse
from cudaq_pulse.ops import call, drive, get_drive_line, square
from tests.test_calibration_definitions import X

system = pulse.quantum_system("transmon_surface17").replace(mlir_definitions={"x": X})
q = system.qudits[2]


@pulse.kernel
def loop_call(q):
    for _ in range(3):
        call("x", q, amp=0.2)


@pulse.kernel
def loop_plain(q):
    for _ in range(3):
        drive(get_drive_line(q), square(40, 0.2))


for k in (loop_call, loop_plain):
    p = pulse.compile(k, schedule="asap").lower(q)
    ev = p.export_to_controller()["events"]
    print(k.__name__, "scf.for", p.mlir().count("scf.for"), [(e["kind"][:5], e["start_cycles"], e["iteration"]) for e in ev])
