import os, sys, warnings
sys.path.insert(0, os.getcwd())
warnings.simplefilter("ignore")
import cudaq_pulse as pulse
from cudaq_pulse.ops import call, drive, get_drive_line, get_readout_line, readout, shift_phase, square, sync
from tests.test_calibration_definitions import X, MR, _TIMED
src = open(os.path.join(os.path.dirname(__file__), "r_fuzz_v3.py")).read()
from tests.test_calibration_definitions import _ALIASES
RZ = eval(src.split("RZ = ", 1)[1].split("\n# two i64", 1)[0])
S = pulse.quantum_system("transmon_surface17").replace(mlir_definitions={"x": X, "mr": MR, "rz": RZ})
a, b = S.qudits[9], S.qudits[10]

@pulse.kernel
def withcalls(a, b):
    m = call("mr", a, amp=0.063)
    if m:
        for _ in range(3):
            call("rz", b, phi=-1.264)
        call("x", b, amp=0.2)

@pulse.kernel
def plain(a, b):
    r = get_readout_line(a)
    d = get_drive_line(b)
    m = readout(r, square(64, 0.063))
    if m:
        for _ in range(3):
            shift_phase(d.tone, -1.264)
        drive(d, square(40, 0.2))

for k in (withcalls, plain):
    p = pulse.compile(k, schedule="asap").lower(a, b)
    print(k.__name__, [(e["kind"], e.get("line"), e["start_cycles"], e.get("iteration")) for e in p.export_to_controller()["events"]])

c = S.qudits[3]

@pulse.kernel
def withcalls2(a, b, c):
    m1 = call("mr", a, amp=0.063)
    if m1:
        for _ in range(3):
            call("rz", b, phi=-1.264)
        m2 = call("mr", c, amp=0.077)
        if m2:
            call("rz", b, phi=-1.264)

@pulse.kernel
def plain2(a, b, c):
    ra = get_readout_line(a)
    db = get_drive_line(b)
    rc = get_readout_line(c)
    m1 = readout(ra, square(64, 0.063))
    if m1:
        for _ in range(3):
            shift_phase(db.tone, -1.264)
        m2 = readout(rc, square(64, 0.077))
        if m2:
            shift_phase(db.tone, -1.264)

for k in (withcalls2, plain2):
    p = pulse.compile(k, schedule="asap").lower(a, b, c)
    print(k.__name__, [(e["kind"], e.get("line"), e["start_cycles"], e.get("iteration")) for e in p.export_to_controller()["events"]])

@pulse.kernel
def plain3(a, b, c):
    ra = get_readout_line(a)
    db = get_drive_line(b)
    rc = get_readout_line(c)
    m1 = readout(ra, square(64, 0.063))
    if m1:
        for _ in range(3):
            shift_phase(db.tone, -1.264)
        m2 = readout(rc, square(64, 0.077))
        if m2:
            drive(db, square(96, 0.015))

SHOT3 = _ALIASES + """module {
  func.func @shot(%a: !pulse.qudit, %b: !pulse.qudit, %c: !pulse.qudit) {
    %n64 = arith.constant 64 : i64
    %n96 = arith.constant 96 : i64
    %x1 = arith.constant 0.063 : f64
    %x2 = arith.constant 0.077 : f64
    %x3 = arith.constant 0.015 : f64
    %p = arith.constant -1.264 : f64
    %z = arith.constant 0.0 : f64
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c3 = arith.constant 3 : index
    %ra, %ta = pulse.get_readout_line %a : (!pulse.qudit) -> (!r, !t)
    %db, %tb = pulse.get_drive_line %b : (!pulse.qudit) -> (!d, !t)
    %rc, %tc = pulse.get_readout_line %c : (!pulse.qudit) -> (!r, !t)
    %w1 = pulse.square %n64, %x1, %z : i64, f64, f64 -> !pulse.waveform
    %ra1, %ta1, %m1 = pulse.readout %ra, %w1, %ta, iq : !r, !pulse.waveform, !t -> !r, !t, !pulse.measurement
    %b1 = pulse.is_set %m1 : !pulse.measurement -> i1
    %o:2 = scf.if %b1 -> (!d, !t) {
      %t3 = scf.for %i = %c0 to %c3 step %c1 iter_args(%tt = %tb) -> (!t) {
        %t4 = pulse.shift_phase %tt, %p : !t, f64 -> !t
        scf.yield %t4 : !t
      }
      %w2 = pulse.square %n64, %x2, %z : i64, f64, f64 -> !pulse.waveform
      %rc1, %tc1, %m2 = pulse.readout %rc, %w2, %tc, iq : !r, !pulse.waveform, !t -> !r, !t, !pulse.measurement
      %b2 = pulse.is_set %m2 : !pulse.measurement -> i1
      %q:2 = scf.if %b2 -> (!d, !t) {
        %w3 = pulse.square %n96, %x3, %z : i64, f64, f64 -> !pulse.waveform
        %d5, %t5 = pulse.drive %db, %w3, %t3 : !d, !pulse.waveform, !t -> !d, !t
        scf.yield %d5, %t5 : !d, !t
      } else {
        scf.yield %db, %t3 : !d, !t
      }
      scf.yield %q#0, %q#1 : !d, !t
    } else {
      scf.yield %db, %tb : !d, !t
    }
    return
  }
}"""
k3 = pulse.compile(plain3, schedule="asap").lower(a, b, c)
l3 = pulse.load(SHOT3, entry="shot", qudits=[a, b, c], schedule="asap")
for name, p in (("plain kernel", k3), ("load", l3)):
    print(name, [(e["kind"], e.get("line"), e["start_cycles"], e.get("iteration"), len(e.get("frame_updates") or [])) for e in p.export_to_controller()["events"]])
