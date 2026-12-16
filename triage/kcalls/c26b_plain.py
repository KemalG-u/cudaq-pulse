"""KERNEL-CALLS READ1 N5 without calls (main has no kernel call()): plain3 kernel vs pulse.load of SHOT3."""
import os, sys, warnings
sys.path.insert(0, os.getcwd())
warnings.simplefilter("ignore")
import cudaq_pulse as pulse
from cudaq_pulse.ops import drive, get_drive_line, get_readout_line, readout, shift_phase, square
from tests.test_calibration_definitions import _ALIASES
S = pulse.quantum_system("transmon_surface17")
a, b, c = S.qudits[9], S.qudits[10], S.qudits[3]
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
