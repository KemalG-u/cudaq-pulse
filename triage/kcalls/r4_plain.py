"""KERNEL-CALLS READ4 note, plain half (main has no kernel call()): a short
loop whose body is one drive on a line fetched outside unrolls and exports
iteration []; the same loop kept by load labels [0], [1], [2]."""
import warnings
warnings.simplefilter("ignore")
import cudaq_pulse as pulse

S = pulse.quantum_system("transmon_surface17")
q = S.qudits[2]


@pulse.kernel
def one_op(q):
    d = get_drive_line(q)
    for _ in range(3):
        drive(d, square(40, 0.2))


@pulse.kernel
def three_ops(q):
    for _ in range(3):
        drive(get_drive_line(q), square(40, 0.2))


for k in (one_op, three_ops):
    p = pulse.compile(k, schedule="asap").lower(q)
    ev = p.export_to_controller()["events"]
    print(k.__name__, "scf.for kept:", p.mlir().count("scf.for"), [(e["kind"][:5], e["start_cycles"], e["iteration"]) for e in ev])
T = "!pulse.drive_line, !pulse.tone"
MOD = f"""module {{
  func.func @shot(%q: !pulse.qudit) {{
    %d, %t = pulse.get_drive_line %q : (!pulse.qudit) -> ({T})
    %n = arith.constant 40 : i64
    %a = arith.constant 0.2 : f64
    %z = arith.constant 0.0 : f64
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c3 = arith.constant 3 : index
    %w = pulse.square %n, %a, %z : i64, f64, f64 -> !pulse.waveform
    %o:2 = scf.for %i = %c0 to %c3 step %c1 iter_args(%d0 = %d, %t0 = %t) -> ({T}) {{
      %d1, %t1 = pulse.drive %d0, %w, %t0 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> {T}
      scf.yield %d1, %t1 : {T}
    }}
    return
  }}
}}"""
p = pulse.load(MOD, entry="shot", qudits=[q], schedule="asap")
print("load", [(e["kind"][:5], e["start_cycles"], e["iteration"]) for e in p.export_to_controller()["events"]])
