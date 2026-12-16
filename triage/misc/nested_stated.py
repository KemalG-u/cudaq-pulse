"""REVISIT 2026-12-09: a stated loop nested in a stated loop is always
refused ("its rounds do not start one period apart"), even simply?"""
import cudaq_pulse as pulse

T = "!pulse.drive_line, !pulse.tone"
TIMED = "pulse.schedule_state = #pulse.schedule_state<timed>"
GATE = f"""
  func.func private @x(%d: !pulse.drive_line, %t: !pulse.tone) -> ({T})
      attributes {{pulse.length_cycles = 40 : i64, {TIMED}}} {{
    %n = arith.constant 40 : i64
    %amp = arith.constant 0.25 : f64
    %zero = arith.constant 0.0 : f64
    %w = pulse.square %n, %amp, %zero : i64, f64, f64 -> !pulse.waveform
    %d1, %t1 = pulse.drive %d, %w, %t <{{duration_cycles = 40 : i64, start_cycles = 0 : i64}}>
        : !pulse.drive_line, !pulse.waveform, !pulse.tone -> {T}
    return %d1, %t1 : {T}
  }}"""


def shot(inner, outer):
    si = "" if inner is None else f" {{pulse.period_cycles = {inner} : i64}}"
    so = "" if outer is None else f" {{pulse.period_cycles = {outer} : i64}}"
    return f"""
module {{
{GATE}
  func.func @shot(%qa: !pulse.qudit) {{
    %a, %at = pulse.get_drive_line %qa : (!pulse.qudit) -> ({T})
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c3 = arith.constant 3 : index
    %o:2 = scf.for %i = %c0 to %c3 step %c1 iter_args(%a0 = %a, %at0 = %at) -> ({T}) {{
      %p:2 = scf.for %j = %c0 to %c2 step %c1 iter_args(%a1 = %a0, %at1 = %at0) -> ({T}) {{
        %a2, %at2 = pulse.call @x(%a1, %at1) : ({T}) -> ({T})
        scf.yield %a2, %at2 : {T}
      }}{si}
      scf.yield %p#0, %p#1 : {T}
    }}{so}
    return
  }}
}}
"""


system = pulse.quantum_system("transmon_surface17")
for inner, outer in ((None, None), (100, None), (None, 300), (100, 300), (40, 80), (100, 200)):
    for policy in ("asap", "alap", "rcp", "alap_rcp"):
        try:
            p = pulse.load(shot(inner, outer), entry="shot", qudits=system.qudits[:1], schedule=policy)
            print(f"inner={inner} outer={outer} {policy}: accepted, drives at",
                  [e.start_cycles for e in p.schedule if e.kind == "drive"][:8])
        except Exception as e:  # noqa: BLE001
            print(f"inner={inner} outer={outer} {policy}: {type(e).__name__}: {str(e)[:220]}")
