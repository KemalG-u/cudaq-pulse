"""REVISIT 2026-12-08 (COUPLING-DEFS READ3 p9): a definition's copy
rescheduled to fit a line's timestep drops a first-use offset that no wait
or sync writes. The gate writes d1's first pulse at offset 4; the call
starts at 8. Timestep 1 puts it at 12; timestep 8 should put it at 16."""
import cudaq_pulse as pulse
from cudaq_pulse.controller import DriveLine, ReadoutLine

T = "!pulse.drive_line, !pulse.tone"
TIMED = "pulse.schedule_state = #pulse.schedule_state<timed>"
MOD = f"""
module {{
  func.func private @g(%d0: !pulse.drive_line, %t0: !pulse.tone, %d1: !pulse.drive_line, %t1: !pulse.tone) -> ({T}, {T})
      attributes {{pulse.length_cycles = 16 : i64, {TIMED}}} {{
    %n = arith.constant 8 : i64
    %amp = arith.constant 0.2 : f64
    %zero = arith.constant 0.0 : f64
    %w = pulse.square %n, %amp, %zero : i64, f64, f64 -> !pulse.waveform
    %a1, %at1 = pulse.drive %d0, %w, %t0 <{{duration_cycles = 8 : i64, start_cycles = 0 : i64}}>
        : !pulse.drive_line, !pulse.waveform, !pulse.tone -> {T}
    %b1, %bt1 = pulse.drive %d1, %w, %t1 <{{duration_cycles = 8 : i64, start_cycles = 4 : i64}}>
        : !pulse.drive_line, !pulse.waveform, !pulse.tone -> {T}
    return %a1, %at1, %b1, %bt1 : {T}, {T}
  }}
  func.func @shot(%qa: !pulse.qudit, %qb: !pulse.qudit) {{
    %a, %at = pulse.get_drive_line %qa : (!pulse.qudit) -> ({T})
    %b, %bt = pulse.get_drive_line %qb : (!pulse.qudit) -> ({T})
    %n = arith.constant 8 : i64
    %amp = arith.constant 0.1 : f64
    %zero = arith.constant 0.0 : f64
    %w = pulse.square %n, %amp, %zero : i64, f64, f64 -> !pulse.waveform
    %a0, %at0 = pulse.drive %a, %w, %at : !pulse.drive_line, !pulse.waveform, !pulse.tone -> {T}
    %a2, %at2, %b2, %bt2 = pulse.call @g(%a0, %at0, %b, %bt) : ({T}, {T}) -> ({T}, {T})
    return
  }}
}}"""
system = pulse.quantum_system("transmon_surface17")
for step in (1, 2, 4, 8):
    cs = pulse.ControlSystem(controllers=[
        pulse.Controller(drive_lines=[DriveLine(0)], readout_lines=[ReadoutLine(0)]),
        pulse.Controller(drive_lines=[DriveLine(1)], readout_lines=[ReadoutLine(1)], cycles_per_timestep=step),
    ])
    for policy in ("asap", "alap"):
        try:
            p = pulse.load(MOD, entry="shot", qudits=system.qudits[:2], control_system=cs, schedule=policy)
            print(f"timestep {step} {policy}:", [(e.qudit, e.start_cycles, e.duration_cycles) for e in p.schedule if e.kind == "drive"])
        except Exception as e:  # noqa: BLE001
            print(f"timestep {step} {policy}: {type(e).__name__}: {str(e)[:240]}")
