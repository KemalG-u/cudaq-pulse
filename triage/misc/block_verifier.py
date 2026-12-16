"""REVISIT 2026-12-08: pulse.schedule_block's verifier does not check a
coupling line used across the block boundary. Control: a drive line."""
from cudaq_pulse._native import _cudaq_pulse_native as native

BODY = """module attributes {{pulse.coupling_lines}} {{
func.func @captured(%c0: {line}, %t0: !pulse.tone) {{
  %t1 = pulse.schedule_block asap (%t0) : (!pulse.tone) -> (!pulse.tone) {{
  ^bb0(%t: !pulse.tone):
    %n = arith.constant 8 : i64
    %a = arith.constant 0.1 : f64
    %z = arith.constant 0.0 : f64
    %w = pulse.square %n, %a, %z : i64, f64, f64 -> !pulse.waveform
    {use}
    pulse.yield %t : !pulse.tone
  }}
  return
}}
}}"""
cases = {
    "drive line (control)": BODY.format(line="!pulse.drive_line", use="%d1, %t2 = pulse.drive %c0, %w, %t : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone"),
    "coupling line": BODY.format(line="!pulse.coupling_line", use="%c1 = pulse.drive_baseband %c0, %w : !pulse.coupling_line, !pulse.waveform -> !pulse.coupling_line"),
}
for name, text in cases.items():
    try:
        native.MLIRPipeline().parse_to_module(text)
        print(name, ": accepted by the verifier")
    except Exception as e:  # noqa: BLE001
        print(name, ": refused:", str(e)[:200].replace("\n", " "))
