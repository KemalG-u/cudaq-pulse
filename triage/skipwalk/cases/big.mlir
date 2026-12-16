module {
  func.func private @x(%d: !pulse.drive_line, %t: !pulse.tone) -> (!pulse.drive_line, !pulse.tone)
      attributes {pulse.length_cycles = 40 : i64, pulse.schedule_state = #pulse.schedule_state<timed>} {
    %n = arith.constant 40 : i64
    %amp = arith.constant 0.25 : f64
    %zero = arith.constant 0.0 : f64
    %w = pulse.square %n, %amp, %zero : i64, f64, f64 -> !pulse.waveform
    %d1, %t1 = pulse.drive %d, %w, %t <{duration_cycles = 40 : i64, start_cycles = 0 : i64}>
        : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    return %d1, %t1 : !pulse.drive_line, !pulse.tone
  }
  func.func @shot(%qa: !pulse.qudit) {
    %a, %at = pulse.get_drive_line %qa : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %cn = arith.constant 100000000 : index
    %o:2 = scf.for %i = %c0 to %cn step %c1 iter_args(%a0 = %a, %at0 = %at) -> (!pulse.drive_line, !pulse.tone) {
      %a1, %at1 = pulse.call @x(%a0, %at0) : (!pulse.drive_line, !pulse.tone) -> (!pulse.drive_line, !pulse.tone)
      scf.yield %a1, %at1 : !pulse.drive_line, !pulse.tone
    }
    return
  }
}
