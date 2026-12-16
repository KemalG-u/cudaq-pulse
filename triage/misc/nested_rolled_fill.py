"""REVISIT 2026-12-08 (DD-STAGGER READ1): a rolled outer loop of 2+ trips
with a drive before an inner loop and a drive at the end of the inner body
leaves the inner window unfilled ("no statement to write it before or
after"); written out, every round fills."""
import cudaq_pulse as pulse
from tests._handles import Q


@pulse.kernel
def echo(qudit, window):
    line = get_drive_line(qudit)
    lead = (window - 40) // 2
    wait(line, lead)
    drive(line, square(40, 0.1))
    wait(line, window - 40 - lead)


def nested(outer, inner):
    @pulse.kernel
    def k(a, b, c):
        da = get_drive_line(a)
        dc = get_drive_line(c)
        for _ in range(outer):
            drive(dc, square(40, 0.1))
            for _ in range(inner):
                drive(da, square(2000, 0.1))
                sync(da, dc)
                drive(dc, square(40, 0.1))
    return k


rule = pulse.IdleReplacement(echo, threshold=100, qudits=[Q[2]])
for outer, inner in ((2, 1), (2, 2), (3, 2)):
    for name, threshold in (("rolled", 0), ("unrolled", 10**6)):
        try:
            p = pulse.compile(nested(outer, inner), unroll_threshold=threshold).replace_idle(rule).lower(Q[0], Q[1], Q[2])
            print(f"outer={outer} inner={inner} {name}:", [(w.start, w.end, w.rounds, w.result[:70]) for w in p.idle_windows if w.qudit == 2])
        except Exception as e:  # noqa: BLE001
            print(f"outer={outer} inner={inner} {name}: {type(e).__name__}: {str(e)[:240]}")
