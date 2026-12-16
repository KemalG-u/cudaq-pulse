"""Past the walk-out bound: v1 vs v2 last phase; lacking lower/export agree?"""
import sys
from _tc_read.fuzz1 import lower, NO_TONE

A = """
def k(a, b, f: float, g: float):
    da = get_drive_line(a)
    db = get_drive_line(b)
    ta = da.tone
    tb = db.tone
    v = da.tones[(0, 2)]
    shift_frequency(ta, g)
    shift_frequency(tb, f)
    shift_frequency(v, g)
    drive(da, square(12, 0.184))
    for _ in range(TRIPS):
        wait(db, 13)
        set_phase(ta, 0.654)
    shift_phase(ta, 2.377)
    drive(da, square(4, 0.126))
    drive(da, square(6, 0.094), tone=tb)
    drive(da, square(20, 0.059), tone=v)
"""
B = """
def k(a, b, f: float, g: float):
    da = get_drive_line(a)
    db = get_drive_line(b)
    ra = get_readout_line(a)
    rb = get_readout_line(b)
    ta = da.tone
    tb = db.tone
    v = da.tones[(0, 2)]
    shift_frequency(ta, -70000.0)
    shift_frequency(tb, f)
    shift_frequency(v, f)
    m = readout(ra, square(20, 0.05))
    if m:
        wait(da, 4)
    shift_frequency(tb, 150000.0)
    set_phase(tb, 2.145)
    drive(da, square(12, 0.042), tone=v)
    drive(db, square(12, 0.157))
    for _ in range(2):
        wait(db, 40)
        for _ in range(TRIPS):
            wait(db, 1)
            shift_phase(v, -0.478)
            sync(da, db, ra, rb)
        shift_frequency(v, -20000.0)
    drive(da, square(6, 0.162))
    drive(db, square(4, 0.098))
    drive(da, square(12, 0.039), tone=v)
"""

def plays(events, out):
    for e in events:
        if e["kind"] == "loop":
            plays(e["body"], out)
        elif e["kind"] in ("drive", "play"):
            out.append(e)
    return out

if __name__ == "__main__":
  for name, src in (("A", A), ("B", B)):
      for trips in [int(x) for x in sys.argv[1:]]:
          s = src.replace("TRIPS", str(trips))
          _, low = lower(s, 1.0, 0, None)
          one = [e for e in low.export_to_controller()["events"] if e["kind"] == "drive"][-1]["phase_rad"] if trips <= 20000 else "-"
          two = [t["phase_rad"] for t in plays(low.export_to_controller(version=2)["events"], [])[-1]["tones"]]
          r = []
          for step in ("lower", "export"):
              try:
                  _, lk = lower(s, 1.0, 0, NO_TONE)
                  lk.schedule
                  if step == "export":
                      r.append(str([t["phase_rad"] for t in plays(lk.export_to_controller(version=2)["events"], [])[-1]["tones"]]))
                  r.append(step + " ok")
              except Exception as e:
                  r.append(step + " " + type(e).__name__)
          print(name, trips, "v1", one, "v2", two, "|", ", ".join(r), flush=True)
