"""The step a pumped operator coupling (a^2 b^dagger, strength 0) gets, and what a coarser one changes."""
import time, warnings
import numpy as np
import cudaq_pulse as pulse
from cudaq_pulse.quantum_systems import Coupling, OscillatorModel, PhysicalQudit
from cudaq_pulse.quantum_systems.tuning import Table
from cudaq_pulse.runtime import simulate as S


def ex2(a, b):
    return a @ a @ b.conj().T


@pulse.kernel
def hold(storage, buffer, pump: float, buffer_drive: float, duration):
    sl, bl = get_drive_line(storage), get_drive_line(buffer)
    pl = get_coupling_line(storage, buffer)
    sync(sl, bl, pl)
    drive(pl, square(duration, pump), tone=pl.tone)
    drive(bl, square(duration, buffer_drive))


try:
    from cudaq_pulse.quantum_systems.cat import CatModel
    one = pulse.quantum_system("cat_chain:1")
    qs = one.replace(model=CatModel(cats={0: 1}, photons=2.0, levels={0: 14, 1: 4}))
    tag = "head cat_chain:1"
except ImportError:
    from cudaq_pulse.quantum_systems.base import MicrowaveDrive
    import math
    md = MicrowaveDrive(amplitude_scale_rad_per_ns=2 * 2 * math.pi * 10e6 * 1e-9)
    qs = pulse.quantum_system(name="cat-like", qudits={
        0: PhysicalQudit(0, 4e9, 100.0, 150.0, anharmonicity_hz=-1e4, label="C0", drive=md),
        1: PhysicalQudit(1, 7e9, 0.016, 0.032, label="B0", drive=md)},
        couplings=[Coupling((0, 1), 0.0, operator=ex2, control=Table((-1.0, 0.0, 1.0), (-1e6, 0.0, 1e6)))],
        model=OscillatorModel({0: 14, 1: 4}), clock_ghz=1.0)
    tag = "main OscillatorModel + operator=a^2 b^dag"
lowered = pulse.compile(hold, quantum_system=qs)
print(tag, "fastest:", S._fastest(qs._description, (0, 1), None))
print(tag, "default step ns:", S._default_step(lowered.lower(qs.qudit("C0"), qs.qudit("B0"), 1.0, -0.2, 300 * pulse.ns) if hasattr(lowered, "lower") else lowered, qs._description))
ref = None
for dt in (None, 0.25, 1.0):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        t = time.perf_counter()
        kw = {} if dt is None else {"dt_ns": dt}
        r = pulse.simulate(hold, qs.qudit("C0"), qs.qudit("B0"), 1.0, -0.2, 300 * pulse.ns, **kw)
        wall = time.perf_counter() - t
    rho = np.asarray(r.density_matrix)
    if ref is None:
        ref = rho
    print(f"{tag} dt={dt}: wall {wall:.2f}s max|rho-rho_default|={np.abs(rho-ref).max():.2e} warnings={[str(x.message)[:160] for x in w]}")
