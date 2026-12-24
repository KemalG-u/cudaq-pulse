..
   SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
   SPDX-License-Identifier: Apache-2.0

Import a Chip from Its Circuit Model
====================================

A chip is often designed in a circuit model first: scqubits, for one, gives
each transmon's levels and matrix elements, and a ``HilbertSpace`` joins
them into a chip. cudaq-pulse takes such a model as it is. It asks the
objects for their levels and matrix elements and builds the quantum system
from the answers. It imports nothing of the package that made them.

What you'll learn:

- how one circuit becomes a qudit with its own levels and drive operator;
- how a whole chip becomes qudits, couplings and readout resonators in one
  call;
- what a simulation does with the qudits a program leaves out;
- how readout resonators are paired with qudits, and how to pair them by
  hand;
- how a flux-tunable transmon gets a coupling line.

The code on this page runs without scqubits: the models are small classes
written here, with the two methods cudaq-pulse asks for. The blocks that use
scqubits itself show the same calls on scqubits objects, with what they
printed on scqubits 5.0; they are not run with the page. All the code that
runs is also one Python script,
:download:`import_scqubits.py <../../../tutorials/scripts/import_scqubits.py>`.

One circuit, one qudit
----------------------

``PhysicalQudit.from_spectrum`` takes any object with two methods:
``eigenvals(evals_count)``, its lowest levels, and
``matrixelement_table(operator, evals_count)``, the matrix of one of its
operators between those levels. Here is a transmon that answers both, from
the Cooper-pair box in the charge basis, in GHz:

.. code-block:: python

   import math

   import numpy as np

   import cudaq_pulse as pulse
   from cudaq_pulse.quantum_systems import DispersiveReadout, PhysicalQudit


   class Transmon:
       """The levels of H = 4 EC n^2 - EJ cos(phi), in GHz."""

       def __init__(self, ej, ec, ncut=30):
           n = np.arange(-ncut, ncut + 1)
           size = 2 * ncut + 1
           h = np.diag(4 * ec * n**2.0) - 0.5 * ej * (
               np.eye(size, k=1) + np.eye(size, k=-1)
           )
           self._energies, self._states = np.linalg.eigh(h)
           self._n = np.diag(n.astype(float))

       def eigenvals(self, evals_count):
           return self._energies[:evals_count]

       def matrixelement_table(self, operator, evals_count):
           states = self._states[:, :evals_count]
           return states.T @ self._n @ states

Import it at four levels:

.. code-block:: python

   qudit = PhysicalQudit.from_spectrum(
       0, Transmon(ej=20.0, ec=0.25), levels=4, t1_us=80.0, t2_star_us=60.0
   )
   assert qudit.anharmonicity_hz is not None
   print(f"{qudit.frequency_hz / 1e9:.4f} GHz")  # 6.0635 GHz
   print(f"{qudit.anharmonicity_hz / 1e6:.1f} MHz")  # -277.4 MHz
   print(qudit.metadata["from_spectrum"]["drive_operator"])  # matrixelement_table('n_operator')

The qudit keeps all four levels (``qudit.energies_hz``), not only a
frequency and an anharmonicity, and its drive operator is the charge
operator's matrix in its own eigenbasis. Its ``metadata`` records where each
value came from. A π pulse simulates on those levels:

.. code-block:: python

   @pulse.kernel
   def pi_pulse(q, amp: float):
       drive(get_drive_line(q), square(200, amp))


   one = pulse.quantum_system(name="one", qudits={0: qudit})
   result = pulse.simulate(pi_pulse.lower(one.qudits[0], math.pi / 100.0))
   print(f"{result.level_population(1):.4f}")  # 0.9990

The drive of a qudit of its own levels couples each level to the next by the
ratio of its matrix element to the 0-1 one, with level *k* turning at *k*
times the 0-1 frequency. The pulse leaves 0.1% in level 2.

The same import from scqubits:

.. code-block:: python
   :class: fragment

   import scqubits as scq

   transmon = scq.Transmon(EJ=20.0, EC=0.25, ng=0.0, ncut=30, truncated_dim=4)
   qudit = PhysicalQudit.from_spectrum(0, transmon, levels=4, t1_us=80.0, t2_star_us=60.0)
   print(f"{qudit.frequency_hz / 1e9:.4f} GHz, {qudit.anharmonicity_hz / 1e6:.1f} MHz")
   print(qudit.metadata["from_spectrum"]["class"], qudit.metadata["from_spectrum"]["version"])

.. code-block:: text
   :class: output

   6.0635 GHz, -277.4 MHz
   scqubits.core.transmon.Transmon 5.0

Energies are read in the unit the package states (scqubits' ``get_units()``,
read only if it is already loaded), GHz otherwise. T1 and T2* are the ones
given, else the object's ``t1_effective()`` and ``t2_effective()``.

A whole chip in one call
------------------------

``QuantumSystem.from_spectrum`` takes a whole chip: an object with a
``subsystem_list`` and an ``interaction_list`` of terms ``g Xa Xb`` (each
with an ``operator_list`` of two (subsystem, operator) pairs and a
``g_strength``). Two transmons, coupled by charge, and a readout resonator on
the first:

.. code-block:: python

   class Resonator:
       def __init__(self, ghz, levels=4):
           self._energies = ghz * np.arange(levels)
           a = np.diag(np.sqrt(np.arange(1.0, levels)), 1)
           self._x = a + a.T

       def eigenvals(self, evals_count):
           return self._energies[:evals_count]

       def matrixelement_table(self, operator, evals_count):
           return self._x[:evals_count, :evals_count]


   class Term:
       def __init__(self, g, first, second):
           self.g_strength, self.operator_list = g, [first, second]


   class Chip:
       def __init__(self, subsystems, terms):
           self.subsystem_list, self.interaction_list = subsystems, terms


   q0, q1 = Transmon(ej=20.0, ec=0.25), Transmon(ej=17.0, ec=0.24)
   r0 = Resonator(7.5)
   chip = Chip(
       [q0, q1, r0],
       [
           Term(0.004, (0, "n_operator"), (1, "n_operator")),
           Term(0.05, (0, "n_operator"), (2, "n_operator")),
       ],
   )
   system = pulse.QuantumSystem.from_spectrum(
       chip, name="chip", levels=4, t1_us=80.0, t2_star_us=60.0
   )
   print(sorted(system.physical_qudits))  # [0, 1]
   q = system.physical_qudits[0]
   print(f"{q.frequency_hz / 1e9:.4f} GHz")  # 6.0606 GHz
   assert isinstance(q.readout, DispersiveReadout)
   assert q.readout.frequency_hz is not None and q.readout.dispersive_shift_hz is not None
   print(f"{q.readout.frequency_hz / 1e9:.2f} GHz")  # 7.50 GHz, its readout
   print(f"{q.readout.dispersive_shift_hz / 1e6:.3f} MHz")  # -0.518 MHz, its dispersive shift
   coupling = system.couplings[0]
   assert coupling.strength_hz is not None
   print(coupling.qudits, f"{coupling.strength_hz / 1e6:.1f} MHz")  # (0, 1) 4.0 MHz

The resonator, a linear mode (evenly spaced levels) coupled to qudit 0
alone, is no qudit of its own: it is qudit 0's ``DispersiveReadout``, at its
frequency, with the dispersive shift the coupling gives. Qudit 0's levels
are those the resonator dresses, in its ground level: 2.9 MHz below the
bare 6.0635 GHz. The charge coupling between the transmons is a ``Coupling``
that states its operator, the two charge matrices in the qudits' eigenbases.

The same chip from scqubits:

.. code-block:: python
   :class: fragment

   q0 = scq.Transmon(EJ=20.0, EC=0.25, ng=0.0, ncut=30, truncated_dim=4)
   q1 = scq.Transmon(EJ=17.0, EC=0.24, ng=0.0, ncut=30, truncated_dim=4)
   r0 = scq.Oscillator(E_osc=7.5, truncated_dim=4)
   space = scq.HilbertSpace([q0, q1, r0])
   space.add_interaction(g_strength=0.004, op1=q0.n_operator, op2=q1.n_operator)
   space.add_interaction(
       g_strength=0.05,
       op1=q0.n_operator,
       op2=(r0.creation_operator() + r0.annihilation_operator(), r0),
   )
   system = pulse.QuantumSystem.from_spectrum(space, name="chip", levels=4, t1_us=80.0, t2_star_us=60.0)
   q = system.physical_qudits[0]
   print(sorted(system.physical_qudits), f"{q.frequency_hz / 1e9:.4f} GHz, chi {q.readout.dispersive_shift_hz / 1e6:.3f} MHz")

.. code-block:: text
   :class: output

   [0, 1] 6.0606 GHz, chi -0.518 MHz

A ``ParameterSweep`` imports at the parameters its ``hilbertspace`` holds,
and an analysis whose ``add_interaction()`` returns the space (Quantum
Metal's lumped model, :doc:`import_quantum_metal`) imports that space.

Qudits a program leaves out
---------------------------

A program on qudit 0 alone still feels qudit 1: a coupling that states its
operator takes a qudit the program has no line on in at second order, with
that qudit in its ground level. Each simulated level moves, and two
simulated qudits that share a left-out one are coupled through it:

.. code-block:: python

   result = pulse.simulate(
       pi_pulse.lower(system.qudits[0], math.pi / 100.0), levels={0: 3}
   )
   print(f"{result.level_population(1):.4f}")  # 0.9987

Second order holds while each element of the coupling is small against the
detuning it crosses. The simulation refuses past a twentieth: at four
levels, qudit 0's level 3 with qudit 1 in level 0 is 22.67 MHz from level 2
with qudit 1 in level 1, too close for an element of 9.7 MHz:

.. code-block:: python

   try:
       pulse.simulate(pi_pulse.lower(system.qudits[0], math.pi / 100.0))
   except pulse.UnsupportedError as error:
       print(str(error).split(";")[0][-75:])  # is 0.426 of the 22.67 MHz between them, more than the 0.05 second order holds to

The message names the coupling and says what to do: give qudit 1 a line, so
it is simulated, or simulate fewer levels, as above. Against the same
qudits simulated in full, second order at a ratio of 0.034 or less keeps
the level shifts within 0.16% and the ZZ it mediates within 1.2%.

Readout resonators and their qudits
-----------------------------------

On a real layout a resonator couples to more than its own qudit. Each linear
mode reads the qudit it couples to most strongly, by
:math:`|g\,\langle 0|X_q|1\rangle\langle 0|X_r|1\rangle|`, and each qudit is
read by one mode at most. A mode coupled to more than its qudit stays a
qudit of its own, with every coupling: nothing is dropped. Here resonator 2
also couples to transmon 1, more weakly than to transmon 0, and transmon 1
has a resonator of its own:

.. code-block:: python

   crossed = Chip(
       [q0, q1, r0, Resonator(7.2)],
       [
           Term(0.004, (0, "n_operator"), (1, "n_operator")),
           Term(0.05, (0, "n_operator"), (2, "n_operator")),
           Term(0.05, (1, "n_operator"), (3, "n_operator")),
           Term(0.01, (1, "n_operator"), (2, "n_operator")),
       ],
   )
   paired = pulse.QuantumSystem.from_spectrum(
       crossed, name="crossed", levels=3, t1_us=80.0, t2_star_us=60.0
   )
   print(len(paired.couplings))  # 3
   for index, q in paired.physical_qudits.items():
       read = "-"
       if q.readout is not None and q.readout.frequency_hz is not None:
           read = f"{q.readout.frequency_hz / 1e9:.1f} GHz"
       print(index, q.metadata["subsystem"], read)
   # 0 0 7.5 GHz
   # 1 1 7.2 GHz
   # 2 2 -

Transmon 0 is read through resonator 2, which stays qudit 2 with both its
couplings; resonator 3 couples to transmon 1 alone and is folded into it.
Where two modes want one qudit, a mode coupled to it alone wins, then the
stronger pair, and the other reads nothing. ``readouts=`` pairs by hand,
``{resonator: qudit}`` by subsystem:

.. code-block:: python

   by_hand = pulse.QuantumSystem.from_spectrum(
       crossed, name="crossed", levels=3, readouts={2: 1}, t1_us=80.0, t2_star_us=60.0
   )
   for index, q in by_hand.physical_qudits.items():
       read = "-"
       if q.readout is not None and q.readout.frequency_hz is not None:
           read = f"{q.readout.frequency_hz / 1e9:.1f} GHz"
       print(index, q.metadata["subsystem"], read)
   # 0 0 -
   # 1 1 7.5 GHz
   # 2 2 -
   # 3 3 -

Resonator 3 then finds transmon 1 taken and stays a qudit of its own.
``resonators={3: "mode"}`` keeps a mode from reading anything.

A flux-tunable transmon
-----------------------

A circuit that states an asymmetric SQUID, ``EJmax``, ``EC``, ``d`` and
``flux`` at offset charge 0 (scqubits' ``TunableTransmon`` does), gives its
qudit a ``FluxTuning``, so its coupling line moves it:

.. code-block:: python

   class TunableTransmon(Transmon):
       def __init__(self, ej_max, ec, d, flux):
           self.EJmax, self.EC, self.d, self.flux, self.ng = ej_max, ec, d, flux, 0.0
           ej = ej_max * math.sqrt(
               math.cos(math.pi * flux) ** 2 + (d * math.sin(math.pi * flux)) ** 2
           )
           super().__init__(ej=ej, ec=ec)


   tunable = PhysicalQudit.from_spectrum(
       0, TunableTransmon(30.0, 0.25, 0.3, 0.1), levels=4, t1_us=80.0, t2_star_us=60.0
   )
   print(tunable.tuning)
   assert tunable.tuning is not None
   f01, alpha = tunable.tuning(0.05)
   print(f"{(f01 - tunable.frequency_hz) / 1e6:.1f} MHz")  # -218.2 MHz
   moved = TunableTransmon(30.0, 0.25, 0.3, 0.15).eigenvals(2)
   print(f"{((moved[1] - moved[0]) * 1e9 - tunable.frequency_hz) / 1e6:.1f} MHz")  # -218.2 MHz

.. code-block:: text
   :class: output

   FluxTuning(ec_hz=250000000.0, ej_max_hz=30000000000.0, asymmetry=0.3, idle_flux=0.1, source='TunableTransmon: EJmax, EC, d, flux')
   -218.2 MHz
   -218.2 MHz

A 0.05 flux-quantum step moves the qudit as the circuit itself, rebuilt at
the new flux, says. In a simulation, a pulse on the coupling line moves the
qudit's levels by the tuning's change of its 0-1 frequency and
anharmonicity: levels 0 to 2 follow the circuit exactly, higher levels as a
ladder's. A 200 ns step turns a superposition by the phase that change
gives:

.. code-block:: python

   @pulse.kernel
   def flux_step(q, amplitude: float):
       drive(get_coupling_line(q), square(400, amplitude))


   @pulse.kernel
   def rest(q):
       wait(get_drive_line(q), 400)


   flux = pulse.quantum_system(name="tunable", qudits={0: tunable})
   plus = np.array([1, 1, 0]) / math.sqrt(2)
   stepped = pulse.simulate(
       flux_step.lower(flux.qudits[0], 0.05), initial_state=plus
   ).density_matrix
   still = pulse.simulate(rest.lower(flux.qudits[0]), initial_state=plus).density_matrix
   turned = np.angle(stepped[1, 0] / still[1, 0])
   expected = np.angle(np.exp(-2j * math.pi * (f01 - tunable.frequency_hz) * 200e-9))
   print(f"{turned:.4f} {expected:.4f}")  # -2.2534 -2.2534

The tuning is the qudit's own (``EC`` and ``EJmax`` in Hz, the asymmetry,
the idle flux folded into 0 to 1/2), so the coupling line works the same
way on hardware.

Calibrate the model against the chip
------------------------------------

The import also runs the other way: a model that disagrees with the chip
can be corrected from measurements. In one such loop, with scqubits 5.0,
four tunable transmons, a bus and four readout resonators were measured by
simulated Ramsey runs on a copy of the model whose ``EJmax`` and flux
offsets were hidden. Each round fitted ``EJmax`` and the offset of each
qubit through scqubits, imported the corrected model with
``QuantumSystem.from_spectrum`` and set the flux bias again. After three
rounds, about 10 s in all, the fit against the hidden values printed:

.. code-block:: text
   :class: fragment

   q0: EJmax 30.6019 vs 30.6000 GHz, offset +0.00402 vs +0.00400
   q1: EJmax 31.5202 vs 31.5200 GHz, offset -0.00600 vs -0.00600
   q2: EJmax 28.2800 vs 28.2800 GHz, offset +0.00300 vs +0.00300
   q3: EJmax 30.2247 vs 30.2250 GHz, offset -0.00000 vs +0.00000

Every qubit ended within 16 kHz of its target frequency.

Where to go next
----------------

- :doc:`import_quantum_metal` imports a chip drawn in Quantum Metal through
  its lumped model.
- :doc:`choose_control_hardware` compiles one chip's programs for several
  control systems and compares what each costs.
- :doc:`../../../user_guide/device_models` lists every rule of the import.
