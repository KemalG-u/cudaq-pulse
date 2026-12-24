..
   SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
   SPDX-License-Identifier: Apache-2.0

Import a Device from Its Circuit Model
======================================

A qudit, or a whole chip, can come from the user's own model of it: a
circuit object that gives its levels and matrix elements, and a space that
joins such objects with interaction terms. scqubits objects and Quantum
Metal's lumped model are such models, and so is any object with the same
methods. cudaq-pulse calls those methods and imports nothing of the package
that made the objects. This page lists the rules; the tutorials
:doc:`../targets/transmons/tutorials/import_scqubits` and
:doc:`../targets/transmons/tutorials/import_quantum_metal` show them run.

One qudit: ``PhysicalQudit.from_spectrum``
------------------------------------------

.. code-block:: python
   :class: fragment

   PhysicalQudit.from_spectrum(index, circuit, *, levels, drive=None,
                               t1_us=None, t2_star_us=None, **fields)

.. list-table:: What the qudit takes from the circuit
   :header-rows: 1
   :widths: 25 75

   * - Field
     - From
   * - ``energies_hz``
     - ``circuit.eigenvals(evals_count=levels)``, less the ground level, in
       the unit the circuit's package states (scqubits' ``get_units()``,
       read only if the caller has loaded it), else GHz.
   * - ``frequency_hz``, ``anharmonicity_hz``
     - Levels 1 and 2 of those energies.
   * - ``drive.operator``
     - ``circuit.matrixelement_table(drive, evals_count=levels)`` for a
       *drive* given by name, or the matrix given. Without *drive*: the
       first of ``n_operator``, ``phi_operator``, ``sx_operator``, then the
       node charges ``n1_operator``, ``n2_operator`` and so on, whose 0-1
       element is not zero (a millionth of the largest element counts as
       zero), else ``a + a†`` of ``annihilation_operator``.
   * - ``t1_us``, ``t2_star_us``
     - As given; else ``circuit.t1_effective()`` and
       ``circuit.t2_effective()`` where the circuit has them (infinite
       means no decay, 0); else 0.
   * - ``tuning``
     - A ``FluxTuning`` for a circuit that states ``EJmax``, ``EC``, ``d``
       and ``flux`` at offset charge 0, as an asymmetric-SQUID transmon:
       ``ec_hz`` and ``ej_max_hz`` in Hz, the asymmetry ``|d|``, the idle
       flux folded into 0 to 1/2.
   * - ``metadata["from_spectrum"]``
     - Where each value came from: the circuit's class and package version,
       the energy unit, the call that gave each value.

*fields* are the qudit's other fields (``readout=``, ``calibrations=`` and
so on).

A qudit of its own levels and drive operator
--------------------------------------------

``PhysicalQudit(..., energies_hz=[...])`` gives a qudit its levels;
``Drive(operator=matrix)`` and ``MicrowaveDrive(operator=matrix)`` give the
matrix of the operator its drive couples to, in the qudit's eigenbasis, as
an array-like or an object with ``.full()`` or ``.to_numpy()``. ``from_spectrum`` fills both.
Such a qudit simulates:

- with level *k* turning at *k* times its 0-1 frequency, as a ladder's
  does, and offset from that ladder by :math:`E_k - k E_1`;
- driven, in the rotating-wave approximation, through its elements between
  neighbouring levels, each relative to the 0-1 element: the drive term is
  ``amp / 2 (A + A†)``, ``A`` holding :math:`|D_{k,k+1}| / |D_{01}|`;
- on the CPU backend. The GPU backend refuses it for now.

A pulse on its coupling line (it needs a ``tuning``) moves its levels by the
tuning's change of the 0-1 frequency and the anharmonicity: levels 0 to 2
follow the tuning exactly, higher levels as a ladder's.

A whole chip: ``QuantumSystem.from_spectrum``
---------------------------------------------

.. code-block:: python
   :class: fragment

   QuantumSystem.from_spectrum(device, /, *, name, levels=None, drive=None,
                               t1_us=None, t2_star_us=None, resonators="auto",
                               readouts=None, **options)

*device* is any of:

- an object with ``subsystem_list`` and ``interaction_list`` (a scqubits
  ``HilbertSpace``);
- an object holding one as ``hilbertspace`` (a ``ParameterSweep``, read at
  the parameters its space holds);
- an analysis whose ``add_interaction()`` returns one (Quantum Metal's
  lumped ``CompositeSystem``; call ``scqubits.set_units("MHz")`` first, its
  energies are in MHz);
- a single circuit.

Each subsystem becomes a qudit by ``PhysicalQudit.from_spectrum`` at
*levels* levels (an int, or a dict by subsystem index; else the subsystem's
``truncated_dim``, else 3). *drive*, *t1_us* and *t2_star_us* are
``from_spectrum``'s, for all or as dicts by subsystem. *options* are
``quantum_system``'s (``control_system=``, ``clock_ghz=`` and so on).

Each interaction ``g Xa Xb`` (its ``operator_list`` of two
(subsystem, operator) pairs, and ``g_strength``) becomes a
``Coupling(..., operator=(Xa, Xb))`` of the two operators' matrices in the
subsystems' eigenbases. A term with ``add_hc=True`` is refused: give it as a
product of two Hermitian operators.

Readout resonators
------------------

A subsystem whose levels are evenly spaced is a linear mode. Each linear
mode reads the qudit it couples to most strongly, by
:math:`|g\,\langle 0|X_q|1\rangle\langle 0|X_r|1\rangle|`, and each qudit is
read by one mode at most. Where two modes want one qudit, a mode coupled to
it alone wins, then the stronger pair; the other reads nothing.

.. list-table:: What becomes of a linear mode
   :header-rows: 1
   :widths: 35 65

   * - The mode
     - Becomes
   * - Reads a qudit and couples to it alone
     - That qudit's ``DispersiveReadout``, at the mode's frequency, with the
       dispersive shift of their coupling; no qudit of its own. The qudit's
       levels are those the mode dresses, in its ground level.
   * - Reads a qudit and couples to others too
     - A qudit of its own, with every coupling (nothing dropped); the qudit
       it reads gets the ``DispersiveReadout``, its levels undressed (the
       simulation takes the mode in).
   * - Reads nothing
     - A qudit of its own, with every coupling.

``readouts={resonator: qudit}``, by subsystem index, pairs by hand, before
the rule pairs the rest. ``resonators="mode"`` (or ``{3: "mode"}``) keeps
modes from reading anything; ``"readout"`` requires that a mode reads a
qudit. A hand pairing with a qudit the mode does not couple to, or a mode
that must read but whose qudit is taken, is refused, and the message says
which.

Qudits a program leaves out
---------------------------

A simulation leaves out the qudits a program has no line on. A coupling that
states its operator takes such a qudit in at second order, in its ground
level, instead of dropping it:

- each simulated level *i* moves by
  :math:`\sum_m \sum_n |M_m[n,i]|^2 / (E_i - E_n - e_m)`, *M_m* the block
  of the coupling that takes the left-out qudit from 0 to *m*;
- two simulated qudits that share a left-out one are coupled through it
  (the Schrieffer-Wolff pair term of the two couplings).

Second order holds while each element is small against the detuning it
crosses. The simulation refuses where an element is more than a twentieth of
that detuning (a ratio of 0.05, fixed). The message names the
coupling, the left-out qudit, the two levels and the ratio, and says to give
the qudit a line, or to simulate fewer levels where a top level is the one
too close.

Against the same qudits simulated in full (two tunable transmons and a
transmon coupler, three levels each), second order at a ratio of 0.034 or
less kept the level shifts within 0.16% and the ZZ it mediates within 1.2%. At
0.068 the ZZ was 8% off; at 0.33 and more,
orders of magnitude. Where the ZZ through a left-out qudit matters, give
that qudit a line. A plain exchange coupling (no operator stated) folds in
a left-out qudit as before.

The CPU backend simulates this; the GPU backend refuses it for now.

Related pages
-------------

- :doc:`quantum_systems` describes qudits and couplings stated by hand.
- :doc:`../simulation/index` lists what simulation models and what it
  leaves out.
- :doc:`../targets/transmons/tutorials/choose_control_hardware` compiles an
  imported chip for several control systems.
