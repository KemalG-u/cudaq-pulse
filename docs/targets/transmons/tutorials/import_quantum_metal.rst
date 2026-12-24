..
   SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
   SPDX-License-Identifier: Apache-2.0

Import a Chip from Its Layout
=============================

A chip drawn in Quantum Metal reaches a Hamiltonian in two steps: Metal's
electrostatics gives the capacitance of every metal island, and its lumped
model turns those capacitances, the junctions and the inductors into a
scqubits ``HilbertSpace``. cudaq-pulse takes the lumped model as it is and
asks it for that space. It imports nothing of Metal or scqubits.

What you'll learn:

- how a layout becomes qudits and couplings in one call;
- how to keep a bus resonator a mode of its own;
- what an analysis object has to offer, so any layout tool can do the same.

The Metal blocks are shown with what they printed on Quantum Metal 0.10.2
and scqubits 5.0; they are not run with the page. The last section runs
without either. Its code is also one Python script,
:download:`import_quantum_metal.py <../../../tutorials/scripts/import_quantum_metal.py>`.
:doc:`import_scqubits` covers the import itself.

Draw the chip and find its capacitance
--------------------------------------

Two TransmonPockets 1.6 mm apart and a bus bar beneath them, in a design
with a sample holder; Metal's local electrostatics finds the capacitance of
each island, with the package walls as ground:

.. code-block:: python
   :class: fragment

   import gmsh
   import numpy as np
   import pandas as pd
   from qiskit_metal import designs
   from qiskit_metal.analyses.fem import solver as fem
   from qiskit_metal.qlibrary.qubits.transmon_pocket import TransmonPocket
   from qiskit_metal.qlibrary.sample_shapes.rectangle import Rectangle

   design = designs.MultiPlanar({}, overwrite_enabled=True)
   design.variables["sample_holder_top"] = "890um"
   design.variables["sample_holder_bottom"] = "1650um"
   for i, x in enumerate([-0.8, 0.8]):
       TransmonPocket(design, f"Q{i}", options=dict(pos_x=f"{x}mm", pos_y="0.5mm", pad_gap="30um"))
   Rectangle(design, "bus", options=dict(pos_x="0mm", pos_y="-0.02mm", width="2.4mm", height="0.08mm"))

   gmsh.initialize()
   for option in ("General.NumThreads", "Mesh.MaxNumThreads1D", "Mesh.MaxNumThreads2D", "Mesh.MaxNumThreads3D"):
       gmsh.option.setNumber(option, 1)  # one thread: the same layout meshes the same way
   package = fem.package_from_design(design, eps_r=11.45)
   mesh = fem.mesh_package(package, h_metal=0.1, h_max=1.5, h_junction=0.04, r_junction=0.15)
   solved = fem.Electrostatics(mesh, order=2)
   n = len(solved.names)
   c = np.zeros((n + 1, n + 1))
   c[:n, :n] = solved.C * 1e15  # fF
   c[:n, n] = c[n, :n] = -c[:n, :n].sum(axis=1)
   c[n, n] = -c[:n, n].sum()
   names = [*solved.names, "ground"]
   cap = pd.DataFrame(c, index=names, columns=names)
   print(names)
   print(f"{-cap.loc['Q0.pad_top', 'Q0.pad_bot']:.1f} fF")

.. code-block:: text
   :class: output

   ['Q0.pad_top', 'Q0.pad_bot', 'Q1.pad_top', 'Q1.pad_bot', 'bus.rectangle', 'ground']
   46.3 fF

One junction across each pocket's pads and an inductor from the bus to
ground make the lumped model: a transmon per junction and the bus an LC
resonator.

.. code-block:: python
   :class: fragment

   from qiskit_metal.analyses.quantization.lom_core_analysis import Cell, CompositeSystem, Subsystem

   pads = {i: (f"Q{i}.pad_top", f"Q{i}.pad_bot") for i in range(2)}
   cell = Cell(dict(
       cap_mat=cap,
       ind_dict={pads[0]: 10.0, pads[1]: 10.5, ("bus.rectangle", "ground"): 2.0},  # nH
       jj_dict={pads[i]: f"j{i}" for i in range(2)},
   ))
   model = CompositeSystem(
       subsystems=[
           Subsystem(name="Q0", sys_type="TRANSMON", nodes=["j0"], q_opts=dict(ng=0.0, ncut=22, truncated_dim=4)),
           Subsystem(name="Q1", sys_type="TRANSMON", nodes=["j1"], q_opts=dict(ng=0.0, ncut=22, truncated_dim=4)),
           Subsystem(name="bus", sys_type="LUMPED_RESONATOR", nodes=["bus.rectangle"], q_opts=dict(truncated_dim=3)),
       ],
       cells=[cell],
       grd_node="ground",
       nodes_force_keep=["bus.rectangle"],
   )

Import the model
----------------

``QuantumSystem.from_spectrum`` calls the model's ``add_interaction()`` for
its space. The lumped model's energies are in MHz, so scqubits is told so
first:

.. code-block:: python
   :class: fragment

   import scqubits as scq

   import cudaq_pulse as pulse

   scq.set_units("MHz")
   system = pulse.QuantumSystem.from_spectrum(model, name="pair", t1_us=80.0, t2_star_us=60.0)
   print(system.physical_qudits[0].readout is not None)

.. code-block:: text
   :class: output

   True

The bus couples to both pockets, more strongly to Q0, so by the import's
rule it reads Q0. It is a bus, not a readout resonator: say so, and it stays
a qudit of its own with both couplings:

.. code-block:: python
   :class: fragment

   system = pulse.QuantumSystem.from_spectrum(
       model, name="pair", resonators={2: "mode"}, t1_us=80.0, t2_star_us=60.0
   )
   for index, q in system.physical_qudits.items():
       read = "-" if q.readout is None else f"read at {q.readout.frequency_hz / 1e9:.3f} GHz"
       print(index, f"{q.frequency_hz / 1e9:.3f} GHz", read)
   print([(c.qudits, f"{c.strength_hz / 1e6:.1f} MHz") for c in system.couplings])

.. code-block:: text
   :class: output

   0 5.690 GHz -
   1 5.497 GHz -
   2 6.893 GHz -
   [((0, 1), '1.2 MHz'), ((0, 2), '-59.3 MHz'), ((1, 2), '-59.2 MHz')]

Every pair of islands couples through the inverse capacitance, so the
pockets couple to each other directly (1.2 MHz) as well as through the bus.
A program on Q0 alone takes Q1 and the bus in at second order; one whose
couplings are too strong for that is refused, and names the qudit to give a
line.

On a layout of many pockets, each with a readout pad, every pad couples to
every pocket a little. Each pad reads the pocket it couples to most
strongly; ``readouts={pad: pocket}`` pairs them as the design means them.

What a layout tool has to offer
-------------------------------

Any object whose ``add_interaction()`` returns a space with a
``subsystem_list`` and an ``interaction_list`` imports the same way; the
space need not come from scqubits. Here, a model of one transmon and its
readout resonator, its levels given as tables in GHz:

.. code-block:: python

   import numpy as np

   import cudaq_pulse as pulse
   from cudaq_pulse.quantum_systems import DispersiveReadout


   class Table:
       """Levels and the matrix of one operator, as a circuit model gives them."""

       def __init__(self, energies, operator):
           self._energies, self._operator = np.asarray(energies), np.asarray(operator)

       def eigenvals(self, evals_count):
           return self._energies[:evals_count]

       def matrixelement_table(self, operator, evals_count):
           return self._operator[:evals_count, :evals_count]


   class Term:
       def __init__(self, g, first, second):
           self.g_strength, self.operator_list = g, [first, second]


   class Space:
       def __init__(self, subsystems, terms):
           self.subsystem_list, self.interaction_list = subsystems, terms


   class LumpedModel:
       def add_interaction(self):
           transmon = Table(
               [0.0, 4.8738, 9.5186],
               [[0.0, 1.1544, 0.0], [1.1544, 0.0, 1.5946], [0.0, 1.5946, 0.0]],
           )
           a = np.diag(np.sqrt([1.0, 2.0]), 1)
           resonator = Table([0.0, 7.0, 14.0], a + a.T)
           return Space(
               [transmon, resonator], [Term(0.06, (0, "n_operator"), (1, "n_operator"))]
           )


   system = pulse.QuantumSystem.from_spectrum(
       LumpedModel(), name="one", t1_us=80.0, t2_star_us=60.0
   )
   q = system.physical_qudits[0]
   print(sorted(system.physical_qudits))  # [0]
   print(f"{q.frequency_hz / 1e9:.4f} GHz")  # 4.8712 GHz
   assert isinstance(q.readout, DispersiveReadout)
   assert q.readout.dispersive_shift_hz is not None
   print(f"{q.readout.dispersive_shift_hz / 1e6:.3f} MHz")  # -0.299 MHz

The resonator couples to the transmon alone, so it is the transmon's
readout, and the transmon's levels are those it dresses.

Where to go next
----------------

- :doc:`choose_control_hardware` costs a chip of hundreds of pockets,
  imported this way, against several control systems.
- :doc:`../../../user_guide/device_models` lists every rule of the import.
