..
   SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
   SPDX-License-Identifier: Apache-2.0

..
   The one table of what the transmon target can do today. The target page
   and the status page include it, so it is kept current in this one place.

.. list-table:: The transmon target: what runs today
   :header-rows: 1
   :widths: 40 14 46

   * - Part
     - Today
     - Where it is, or what it needs
   * - The shipped systems ``transmon_surface17`` and ``transmon_lattice:N``
     - Built
     - ``pulse.quantum_system(name)``; :doc:`/targets/transmons/transmon_surface17`
       shows the first.
   * - Drives, detuning, decay and dephasing
     - Modeled
     - From the system's frequencies, anharmonicities, T1 and T2 star, with
       the level above the qubit's own, so a drive can leak to it.
   * - Couplings between qudits
     - Modeled
     - Always on, at the strengths the system states.
   * - Readout
     - Modeled
     - Ideal by default; with ``pulse.simulate(..., readout="model")`` an
       outcome goes through the qudit's calibrated readout errors.
   * - Coupling lines (flux pulses)
     - Modeled on the CPU
     - A kernel drives a baseband pulse on a coupling line, and the CPU
       simulation moves the qudit's frequency or the pair's exchange with
       it. Such a program compiles for a control system, which checks its
       coupling lines' limits, and is not exported yet. The calibrated CZ still holds its duration in a
       schedule and sends no pulse, so a program does not entangle qudits
       through it. A CZ kept as a calibration definition, which drives each
       qudit's own coupling line, does:
       :doc:`/targets/transmons/tutorials/flux_cz`.
