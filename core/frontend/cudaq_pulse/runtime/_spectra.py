# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Simulating qudits that give their own levels and drive operator
(``energies_hz``, ``Drive(operator=)``; ``quantum_systems._spectrum``).

Each qudit is simulated, as a ladder is, in the frame that turns level k at
k times its 0-1 frequency, in the rotating-wave approximation. Its level k
then sits at ``E_k - k f01``, and its drive is its operator's elements
between neighbouring levels relative to the 0-1 one, ``A = sum_k
|D_{k,k+1}| / |D_{01}| |k><k+1|``, in place of the ladder's ``sqrt(k +
1)``: a tone drives ``A + A^dagger``, T1 decays through ``A`` (level k to
k - 1 at ``|A_{k-1,k}|^2 / T1``), an exchange coupling is ``g (A^dagger B
+ A B^dagger)``, and a coupling that states its own operator is called
with ``A`` as the qudit's lowering operator. The levels' phases are those
that make the neighbouring elements positive, as a ladder's are: a
coupling given as two matrices in the qudits' eigenbases is turned into
that basis (``gauged``).

The simulation's attributes carry them as ``pulse.qudit_spectra``, records
of qudit, levels, each level's offset in Hz and each neighbouring element
(``attribute``). The CPU path puts them into the operators the lowering
gives (``Spectra.apply``); the GPU path's lowering does not read them yet,
and refuses such a qudit.
"""

from __future__ import annotations

import math
import re
from typing import TYPE_CHECKING, Any

import numpy as np

from .._errors import _hide

# pytest leaves this module's lines out of a PulseError's traceback.
__tracebackhide__ = _hide

if TYPE_CHECKING:
    import numpy.typing as npt

MARK = "pulse.qudit_spectra = array<f64: "
_MODES = re.compile(r"pulse\.modes = array<i64: ([^>]*)>")
_RADIANS = 2.0 * math.pi * 1.0e-9


def operator_of(qudit: Any) -> Any:
    """*qudit*'s own drive operator, or None."""
    from ..quantum_systems.base import _SCALED_DRIVES

    drive = qudit.drive
    return drive.operator if drive.__class__ in _SCALED_DRIVES else None


def phases(operator: Any, levels: int) -> npt.NDArray[np.complex128]:
    """The phases ``u_k`` of the levels that make the neighbouring elements of
    *operator* positive: ``conj(u_k) D_{k,k+1} u_{k+1} >= 0``."""
    u = np.ones(levels, dtype=np.complex128)
    for k in range(levels - 1):
        element = complex(operator[k][k + 1])
        size = abs(element)
        u[k + 1] = u[k] * (element.conjugate() / size if size else 1.0)
    return u


def lowering_of(qudit: Any, levels: int) -> npt.NDArray[np.complex128]:
    """*qudit*'s lowering operator at *levels* levels: its own drive
    operator's neighbouring elements (``_spectrum.neighbour_elements``), else
    the ladder's ``sqrt(k + 1)``."""
    operator = operator_of(qudit)
    if operator is None:
        elements = np.sqrt(np.arange(1, levels, dtype=float))
    else:
        from ..quantum_systems._spectrum import neighbour_elements

        elements = np.asarray(neighbour_elements(operator, levels))
    return np.diag(elements, 1).astype(np.complex128)


def gauged(qudit: Any, matrix: Any, levels: int, what: str) -> npt.NDArray[np.complex128]:
    """*matrix*, an operator of *qudit* in its eigenbasis, at *levels* levels,
    in the basis the simulation takes (``phases``)."""
    from .._errors import InvalidValueError

    given = np.asarray(matrix, dtype=np.complex128)
    if given.shape[0] < levels:
        raise InvalidValueError(
            f"{what} gives {given.shape[0]} levels of qudit {qudit.index}, which is simulated "
            f"with {levels}; give it at {levels} levels or more"
        )
    given = given[:levels, :levels]
    operator = operator_of(qudit)
    if operator is None:
        return given
    u = phases(operator, levels)
    return np.asarray(u.conj()[:, None] * given * u[None, :])


def attribute(
    target: Any, qudits: tuple[int, ...], dims: Any, shifts: dict[int, Any] | None = None
) -> str:
    """``pulse.qudit_spectra`` of the simulated *qudits* (levels *dims*) that
    give their own energies or drive operator at three or more levels, or
    whose levels *shifts* moves (Hz by level, by qudit: left-out qudits
    folded in, ``_operator_terms._fold``); empty if none. Each level k is
    offset from k times the 0-1 frequency the simulation gives the qudit
    (its own, or where couplings to left-out qudits move it) by
    ``E_k - k E_1`` of its own energies, plus its shift."""
    from ..quantum_systems._spectrum import has_spectrum, neighbour_elements

    model = target.model
    shifts = shifts or {}
    records: list[float] = []
    for q, d in zip(qudits, dims, strict=True):
        qudit = target.qudits[q]
        own = d >= 3 and has_spectrum(qudit)
        if not own and q not in shifts:
            continue
        if own:
            energies = model.energies_hz(qudit, d)
            operator = operator_of(qudit)
            offsets = [e - k * energies[1] for k, e in enumerate(energies)]
        else:
            operator = None
            offsets = [0.0] * d
        elements = (
            neighbour_elements(operator, d)
            if operator is not None
            else [math.sqrt(k + 1) for k in range(d - 1)]
        )
        if q in shifts:
            offsets = [o + float(s) for o, s in zip(offsets, shifts[q], strict=True)]
        records += [float(q), float(d)]
        records += offsets
        records += elements
    if not records:
        return ""
    from ._attributes import _f64_array

    return "pulse.qudit_spectra = " + _f64_array(records)


class Spectra:
    """The ``pulse.qudit_spectra`` of a simulation's attributes, by mode: each
    mode's level offsets (Hz) and the factor by which each element of its
    ladder's neighbouring band becomes its own (``element / sqrt(k + 1)``)."""

    __slots__ = ("offsets", "factors")

    def __init__(self, base: str) -> None:
        text = base.partition(MARK)[2].partition(">")[0]
        values = [float(v) for v in text.split(",")]
        modes = _MODES.search(base)
        assert modes is not None
        mode_of = {int(q): i for i, q in enumerate(modes.group(1).split(","))}
        self.offsets: dict[int, npt.NDArray[np.float64]] = {}
        self.factors: dict[int, npt.NDArray[np.float64]] = {}
        at = 0
        while at < len(values):
            q, d = int(values[at]), int(values[at + 1])
            at += 2
            mode = mode_of[q]
            self.offsets[mode] = np.asarray(values[at : at + d])
            at += d
            elements = np.asarray(values[at : at + d - 1])
            at += d - 1
            self.factors[mode] = elements / np.sqrt(np.arange(1, d, dtype=float))

    @staticmethod
    def of(base: str) -> Spectra | None:
        """The spectra *base* holds, or None (a system of ladders)."""
        return Spectra(base) if MARK in base else None

    def _factor(self, factor: Any) -> Any:
        """*factor* (mode, levels, data) with its neighbouring band made the
        mode's own, if it is a ladder operator of a mode with a spectrum (a
        matrix with nothing off that band); else *factor*."""
        mode, d, data = factor
        scale = self.factors.get(mode)
        if scale is None:
            return factor
        values = np.asarray(data, dtype=float)
        matrix = (values[0::2] + 1j * values[1::2]).reshape((d, d), order="F")
        band = np.diag(np.diag(matrix, 1), 1) + np.diag(np.diag(matrix, -1), -1)
        if not np.any(band) or np.any(matrix - band):
            return factor
        k = np.arange(d - 1)
        matrix = matrix.copy()
        matrix[k, k + 1] *= scale
        matrix[k + 1, k] *= scale
        flat = matrix.ravel(order="F")
        return (mode, d, np.column_stack((flat.real, flat.imag)).ravel().tolist())

    def apply(self, program: Any) -> Any:
        """*program*, an operator program of the lowering, with each spectrum
        mode's level offsets added as a static term and its drives and
        decays through its own elements: every term of one factor that turns
        (a drive) and every collapse operator of one factor."""
        hamiltonian = []
        for term in program[1]:
            factors = term[4]
            if term[2] and len(factors) == 1:
                term = (*term[:4], [self._factor(factors[0])])
            hamiltonian.append(term)
        for mode, offsets in self.offsets.items():
            d = offsets.size
            diagonal = np.diag(offsets).astype(np.complex128).ravel(order="F")
            data = np.column_stack((diagonal.real, diagonal.imag)).ravel().tolist()
            hamiltonian.append((_RADIANS, 0.0, 0, [], [(mode, d, data)]))
        collapse = [(*c[:4], [self._factor(c[4][0])]) if len(c[4]) == 1 else c for c in program[2]]
        return (program[0], hamiltonian, collapse, *program[3:])
