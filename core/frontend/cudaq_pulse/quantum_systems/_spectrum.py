# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Qudits whose levels and drive come from the user's own model of them.

A qudit may give its levels' energies (``PhysicalQudit(..., energies_hz=)``)
and the matrix of its drive operator in its eigenbasis
(``Drive(operator=)``), as plain numbers. ``PhysicalQudit.from_spectrum``
asks an object for both: any object with ``eigenvals(evals_count=)`` and
``matrixelement_table(operator, evals_count=)`` (a scqubits qubit, for one).
Nothing here imports the package such an object comes from; its energy
unit is read from that package only if the caller has loaded it.

Loaded only where a qudit gives either, so that a system of ladders never
loads it.
"""

from __future__ import annotations

import math
import numbers
import sys
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from .._errors import InvalidTypeError, InvalidValueError, Problem, _hide

# pytest leaves this module's lines out of a PulseError's traceback.
__tracebackhide__ = _hide

if TYPE_CHECKING:
    from .base import PhysicalQudit

# Hz per energy unit, by the name a package's ``get_units()`` gives.
_UNITS = {"GHz": 1.0e9, "MHz": 1.0e6, "kHz": 1.0e3, "Hz": 1.0}
# Relative difference within which two frequencies are the same.
_SAME = 1.0e-9


def as_matrix(given: Any, what: str) -> Any:
    """*given* as a square complex numpy matrix: an array-like, or an object
    that gives one by ``.full()`` (a QuTiP operator) or ``.to_numpy()`` (a
    table)."""
    import numpy as np

    for method in ("full", "to_numpy"):
        convert = getattr(given, method, None)
        if callable(convert) and not isinstance(given, np.ndarray):
            given = convert()
            break
    try:
        matrix = np.asarray(given, dtype=np.complex128)
    except (TypeError, ValueError):
        raise InvalidTypeError(
            f"{what} is a matrix (an array-like, or an object with .full() or .to_numpy()); "
            f"got {type(given).__name__}"
        ) from None
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or matrix.shape[0] < 2:
        shape = " x ".join(map(str, matrix.shape)) or "scalar"
        raise InvalidValueError(f"{what} is a square matrix of 2 or more levels; got {shape}")
    if not np.all(np.isfinite(matrix)):
        raise InvalidValueError(f"{what} has a non-finite entry")
    return matrix


def frozen(matrix: Any) -> tuple[tuple[Any, ...], ...]:
    """*matrix* as rows of numbers: floats where it is real, else complex."""
    import numpy as np

    if not np.any(matrix.imag):
        return tuple(tuple(row) for row in matrix.real.tolist())
    return tuple(tuple(row) for row in matrix.tolist())


def drive_operator(given: Any) -> tuple[tuple[Any, ...], ...]:
    """What ``Drive(operator=given)`` holds: a Hermitian matrix as rows of
    numbers."""
    import numpy as np

    matrix = as_matrix(given, "the drive operator")
    if not np.allclose(matrix, matrix.conj().T, rtol=0.0, atol=1e-9 * np.abs(matrix).max()):
        raise InvalidValueError(
            "the drive operator is a Hermitian matrix (an observable such as n or phi, in the "
            "qudit's eigenbasis); this one is not"
        )
    return frozen(matrix)


def neighbour_elements(operator: Any, levels: int) -> list[float]:
    """The sizes of *operator*'s elements between neighbouring levels
    ``(k, k + 1)`` of its first *levels* levels, relative to its 0-1
    element: what the simulator drives a qudit by, as a ladder by
    ``sqrt(k + 1)``."""
    if levels > len(operator):
        raise InvalidValueError(
            f"the drive operator gives {len(operator)} levels, and {levels} are asked for; "
            "give the matrix at as many levels as the qudit is simulated with"
        )
    first = abs(operator[0][1])
    if first == 0.0:
        raise InvalidValueError(
            "the drive operator's 0-1 element is 0: it does not drive the qudit's 0-1 "
            "transition, which its drive scale is the Rabi rate of; give the operator that "
            "drives it (phi_operator for a fluxonium driven by flux, say)"
        )
    return [abs(operator[k][k + 1]) / first for k in range(levels - 1)]


def level_energies(given: Any, index: int) -> tuple[float, ...]:
    """What ``PhysicalQudit(..., energies_hz=given)`` holds: floats, at least
    two, the first 0."""
    try:
        energies = tuple(float(e) for e in given)
    except (TypeError, ValueError):
        raise InvalidTypeError(
            f"energies_hz of qudit {index} are its levels' energies in Hz from its ground "
            f"level, a sequence of numbers; got {type(given).__name__}"
        ) from None
    return energies


def energy_problems(qudit: PhysicalQudit, where: str) -> list[Problem]:
    """The problems with *qudit*'s ``energies_hz``: two or more finite
    numbers from 0, in order, its 0-1 energy its ``frequency_hz`` and its
    level 2 its anharmonicity's."""
    energies = qudit.energies_hz
    assert energies is not None
    path = f"{where}.energies_hz"
    found = []
    if (
        len(energies) < 2
        or energies[0] != 0.0
        or not all(map(math.isfinite, energies))
        or any(b < a for a, b in zip(energies, energies[1:], strict=False))
    ):
        found.append(
            Problem(
                "are not two or more finite energies in Hz from the ground level (0.0), in order",
                path=path,
                value=list(energies),
                fix="give each level's energy in Hz minus the ground level's, lowest first",
            )
        )
        return found
    frequency = qudit.frequency_hz
    if frequency.__class__ is not float or not _same(frequency, energies[1]):
        found.append(
            Problem(
                f"put level 1 at {energies[1]!r} Hz, and frequency_hz is {frequency!r}",
                path=path,
                value=list(energies),
                fix="give frequency_hz as the 0-1 energy, energies_hz[1], in Hz",
            )
        )
    alpha = qudit.anharmonicity_hz
    if len(energies) > 2 and alpha is not None:
        expected = energies[2] - 2.0 * energies[1]
        if not math.isclose(alpha, expected, rel_tol=_SAME, abs_tol=1e-3):
            found.append(
                Problem(
                    f"put level 2 at {energies[2]!r} Hz, an anharmonicity of {expected!r} Hz, "
                    f"and anharmonicity_hz is {alpha!r}",
                    path=path,
                    value=list(energies),
                    fix="give anharmonicity_hz as energies_hz[2] - 2 energies_hz[1], or None",
                )
            )
    return found


def _same(a: float, b: float) -> bool:
    return math.isclose(a, b, rel_tol=_SAME, abs_tol=1e-3)


def energy_unit(circuit: Any) -> tuple[float, str]:
    """Hz per energy unit of *circuit*, and the unit's name: what
    ``get_units()`` of the package *circuit*'s class comes from gives, if the
    caller has loaded that package (it is never imported here); else GHz."""
    root = type(circuit).__module__.partition(".")[0]
    package = sys.modules.get(root)
    units = getattr(package, "get_units", None)
    if callable(units):
        name = str(units())
        if name not in _UNITS:
            raise InvalidValueError(
                f"{root} states its energies in {name!r}; the energies taken are in "
                f"{', '.join(_UNITS)}"
            )
        return _UNITS[name], name
    return _UNITS["GHz"], "GHz"


def _decay_us(
    circuit: Any, given: float | None, method: str, per_us: float, name: str
) -> tuple[float, str]:
    """A decay time in microseconds and where it came from: *given*, else
    ``circuit.<method>()`` in the circuit's time unit (*per_us* of them in a
    microsecond), else 0 (no decay), as when it gives infinity."""
    if given is not None:
        return given, "given"
    ask = getattr(circuit, method, None)
    if not callable(ask):
        return 0.0, f"none given and {type(circuit).__name__} has no {method}(): 0 (no decay)"
    try:
        value = float(ask())
    except Exception as error:  # noqa: BLE001 - anyone's model
        raise InvalidValueError(
            f"{type(circuit).__name__}.{method}() raised {type(error).__name__}: {error}; "
            f"give {name}= yourself"
        ) from None
    if value == math.inf:
        # No channel of the model limits it.
        return 0.0, f"{method}() gave inf: 0 (no decay)"
    if not math.isfinite(value) or value < 0.0:
        raise InvalidValueError(
            f"{type(circuit).__name__}.{method}() gave {value!r}; give {name}= yourself"
        )
    return value / per_us, f"{method}()"


# The operators a circuit is driven through when ``drive=`` names none, in
# order: the first whose table drives the 0-1 transition is taken.
_DRIVES = ("n_operator", "phi_operator", "sx_operator")


def _table(circuit: Any, operator: str, levels: int) -> tuple[Any, str]:
    """The matrix of *circuit*'s *operator* in its eigenbasis at *levels*
    levels, and where it came from: ``matrixelement_table(operator,
    evals_count=levels)``; where the circuit has no such table (an
    oscillator, whose eigenbasis is its number basis), ``operator()``
    itself."""
    name = type(circuit).__name__
    table = getattr(circuit, "matrixelement_table", None)
    if callable(table):
        try:
            return table(operator, evals_count=levels), f"matrixelement_table({operator!r})"
        except Exception as error:  # noqa: BLE001 - anyone's model
            refused = f"{type(error).__name__}: {error}"
    else:
        refused = "it has no matrixelement_table"
    method = getattr(circuit, operator, None)
    if not callable(method):
        raise InvalidValueError(
            f"the drive operator {operator!r} of {name}: matrixelement_table refused it "
            f"({refused}), and {name} has no method {operator}(); its operators are "
            f"{', '.join(_operators(circuit)) or 'none named *_operator'}"
        )
    try:
        made = method()
    except Exception as error:  # noqa: BLE001 - anyone's model
        raise InvalidValueError(
            f"the drive operator {operator!r} of {name}: matrixelement_table refused it "
            f"({refused}), and {operator}() raised {type(error).__name__}: {error}"
        ) from None
    return made, f"{operator}() as its eigenbasis matrix (matrixelement_table: {refused})"


def _operators(circuit: Any) -> list[str]:
    return [m for m in dir(circuit) if m.endswith("_operator") and not m.startswith("_")]


def _node_charges(circuit: Any) -> list[str]:
    """The charges of a circuit of several nodes, by node: ``n1_operator``,
    ``n_2_operator`` and the like."""
    charges = []
    for m in _operators(circuit):
        digits = m[1:-9].lstrip("_")
        if m[0] == "n" and digits.isdigit():
            charges.append((int(digits), m))
    return [m for _, m in sorted(charges)]


def _default_drive(circuit: Any, levels: int) -> tuple[Any, str]:
    """The drive operator of a circuit given no ``drive=``: the first of
    ``_DRIVES``, then of its node charges (``n1_operator``, ...), whose table
    drives its 0-1 transition, else ``a + a^dagger`` of its
    ``annihilation_operator``."""
    name = type(circuit).__name__
    tried = []
    for operator in (*_DRIVES, *_node_charges(circuit), "annihilation_operator"):
        try:
            table, source = _table(circuit, operator, levels)
            matrix = as_matrix(table, f"{name}.{operator}")[:levels, :levels]
        except (InvalidTypeError, InvalidValueError):
            continue
        if operator == "annihilation_operator":
            matrix, source = matrix + matrix.conj().T, f"a + a^dagger of {source}"
        # A 0-1 element a millionth of the largest is a selection rule's
        # zero left by the eigensolver.
        if abs(matrix[0, 1]) > 1e-6 * float(abs(matrix).max()):
            return matrix, source
        tried.append(f"{operator} (its 0-1 element is 0)")
    raise InvalidValueError(
        f"from_spectrum found no operator of {name} that drives its 0-1 transition"
        + (f" among {', '.join(tried)}" if tried else "")
        + f"; give drive= the name of one ({', '.join(_operators(circuit)) or 'it names none'})"
        " or its matrix in the eigenbasis"
    )


def from_spectrum(
    cls: type,
    index: int,
    circuit: Any,
    levels: int,
    drive: Any,
    t1_us: float | None,
    t2_star_us: float | None,
    fields: dict[str, Any],
) -> Any:
    """``PhysicalQudit.from_spectrum``: see there."""
    import numpy as np

    from .base import Drive, MicrowaveDrive

    if levels.__class__ is not int or levels < 2:
        raise InvalidValueError(f"levels is an int, 2 or more; got {levels!r}")
    name = type(circuit).__name__
    if not callable(getattr(circuit, "eigenvals", None)):
        raise InvalidTypeError(
            f"from_spectrum asks the circuit for eigenvals(evals_count=...), which a {name} "
            "does not have"
        )
    scale, unit = energy_unit(circuit)
    values = np.sort(np.asarray(circuit.eigenvals(evals_count=levels), dtype=float))
    if values.shape != (levels,):
        raise InvalidValueError(
            f"{name}.eigenvals(evals_count={levels}) gave {values.size} energies, not {levels}"
        )
    energies = ((values - values[0]) * scale).tolist()
    if drive is None:
        matrix, drive_source = _default_drive(circuit, levels)
    elif isinstance(drive, str):
        table, drive_source = _table(circuit, drive, levels)
        matrix = as_matrix(table, f"the drive operator of {name}")
    else:
        matrix, drive_source = as_matrix(drive, f"the drive operator of {name}"), "given"
    if matrix.shape[0] < levels:
        raise InvalidValueError(
            f"the drive operator of {name} gives {matrix.shape[0]} levels, and levels is {levels}"
        )
    matrix = matrix[:levels, :levels]
    per_us = scale * 1.0e-6
    t1, t1_source = _decay_us(circuit, t1_us, "t1_effective", per_us, "t1_us")
    t2, t2_source = _decay_us(circuit, t2_star_us, "t2_effective", per_us, "t2_star_us")
    given_drive = fields.pop("drive", None)
    if given_drive is None:
        made_drive: Drive = MicrowaveDrive(operator=matrix)
    else:
        made_drive = given_drive.replace(operator=matrix)
    module = type(circuit).__module__
    package = sys.modules.get(module.partition(".")[0])
    record: dict[str, Any] = {
        "class": f"{module}.{type(circuit).__qualname__}",
        "version": str(getattr(package, "__version__", "")),
        "energy_unit": unit,
        "levels": levels,
        "energies_hz": f"eigenvals(evals_count={levels})",
        "drive_operator": drive_source,
        "t1_us": t1_source,
        "t2_star_us": t2_source,
    }
    if "tuning" not in fields:
        tuning = _flux_tuning(circuit, scale)
        if tuning is not None:
            fields["tuning"] = tuning
            record["tuning"] = tuning.source
    metadata = dict(fields.pop("metadata", None) or {})
    metadata["from_spectrum"] = record
    alpha = energies[2] - 2.0 * energies[1] if levels > 2 else None
    return cls(
        index,
        energies[1],
        t1,
        t2,
        anharmonicity_hz=alpha,
        energies_hz=energies,
        drive=made_drive,
        metadata=metadata,
        **fields,
    )


def _flux_tuning(circuit: Any, scale: float) -> Any:
    """The ``FluxTuning`` of a circuit that states an asymmetric SQUID
    transmon (``EJmax``, ``EC``, ``d`` and ``flux``, at offset charge 0),
    so its coupling line moves it; else None."""
    from .tuning import FluxTuning

    values = [getattr(circuit, name, None) for name in ("EJmax", "EC", "d", "flux")]
    if any(not isinstance(v, numbers.Real) for v in values) or getattr(circuit, "ng", 0.0) != 0.0:
        return None
    ej_max, ec, asymmetry, flux = (float(v) for v in values)  # type: ignore[arg-type]
    # The circuit is periodic and even in flux: idle at the equal point in
    # [0, 1/2].
    idle = flux % 1.0
    idle = min(idle, 1.0 - idle)
    return FluxTuning(
        ec_hz=ec * scale,
        ej_max_hz=ej_max * scale,
        asymmetry=abs(asymmetry),
        idle_flux=idle,
        source=f"{type(circuit).__qualname__}: EJmax, EC, d, flux",
    )


def has_spectrum(qudit: Any) -> bool:
    """Whether *qudit* gives its own energies or drive operator."""
    from .base import _SCALED_DRIVES

    drive = qudit.drive
    return qudit.energies_hz is not None or (
        drive.__class__ in _SCALED_DRIVES and drive.operator is not None
    )


def spectra_of(qudits: Mapping[int, Any]) -> list[int]:
    """The indices of *qudits* that give their own energies or drive operator."""
    return [i for i, q in qudits.items() if has_spectrum(q)]


def matrix_data(matrix: tuple[tuple[Any, ...], ...]) -> Any:
    """*matrix* (rows of numbers) as a system file holds it: rows of floats,
    or ``{"real": rows, "imag": rows}`` for a complex one."""
    if all(v.__class__ is float for row in matrix for v in row):
        return [list(row) for row in matrix]
    return {
        "real": [[complex(v).real for v in row] for row in matrix],
        "imag": [[complex(v).imag for v in row] for row in matrix],
    }


def matrix_from_data(data: Any) -> Any:
    """A matrix as ``matrix_data`` writes it, as nested lists of numbers."""
    if isinstance(data, Mapping) and set(data) == {"real", "imag"}:
        real, imag = data["real"], data["imag"]
        try:
            return [
                [complex(r, i) for r, i in zip(rr, ii, strict=True)]
                for rr, ii in zip(real, imag, strict=True)
            ]
        except (TypeError, ValueError):
            raise InvalidValueError(
                "a complex matrix is written as {real: rows, imag: rows} of the same shape"
            ) from None
    return data


# ── A whole device ───────────────────────────────────────────────────────────


def _in_eigenbasis(subsystem: Any, operator: Any, levels: int) -> tuple[Any, str]:
    """*operator* of *subsystem*, as an interaction names it, as a matrix in
    the subsystem's eigenbasis at *levels* levels: a name or a method of the
    subsystem (its ``matrixelement_table``, ``_table``), or a matrix in the
    subsystem's own basis, turned by its ``eigensys(evals_count=)``."""
    name = getattr(operator, "__name__", None)
    if isinstance(operator, str) or (
        callable(operator) and getattr(operator, "__self__", None) is subsystem and name
    ):
        table, source = _table(
            subsystem, operator if isinstance(operator, str) else str(name), levels
        )
        return as_matrix(table, source)[:levels, :levels], source
    if callable(operator):
        operator = operator()
    matrix = as_matrix(operator, f"an operator of {type(subsystem).__name__}")
    eigensys = getattr(subsystem, "eigensys", None)
    if not callable(eigensys):
        raise InvalidValueError(
            f"an interaction gives an operator of {type(subsystem).__name__} as a matrix, which "
            "is turned into its eigenbasis by its eigensys(evals_count=), and it has none"
        )
    vectors = _vectors(eigensys(evals_count=levels)[1])
    return vectors.conj().T @ matrix @ vectors, "a matrix in its own basis, by eigensys()"


def _vectors(vectors: Any) -> Any:
    import numpy as np

    full = getattr(vectors, "full", None)
    return np.asarray(full() if callable(full) else vectors, dtype=np.complex128)


def _linear(energies: list[float]) -> bool:
    """Whether *energies* are evenly spaced: a linear mode's."""
    step = energies[1]
    return all(abs(e - k * step) <= _SAME * step * k for k, e in enumerate(energies))


def _dispersive_shift(
    qudit: Any, mode: Any, g: float, xq: Any, xr: Any
) -> tuple[float, list[float]]:
    """chi of *mode* read through *qudit*: half the change of its frequency
    between the qudit's levels 0 and 1, with the term ``g Xq Xr``, by exact
    diagonalisation of the two (the dressed state with the most of each
    bare state); and the qudit's levels dressed by the mode in its ground
    level, from 0."""
    import numpy as np

    eq, er = np.asarray(qudit.energies_hz), np.asarray(mode.energies_hz)
    dq, dr = len(eq), len(er)
    h = np.kron(np.diag(eq), np.eye(dr)) + np.kron(np.eye(dq), np.diag(er)) + g * np.kron(xq, xr)
    values, vectors = np.linalg.eigh(h)

    def dressed(i: int, j: int) -> float:
        return float(values[int(np.argmax(np.abs(vectors[i * dr + j, :])))])

    chi = ((dressed(1, 1) - dressed(1, 0)) - (dressed(0, 1) - dressed(0, 0))) / 2.0
    return chi, [dressed(k, 0) - dressed(0, 0) for k in range(dq)]


def system_from_spectrum(
    space: Any,
    name: str,
    levels: Any,
    drive: Any,
    resonators: Any,
    readouts: Any,
    decay: dict[str, Any],
    options: dict[str, Any],
) -> Any:
    """``QuantumSystem.from_spectrum``: see there."""
    from .._device import quantum_system
    from .base import Coupling, DispersiveReadout
    from .models import TransmonModel

    if getattr(space, "subsystem_list", None) is None:
        if hasattr(space, "hilbertspace"):
            # A sweep over a device: read at the parameters its space holds.
            space = space.hilbertspace
        elif callable(getattr(space, "add_interaction", None)):
            # An analysis that makes the space with its interactions.
            space = space.add_interaction()
    subsystems = list(getattr(space, "subsystem_list", None) or [space])
    interactions = list(getattr(space, "interaction_list", None) or [])

    def levels_of(i: int, subsystem: Any) -> int:
        if isinstance(levels, Mapping):
            given = levels.get(i)
        else:
            given = levels
        if given is None:
            given = getattr(subsystem, "truncated_dim", None) or 3
        return int(given)

    def drive_of(i: int) -> Any:
        return drive.get(i) if isinstance(drive, Mapping) else drive

    made = []
    for i, subsystem in enumerate(subsystems):
        made.append(PhysicalQuditOf(i, subsystem, levels_of(i, subsystem), drive_of(i), decay))
    # Each interaction as (subsystem a, subsystem b, g in Hz, Xa, Xb).
    terms = []
    scale = energy_unit(space if subsystems == [space] else subsystems[0])[0]
    for k, term in enumerate(interactions):
        operators = list(getattr(term, "operator_list", None) or [])
        g = getattr(term, "g_strength", None)
        if len(operators) != 2 or g is None:
            raise InvalidValueError(
                f"interaction_list[{k}] is not a term g Xa Xb of two subsystems (its "
                "operator_list and g_strength); write it as one, or leave it out"
            )
        (a, xa), (b, xb) = operators
        la, lb = made[a].levels, made[b].levels
        ma = _in_eigenbasis(subsystems[a], xa, la)[0]
        mb = _in_eigenbasis(subsystems[b], xb, lb)[0]
        if getattr(term, "add_hc", False):
            raise InvalidValueError(
                f"interaction_list[{k}] adds its Hermitian conjugate (add_hc=True); give it as a "
                "product of two Hermitian operators, as g n_a n_b"
            )
        terms.append((a, b, complex(g).real * scale, ma, mb))

    # Each linear mode reads the qudit it couples to most strongly (by
    # |g <0|Xq|1> <0|Xr|1>|), each qudit by one mode at most; *readouts*
    # ({mode: qudit}) pairs by hand.
    def linear(i: int) -> bool:
        return _linear(list(made[i].qudit.energies_hz or ()))

    def element(m: Any) -> float:
        return float(abs(m[0, 1])) if m.shape[0] > 1 else 0.0

    given_pairs = dict(readouts or {})
    partners: dict[int, set[int]] = {}
    strength: dict[tuple[int, int], float] = {}
    for a, b, g, ma, mb in terms:
        partners.setdefault(a, set()).add(b)
        partners.setdefault(b, set()).add(a)
        for r, q, mr, mq in ((a, b, ma, mb), (b, a, mb, ma)):
            if linear(r) and not linear(q):
                strength[(r, q)] = strength.get((r, q), 0.0) + abs(g) * element(mr) * element(mq)
    roles: dict[int, str] = {}
    wanted: dict[int, str] = {}
    for i in range(len(made)):
        if not linear(i):
            if i in given_pairs:
                raise InvalidValueError(
                    f"readouts pairs subsystem {i}, which is no linear mode; readouts maps "
                    "a resonator's subsystem to the qudit's it reads"
                )
            continue
        given = resonators.get(i) if isinstance(resonators, Mapping) else resonators
        if given not in (None, "auto", "readout", "mode"):
            raise InvalidValueError(
                f"resonators gives subsystem {i} {given!r}; a linear mode is a 'readout' "
                "resonator of a qudit it couples to, or a 'mode' of its own"
            )
        if i in given_pairs:
            q = given_pairs[i]
            if given == "mode":
                raise InvalidValueError(
                    f"subsystem {i} is a 'mode' in resonators and reads qudit {q} in readouts; "
                    "give it one of the two"
                )
            if (i, q) not in strength:
                raise InvalidValueError(
                    f"readouts pairs subsystem {i} with subsystem {q}, which it does not couple "
                    f"to; it couples to subsystems {sorted(partners.get(i, ()))}"
                )
            given = "readout"
        if given == "readout" and not any(r == i for r, _ in strength):
            raise InvalidValueError(
                f"subsystem {i} is a linear mode coupled to no qudit (subsystems "
                f"{sorted(partners.get(i, ()))}); a readout resonator couples to a qudit: give "
                f"resonators={{{i}: 'mode'}}"
            )
        wanted[i] = "mode" if given == "mode" else ("readout" if given == "readout" else "auto")
    reads: dict[int, int] = {}  # mode -> the qudit it reads
    read_by: dict[int, int] = {}
    # Each mode's candidate: the qudit given by hand, else the one it couples
    # to most strongly. Where two want one qudit, a mode coupled to it alone
    # (a dedicated readout resonator) wins, then the stronger pair.
    candidate: dict[int, int] = {}
    for (r, q), value in strength.items():
        if wanted.get(r) == "mode":
            continue
        if r in given_pairs:
            candidate[r] = given_pairs[r]
        elif r not in candidate or value > strength[(r, candidate[r])]:
            candidate[r] = q
    ranked = sorted(
        candidate.items(),
        key=lambda pair: (
            pair[0] not in given_pairs,
            len(partners.get(pair[0], ())),
            -strength[pair],
        ),
    )
    for r, q in ranked:
        if q in read_by:
            continue
        reads[r], read_by[q] = q, r
    for i, want in wanted.items():
        if want == "readout" and i not in reads:
            raise InvalidValueError(
                f"subsystem {i} is to be a readout resonator, but the qudit it couples to most "
                f"strongly (subsystem {candidate[i]}) is read by subsystem "
                f"{read_by[candidate[i]]} (given by hand, coupled to it alone, or more "
                "strongly); pair them by hand with readouts={resonator: qudit}"
            )
        # A mode coupled to its qudit alone is absorbed into it; one coupled
        # to more keeps its couplings (nothing dropped) and stays a qudit.
        roles[i] = "readout" if i in reads and partners.get(i) == {reads[i]} else "mode"
    readouts_of: dict[int, Any] = {}
    # A qudit's levels dressed by a readout resonator that is no mode of its
    # own, and the resonator.
    dressed: dict[int, tuple[list[float], int]] = {}
    through: dict[int, int] = {}  # qudit -> the mode it is read through
    kept = [i for i in range(len(made)) if roles.get(i) != "readout"]
    index = {i: n for n, i in enumerate(kept)}
    couplings = []
    for a, b, g, ma, mb in terms:
        if roles.get(a) == "readout" or roles.get(b) == "readout":
            q, r, xq, xr = (b, a, mb, ma) if roles.get(a) == "readout" else (a, b, ma, mb)
            chi, levels_hz = _dispersive_shift(made[q].qudit, made[r].qudit, g, xq, xr)
            dressed[q] = (levels_hz, r)
            readouts_of[q] = DispersiveReadout(
                frequency_hz=made[r].qudit.frequency_hz, dispersive_shift_hz=chi
            )
            continue
        for r, q, xr, xq in ((a, b, ma, mb), (b, a, mb, ma)):
            if reads.get(r) == q:
                chi, _ = _dispersive_shift(made[q].qudit, made[r].qudit, g, xq, xr)
                readouts_of[q] = DispersiveReadout(
                    frequency_hz=made[r].qudit.frequency_hz, dispersive_shift_hz=chi
                )
                through[q] = r
        couplings.append(Coupling((index[a], index[b]), g, operator=(ma, mb)))
    qudits = {}
    for i in kept:
        q = made[i].qudit
        changes: dict[str, Any] = {"index": index[i]}
        metadata = {**dict(q.metadata), "subsystem": i}
        if i in through:
            changes["readout"] = readouts_of[i]
            metadata["from_spectrum"] = {
                **dict(metadata.get("from_spectrum", {})),
                "readout": (
                    f"through subsystem {through[i]}, which couples to more than this qudit and "
                    "stays a qudit with all its couplings"
                ),
            }
        elif i in readouts_of:
            changes["readout"] = readouts_of[i]
            energies, r = dressed[i]
            changes["energies_hz"] = energies
            changes["frequency_hz"] = energies[1]
            if len(energies) > 2:
                changes["anharmonicity_hz"] = energies[2] - 2.0 * energies[1]
            source = dict(metadata.get("from_spectrum", {}))
            source["energies_hz"] = (
                f"{source.get('energies_hz', 'eigenvals()')}, dressed by its readout "
                f"resonator (subsystem {r}) in its ground level"
            )
            metadata["from_spectrum"] = source
        label = getattr(subsystems[i], "id_str", None)
        if isinstance(label, str) and label:
            changes["label"] = label
        changes["metadata"] = metadata
        qudits[index[i]] = q.replace(**changes)
    model = TransmonModel(levels={index[i]: made[i].levels for i in kept})
    return quantum_system(name=name, qudits=qudits, couplings=couplings, model=model, **options)


class PhysicalQuditOf:
    """A subsystem of a device as a qudit, with the levels it was taken at."""

    __slots__ = ("qudit", "levels")

    def __init__(self, i: int, subsystem: Any, levels: int, drive: Any, decay: dict[str, Any]):
        from .base import PhysicalQudit

        self.levels = levels
        t1 = decay["t1_us"]
        t2 = decay["t2_star_us"]
        self.qudit = PhysicalQudit.from_spectrum(
            i,
            subsystem,
            levels=levels,
            drive=drive,
            t1_us=t1.get(i) if isinstance(t1, Mapping) else t1,
            t2_star_us=t2.get(i) if isinstance(t2, Mapping) else t2,
        )
