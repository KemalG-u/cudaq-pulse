# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The classical calls of a simulated or emulated program: the record of
a call, a function's latency, the values that go in and come back, and
the IQ points of readouts.

The simulation of programs that call classical functions, or that read out
through a readout model, is in ``_call_tree``, which needs numpy;
``ReadoutModel`` and ``simulate_tree`` are reached through this module.
Every export imports this module, so it loads neither numpy nor
``_call_tree`` until a simulation asks for one of them.
"""

from __future__ import annotations

import math
import sys
import types
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from .._errors import InvalidTypeError, InvalidValueError, _hide, _Printable
from ..classical import ClassicalFunction

# pytest leaves this module's lines out of a PulseError's traceback.
__tracebackhide__ = _hide

if TYPE_CHECKING:
    import numpy as np

    from ._call_tree import ReadoutModel as ReadoutModel
    from ._call_tree import simulate_tree as simulate_tree


@dataclass(frozen=True)
class CallRecord(_Printable):
    """One call a path made: what went in, what came back, in time.

    ``function`` is the name it is declared with and ``compiled_name`` the
    name it is compiled and served under: a version's, such as
    ``"flip__3"``, for a function whose list lengths come from its calls.
    """

    #: The name the classical function was declared with.
    function: str
    #: The name it is compiled and served under, such as ``"flip__3"`` for a
    #: version whose list lengths come from its calls.
    compiled_name: str
    #: When the call was made, in ns from the start of the program.
    start_ns: float
    #: The argument values passed to the call.
    inputs: tuple[Any, ...]
    #: The answer returned by the call, or ``None`` when the answer came too late.
    answer: Any
    #: Whether the answer came within its timeout.
    in_time: bool


def latency_in_time_probability(function: ClassicalFunction[..., Any], timeout_ns: float) -> float:
    """P(latency <= timeout) for the function's latency, triangular on
    [min, max] with its mode at the nominal latency."""
    lo, mode, hi = function.min_latency_ns, function.nominal_latency_ns, function.max_latency_ns
    if timeout_ns >= hi:
        return 1.0
    if timeout_ns < lo:
        return 0.0
    if hi == lo:
        return 1.0
    x = timeout_ns
    if x <= mode:
        return (x - lo) ** 2 / ((hi - lo) * (mode - lo)) if mode > lo else 0.0
    return 1.0 - (hi - x) ** 2 / ((hi - lo) * (hi - mode))


def _point(value: Any) -> complex:
    return complex(value) if isinstance(value, complex) else complex(*value)


def takes_iq(function: ClassicalFunction[..., Any]) -> bool:
    return any(spec.descriptor.startswith("iq") for spec in function.args)


def _call_inputs(
    function: ClassicalFunction[..., Any],
    arguments: Sequence[tuple[int, int, Sequence[int], float]],
    outcomes: Mapping[tuple[int, tuple[int, ...]], int],
    iq: Callable[[tuple[int, tuple[int, ...]]], tuple[float, float]] | None = None,
) -> tuple[Any, ...]:
    """The handler's arguments, grouped by the function's argument types.

    *iq* gives the IQ point of a measurement, for IQ arguments."""
    values: list[Any] = []
    keys: list[tuple[int, tuple[int, ...]]] = []
    for kind, readout, iteration, number in arguments:
        key = (readout, tuple(iteration))
        keys.append(key)
        values.append(outcomes[key] if kind == 0 else number)
    grouped: list[Any] = []
    cursor = 0
    for spec in function.args:
        part = values[cursor : cursor + spec.count]
        part_keys = keys[cursor : cursor + spec.count]
        cursor += spec.count
        if spec.descriptor.startswith("bits"):
            part = [int(v != 0) for v in part]
        elif spec.descriptor.startswith("iq"):
            if iq is None:
                raise InvalidValueError(
                    f"{function.name}: IQ points are drawn per shot; simulate with shots_count"
                )
            part = [_point(iq(key)) for key in part_keys]
        elif spec.source == "integer":
            part = [int(v) for v in part]
        grouped.append(part[0] if spec.is_scalar else list(part))
    return tuple(grouped)


def _answer_values(function: ClassicalFunction[..., Any], answer: Any) -> list[float]:
    """The handler's answer as the flat list of SSA values the wait gives."""
    results = function.results
    parts = answer if len(results) > 1 else (answer,)
    if len(results) > 1 and (not isinstance(answer, (tuple, list)) or len(answer) != len(results)):
        raise InvalidTypeError(
            f"{function.name} must return {len(results)} results, got {answer!r}"
        )
    flat: list[float] = []
    for spec, part in zip(results, parts, strict=False):
        if spec.is_scalar:
            items = [part]
        else:
            items = list(part)
            if len(items) != spec.answer_count:
                from ..classical import _wrong_length

                position = [s is spec for s in results].index(True)
                raise InvalidTypeError(_wrong_length(function, position, len(items)))
        for item in items:
            flat.append(float(bool(item)) if spec.answer == "i1" else float(item))
    return flat


class IQModel:
    """Synthesized IQ points of readouts, from each qudit's
    ``DispersiveReadout``, which must give its ``dispersive_shift_hz`` and
    ``linewidth_hz``, and its ``READOUT`` calibration (a ``ReadoutPulse``;
    one with every field left out if it publishes none); a qudit without a
    readout, or with another, is ``UnsupportedError``.

    The resonator, at its ``frequency_hz`` (else at the tone its readout
    line starts the program at, so that tone sits midway between the pulled
    frequencies and a ``shift_frequency`` of it detunes the readout), is
    pulled by
    ``chi_k = (2k - 1) chi`` for qudit level ``k`` (``dispersive_shift_hz``).
    Driven at the readout tone's frequency ``f`` with field rate ``epsilon``
    it settles at

        alpha_k = epsilon / (kappa / 2 - i 2 pi (f - f_r - chi_k)),

    (``linewidth_hz``). ``epsilon`` scales with the readout pulse's
    amplitude: at the pulse's ``amplitude`` (default: the amplitude played) driving
    midway holds ``photon_number`` photons. The integrated point over
    ``integration_ns`` (else the readout's length) ``tau`` is

        sqrt(eta kappa tau) alpha_k + noise,

    with vacuum noise of variance 1/2 per quadrature and efficiency
    ``efficiency`` eta.

    A simulation evolves the qudit, its relaxation included, through the
    readout and takes the true level at the window's end; ``sample`` is
    given that level and the probabilities of the level the window started
    at (``window_starts``), inferred from the populations of all simulated
    levels at the end under the simulation's rates: a qudit that ends at
    ``|0>`` may have started at ``|2>`` and cascaded through ``|1>``.
    Without ``decay`` a point is drawn at the level the window starts at:
    no relaxation within it. With ``decay``, a qudit whose level changed in
    the window went the shortest way, one step at a time (``|2>`` to
    ``|1>`` to ``|0>``; a single change where a step has no rate), at times
    drawn from the rates of the levels it held, and integrates each level's
    point for the time it held it; one that stayed integrates its level's
    point, and changes level again only in an ``integration_ns`` longer
    than the readout. A point thus holds each level at most once in the
    window: a qudit that went back and forth in it, as thermal excitation
    allows, is not drawn (``window_starts`` has the regime).

    A readout whose tone frequency (with a ``frequency_hz``) or pulse
    amplitude (with an ``amplitude``) is not a number where it plays is
    ``UnsupportedError``.
    """

    def __init__(self, target: Any, qudits: Sequence[int], decay: bool) -> None:
        from cudaq_pulse.quantum_systems.base import DispersiveReadout, ReadoutPulse

        self.decay = decay
        self._params: dict[int, dict[str, float]] = {}
        # The qudits' T1 and thermal population, for their rates (``_rates``).
        self._decay: dict[int, tuple[Any, float]] = {}
        # By (qudit, levels): the rates; by (qudit, levels, window): the
        # window's propagator, its truncated inverse and the steady state.
        self._generators: dict[tuple[int, int], Any] = {}
        self._ladders: dict[tuple[int, int], tuple[list[list[float]], list[float]]] = {}
        # The qudits without rates: their level holds through any window.
        self._still: set[int] = set()
        self._windows: dict[tuple[int, int, float], tuple[Any, Any, Any]] = {}
        nan = math.nan
        for qudit in qudits:
            q = target.qudits[qudit]
            r = q.readout
            if not isinstance(r, DispersiveReadout):
                from .._errors import UnsupportedError

                problem = (
                    f"qudit {qudit} has no readout"
                    if r is None
                    else f"no readout model for {type(r).__name__} (qudit {qudit})"
                )
                raise UnsupportedError(
                    f"{problem}: IQ points are synthesized from a DispersiveReadout"
                )
            # DispersiveReadout._fields and ReadoutPulse._fields, in their order.
            f_r, chi, linewidth, eta, _, depletion = r._values
            pulse = q._calibrations.get("readout") or ReadoutPulse()
            _, amp, _, tau, photons = pulse._values
            if chi is None or linewidth is None:
                from .._errors import UnsupportedError

                missing = [
                    n
                    for n, v in (("dispersive_shift_hz", chi), ("linewidth_hz", linewidth))
                    if v is None
                ]
                raise UnsupportedError(
                    f"the IQ points of qudit {qudit} need its DispersiveReadout's "
                    f"{' and '.join(missing)}, which it does not give"
                )
            self._decay[qudit] = (q.t1_us, float(q.thermal_population))
            if not self._rates(q.t1_us, 0.0, 2).any() and not (
                q.t1_us.__class__ is types.MappingProxyType and any(q.t1_us.values())
            ):
                self._still.add(qudit)
            self._params[qudit] = {
                "chi": float(chi),
                "kappa": 2 * math.pi * float(linewidth) * 1e-9,
                "f_r": nan if f_r is None else float(f_r),
                "amp": nan if amp is None else float(amp),
                "photons": float(photons),
                "eta": float(eta),
                "tau": nan if tau is None else float(tau),
                "depletion": nan if depletion is None else float(depletion),
            }

    @staticmethod
    def _rates(t1_us: Any, thermal: float, levels: int) -> Any:
        """The generator ``G`` of a qudit's level populations over *levels*
        levels, per ns, as the simulation relaxes them (``dP/dt = G P``;
        ``G[to, from]`` is the rate from ``from`` to ``to``): for a number
        T1 and thermal population p the lowering and raising operators,
        ``k (1 - p) / T1`` from ``k`` to ``k - 1`` and ``k p / T1`` back,
        else ``1 / T`` for each entry ``(from, to): T`` of a T1 given per
        transition."""
        import numpy as np

        g = np.zeros((levels, levels))
        if t1_us.__class__ is types.MappingProxyType:
            for (start, to), t in t1_us.items():
                if start < levels and to < levels and start != to and float(t) > 0:
                    g[to, start] += 1 / (float(t) * 1e3)
        elif float(t1_us) > 0:
            t1 = float(t1_us) * 1e3
            for k in range(1, levels):
                g[k - 1, k] += k * (1 - thermal) / t1
                g[k, k - 1] += k * thermal / t1
        g -= np.diag(g.sum(axis=0))
        return g

    def _ladder(self, qudit: int, levels: int) -> tuple[list[list[float]], list[float]]:
        """*qudit*'s ``_rates`` over *levels* levels as lists, ``[to][from]``,
        and the rate of leaving each level, kept."""
        key = (qudit, levels)
        found = self._ladders.get(key)
        if found is None:
            g = self._generator(qudit, levels)
            found = self._ladders[key] = (g.tolist(), (-g.diagonal()).tolist())
        return found

    def _generator(self, qudit: int, levels: int) -> Any:
        """*qudit*'s ``_rates`` over *levels* levels, kept."""
        key = (qudit, levels)
        g = self._generators.get(key)
        if g is None:
            g = self._generators[key] = self._rates(*self._decay[qudit], levels)
        return g

    def depletion_ns(self, qudit: int) -> float:
        """The time the resonator takes to empty to 1% of its photons
        (its ``depletion_ns`` if given)."""
        explicit = self._params[qudit].get("depletion")
        if explicit is not None and math.isfinite(explicit):
            return explicit
        return math.log(100.0) / self._params[qudit]["kappa"]

    def center(
        self,
        qudit: int,
        level: int,
        frequency_hz: float,
        amplitude: float,
        duration_ns: float,
        start_hz: float | None = None,
    ) -> complex:
        """The noiseless integrated IQ point of *level*, read out at the tone
        *frequency_hz* on a line whose tone started the program at
        *start_hz*, where a resonator without a ``frequency_hz`` sits (None:
        at the tone). NaN is a value that is not a number."""
        p = self._params[qudit]
        kappa, chi = p["kappa"], p["chi"]
        f_r = p["f_r"]
        if not math.isfinite(frequency_hz):
            if math.isfinite(f_r):
                from .._errors import UnsupportedError

                raise UnsupportedError(
                    f"the IQ points of a readout of qudit {qudit} depend on its tone's "
                    "frequency, which is not a number where the readout plays: the readout "
                    "model computes it from constants, float arguments and the answers of "
                    "earlier calls; its DispersiveReadout's frequency_hz needs it"
                )
            if start_hz is not None and math.isfinite(start_hz):
                from .._errors import UnsupportedError

                raise UnsupportedError(
                    f"the IQ points of a readout of qudit {qudit} depend on its tone's "
                    "frequency, which is not a number where the readout plays: the readout "
                    "model computes it from constants, float arguments and the answers of "
                    "earlier calls; its resonator sits at the tone its line starts the program "
                    f"at, {start_hz:g} Hz, and the readout's detuning from it needs it"
                )
            frequency_hz = f_r = 0.0
        elif not math.isfinite(f_r):
            if start_hz is None:
                f_r = frequency_hz
            elif math.isfinite(start_hz):
                f_r = start_hz
            else:
                from .._errors import UnsupportedError

                raise UnsupportedError(
                    f"the IQ points of a readout of qudit {qudit} depend on the frequency its "
                    "line's tone starts the program at, where its resonator sits without a "
                    "DispersiveReadout frequency_hz; that frequency is not a number: the "
                    "readout model computes it from constants"
                )
        reference = p["amp"]
        if not math.isfinite(amplitude):
            if math.isfinite(reference):
                from .._errors import UnsupportedError

                raise UnsupportedError(
                    f"the IQ points of a readout of qudit {qudit} depend on its pulse's peak "
                    "amplitude, which is not a number where the readout plays: the readout "
                    "model computes it from constants, float arguments and the answers of "
                    "earlier calls, for a built-in waveform; its READOUT calibration's amplitude "
                    "needs it"
                )
            scale = 1.0
        else:
            scale = amplitude / reference if math.isfinite(reference) and reference else 1.0
        epsilon = math.sqrt(p["photons"]) * abs(complex(kappa / 2, -2 * math.pi * chi * 1e-9))
        tau = p["tau"] if math.isfinite(p["tau"]) else duration_ns
        detuning = 2 * math.pi * (frequency_hz - f_r - (2 * level - 1) * chi) * 1e-9
        alpha = epsilon * scale / complex(kappa / 2, -detuning)
        return complex(math.sqrt(p["eta"] * kappa * tau) * alpha)

    def sample(
        self,
        rng: np.random.Generator,
        qudit: int,
        truth: tuple[int, Sequence[float]],
        frequency_hz: float,
        amplitude: float,
        duration_ns: float,
        start_hz: float | None = None,
    ) -> tuple[float, float]:
        """A noisy point of a readout of *truth*: its true level at the end
        of its window of *duration_ns* and the probabilities that the window
        started at each level (``window_starts``; none: at that level)."""
        level, starts = truth
        start = level
        if starts and starts[level] < 1.0:
            u = rng.random()
            for j, chance in enumerate(starts):
                if j != level and chance > 0:
                    u -= chance
                    if u < 0:
                        start = j
                        break
        point = self.center(qudit, start, frequency_hz, amplitude, duration_ns, start_hz)
        if self.decay and qudit not in self._still:
            g, leave = self._ladder(qudit, max(len(starts), level + 1, start + 1, 2))
            p = self._params[qudit]
            tau = p["tau"] if math.isfinite(p["tau"]) else duration_ns
            path = [level]
            times: list[float] = []
            if start != level:
                # The shortest way, one step at a time where every step has
                # a rate, else at once; its times have the density
                # exp(-sum of each level's leaving rate times its hold).
                step = 1 if level > start else -1
                path = list(range(start, level + step, step))
                if any(g[b][a] <= 0 for a, b in zip(path, path[1:], strict=False)):
                    path = [start, level]
                times = self._change_times(rng, [leave[k] for k in path], duration_ns)
            elif tau > duration_ns and leave[level] > 0:
                # Integrated past the readout's end, where the state was taken.
                times = [duration_ns + rng.exponential(1 / leave[level])]
                to = [k for k in range(len(leave)) if k != level and g[k][level] > 0]
                after = (
                    to[0]
                    if len(to) == 1
                    else int(rng.choice(to, p=[g[k][level] / leave[level] for k in to]))
                )
                path = [level, after]
            if times and times[0] < tau:
                # Each level held from one change to the next, cut at tau.
                edges = [0.0, *(min(t, tau) for t in times), tau]
                point = (
                    sum(
                        (edges[i + 1] - edges[i])
                        * self.center(qudit, k, frequency_hz, amplitude, duration_ns, start_hz)
                        for i, k in enumerate(path)
                    )
                    / tau
                )
        noise = rng.normal(0.0, math.sqrt(0.5), 2)
        return (point.real + noise[0], point.imag + noise[1])

    @staticmethod
    def _change_times(
        rng: np.random.Generator, rates: Sequence[float], window_ns: float
    ) -> list[float]:
        """The times of the changes of a qudit that held the levels whose
        leaving *rates* these are, in turn, within *window_ns*: the density
        of change times ``t_1 < ... < t_m`` is ``exp(-sum (rates[i - 1] -
        rates[i]) t_i)``, each a truncated exponential, kept in order."""

        def draw(rate: float) -> float:
            u = rng.random()
            if abs(rate * window_ns) <= 1e-12:
                return u * window_ns
            if rate < 0 and -rate * window_ns > 50:
                # From the window's end, where the density is greatest.
                return window_ns + math.log1p(u * math.expm1(rate * window_ns)) / rate
            return -math.log1p(u * math.expm1(-rate * window_ns)) / rate

        slopes = [rates[i - 1] - rates[i] for i in range(1, len(rates))]
        if len(slopes) == 1:
            return [draw(slopes[0])]
        for _ in range(64):
            times = [draw(slope) for slope in slopes]
            if all(a <= b for a, b in zip(times, times[1:], strict=False)):
                return times
        return sorted(times)

    def window_starts(
        self, qudit: int, populations: Sequence[float], window_ns: float
    ) -> list[tuple[float, ...]]:
        """By level ``k``: the probabilities that a readout of *qudit* whose
        true level at the end of its window of *window_ns* is ``k`` started
        the window at each level, from *populations*, the qudit's level
        populations at the window's end (none for a qudit without rates:
        it started where it ended).

        With nothing else driving the qudit in the window, its populations
        move under the simulation's rates (``_rates``) from the start ``S``
        to ``M S`` at the end, ``M = exp(G window)``: the start is ``M``'s
        inverse of the end, and ``M[k, j] S[j]`` the joint probability of
        starting at ``j`` and ending at ``k``. Where the window is so long
        against a rate that the end no longer tells the start (``M`` shrinks
        a change of the populations under 1e-6), the start is taken as
        steady along it.

        ``sample`` draws a point that holds each level at most once in the
        window. That is exact without thermal excitation (each level only
        relaxes); with a thermal population p it misses a qudit that went
        back and forth (up and down again within the window): about
        ``p (window / T1)^2 / 2`` of the shots while the window is short
        against T1, more as it grows. Measured on a qubit started at |0>
        with p = 0.15, the mean point is off by 0.005 of the separation of
        |0> and |1> at T1 = 3 us over a 2 us window, by 0.058 at T1 = 0.3 us
        over 1 us and by 0.095 at T1 = 0.3 us over 2 us."""
        import numpy as np

        n = len(populations)
        if qudit in self._still:
            # Every level started where it ended.
            return [()] * n
        g = self._generator(qudit, n)
        if not g.any():
            return [()] * n
        alone = [tuple(float(j == k) for j in range(n)) for k in range(n)]
        end = np.maximum(np.asarray(populations, dtype=float), 0.0)
        total = float(end.sum())
        if total <= 0:
            return alone
        end /= total
        key = (qudit, n, float(window_ns))
        kept = self._windows.get(key)
        if kept is None:
            from ._propagate import expm

            m = np.maximum(expm(g * window_ns), 0.0)
            # M keeps the total: a start moves from the steady state along
            # the directions of no total (an orthonormal basis z), and M's
            # inverse on them drops what it shrinks under 1e-6.
            z = np.linalg.svd(np.eye(n) - 1 / n)[0][:, : n - 1]
            u, sv, vt = np.linalg.svd(m @ z, full_matrices=False)
            inverse = z @ (vt.T * np.where(sv > 1e-6, 1 / sv, 0.0)) @ u.T
            # The steady populations each start relaxes to.
            slowest = float(np.min(-g.diagonal()[g.diagonal() < 0]))
            steady = np.maximum(expm(g * (1e3 * n / slowest)), 0.0)
            kept = self._windows[key] = (m, inverse, steady)
        m, inverse, steady = kept
        held = steady @ end
        start = np.maximum(held + inverse @ (end - held), 0.0)
        if start.sum() <= 0:
            return alone
        joint = m * (start / start.sum())
        found = []
        for k in range(n):
            row = joint[k]
            weight = float(row.sum())
            if weight <= 0 or row[k] >= weight:
                found.append(alone[k])
                continue
            row = np.where(row > 1e-15 * weight, row / weight, 0.0)
            found.append(tuple(map(float, row)))
        return found


class _FromTree(str):
    """The name of a ``_call_tree`` attribute, imported on first use and then
    kept in this module's namespace, where later reads find it as a plain
    attribute."""

    def __get__(self, module: types.ModuleType | None, owner: type) -> Any:
        if module is None:
            return self
        from . import _call_tree

        name = str(self)
        value = module.__dict__[name] = getattr(_call_tree, name)
        return value


class _CallsModule(types.ModuleType):
    # Not a module __getattr__: the import system asks a module for __path__
    # on every ``from ... import``, and simulate() imports from this module
    # on every call.
    ReadoutModel = _FromTree("ReadoutModel")
    simulate_tree = _FromTree("simulate_tree")


sys.modules[__name__].__class__ = _CallsModule
