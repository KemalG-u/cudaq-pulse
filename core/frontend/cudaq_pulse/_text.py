# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The text ``print()`` shows for cudaq_pulse's types, and their longer reprs.

Loaded on the first ``str()``, ``format()`` or long repr of one of them:
importing cudaq_pulse and compiling never load it. ``render(obj, spec)``
is ``format(obj, spec)``: the spec is empty, or words joined by commas,
each a width in columns (60 to 160), ``ascii``, ``unicode`` or ``full``.
Without a width the text takes the terminal's when standard output is one,
else 100 columns; without ``ascii`` or ``unicode`` it takes Unicode box and
block characters unless ``CUDAQ_PULSE_ASCII=1`` is set or standard output
cannot encode them. ``full`` lifts the cap of about 60 lines and the
cuts that keep a table short.

Nothing here iterates what grows with a program's rounds or shots: a
schedule is drawn from its rolled loops, one round of the outermost loop
that repeats, and at most ``_EVENTS`` events of it.
"""

from __future__ import annotations

import dataclasses
import heapq
import math
import os
import shutil
import sys
import weakref
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any

from ._errors import InvalidValueError, _hide
from ._units import Time

# pytest leaves this module's lines out of a PulseError's traceback.
__tracebackhide__ = _hide

__all__: list[str] = []

_MIN_WIDTH = 60
_MAX_WIDTH = 160
# The width of text that does not go to a terminal: a log, a file, a test.
_PIPE_WIDTH = 100
# About this many lines at most, unless ``full``.
_MAX_LINES = 60
# The most events a schedule drawing reads.
_EVENTS = 10_000
# The most shots (records, branches) a print reads.
_SHOTS = 100_000
# The most samples a waveform's print takes.
_SAMPLES = 4096
# The most rows of a table, unless ``full``.
_TABLE_ROWS = 20

_UNICODE = {
    "drive": "█",
    "readout": "▓",
    "cond": "░",
    "other": "▒",
    "idle": "·",
    "h": "─",
    "v": "│",
    "tl": "┌",
    "tr": "┐",
    "bl": "└",
    "br": "┘",
    "left": "◀",
    "right": "▶",
    "sep": " · ",
    "x": "×",
    "dash": "–",
    "ell": "…",
    "vdots": "⋮",
    "tick": "┊",
    "spark": " ▁▂▃▄▅▆▇█",
    "eighths": " ▏▎▍▌▋▊▉█",
    "heat": " ░▒▓█",
    "full": "█",
    "mark": "✗",
}
_ASCII = {
    "drive": "#",
    "readout": "=",
    "cond": "?",
    "other": "%",
    "idle": ".",
    "h": "-",
    "v": "|",
    "tl": "+",
    "tr": "+",
    "bl": "+",
    "br": "+",
    "left": "<",
    "right": ">",
    "sep": " | ",
    "x": "x",
    "dash": "-",
    "ell": "...",
    "vdots": ":",
    "tick": "|",
    "spark": " .:-=+*#@",
    "eighths": "",
    "heat": " .:*#",
    "full": "#",
    "mark": "x",
}
# What Unicode text needs of an output's encoding.
_PROBE = "".join(sorted({c for v in _UNICODE.values() for c in v}))


class Style:
    """How to draw: the width in columns, the characters, and whether to
    keep every line."""

    __slots__ = ("width", "ascii", "full", "g")

    def __init__(self, width: int, ascii: bool, full: bool) -> None:
        self.width = width
        self.ascii = ascii
        self.full = full
        self.g = _ASCII if ascii else _UNICODE


def _clamp(width: int) -> int:
    return max(_MIN_WIDTH, min(_MAX_WIDTH, width))


def _default_width() -> int:
    out = sys.stdout
    try:
        if out is not None and out.isatty():
            return _clamp(shutil.get_terminal_size((_PIPE_WIDTH, 24)).columns)
    except (AttributeError, ValueError, OSError):
        pass
    return _PIPE_WIDTH


def _default_ascii() -> bool:
    if os.environ.get("CUDAQ_PULSE_ASCII", "") not in ("", "0"):
        return True
    encoding = getattr(sys.stdout, "encoding", None) or "utf-8"
    try:
        _PROBE.encode(encoding)
    except (UnicodeEncodeError, LookupError):
        return True
    return False


def style(spec: str, obj: Any = None) -> Style:
    """The style a format *spec* asks for."""
    width: int | None = None
    ascii: bool | None = None
    full = False
    for word in spec.split(","):
        word = word.strip().lower()
        if not word:
            continue
        if word.isdigit():
            width = _clamp(int(word))
        elif word in ("ascii", "unicode"):
            ascii = word == "ascii"
        elif word == "full":
            full = True
        else:
            name = type(obj).__name__ if obj is not None else "this object"
            raise InvalidValueError(
                f"unknown format spec {spec!r} for {name}: give a width in columns (as "
                "'120'), 'ascii', 'unicode' or 'full', joined by commas (as 'ascii,full,120')"
            )
    return Style(
        _default_width() if width is None else width,
        _default_ascii() if ascii is None else ascii,
        full,
    )


# ── dispatch ────────────────────────────────────────────────────────────────

_DRAW: dict[str, Callable[[Any, Style], list[str]]] = {}
_SHORT: dict[str, Callable[[Any], str]] = {}


def _draws(*names: str) -> Callable[[Callable[[Any, Style], list[str]]], Any]:
    def register(fn: Callable[[Any, Style], list[str]]) -> Any:
        for name in names:
            _DRAW[name] = fn
        return fn

    return register


def _shorts(*names: str) -> Callable[[Callable[[Any], str]], Any]:
    def register(fn: Callable[[Any], str]) -> Any:
        for name in names:
            _SHORT[name] = fn
        return fn

    return register


def _find(table: Mapping[str, Any], obj: Any) -> Any:
    for cls in type(obj).__mro__:
        found = table.get(cls.__name__)
        if found is not None:
            return found
    return None


def render(obj: Any, spec: str = "") -> str:
    """``format(obj, spec)``: the text ``print(obj)`` shows, at the width,
    characters and length *spec* asks for."""
    s = style(spec, obj)
    draw = _find(_DRAW, obj)
    if draw is None:
        own: Any = type(obj).__str__
        from ._errors import _Printable

        if own is not _Printable.__str__:
            # A type that writes its own text: that text, at this width.
            return _finish(own(obj).splitlines() or [""], s)
        if not _fields(obj) and _find(_SHORT, obj) is None:
            # A value with no fields to list prints as its constructor
            # call, whole, so that what is printed reads back.
            return repr(obj)
        draw = _plain
    lines = draw(obj, s)
    return _finish(lines, s)


def short(obj: Any) -> str:
    """The one-line repr of *obj*."""
    make = _find(_SHORT, obj)
    if make is None:
        return f"<{type(obj).__name__}>"
    try:
        return str(make(obj))
    except Exception as error:  # noqa: BLE001 - a repr never raises
        return f"<{type(obj).__name__} ({type(error).__name__} while describing it)>"


def _finish(lines: list[str], s: Style) -> str:
    out = []
    for line in lines:
        line = line.rstrip()
        if len(line) > s.width:
            cut = s.g["ell"]
            line = line[: s.width - len(cut)] + cut
        out.append(line)
    if not s.full and len(out) > _MAX_LINES:
        left = len(out) - (_MAX_LINES - 1)
        out = out[: _MAX_LINES - 1]
        out.append(f"{s.g['ell']} {left:,} more lines cut; format(x, 'full') prints them all")
    return "\n".join(out)


# ── numbers ─────────────────────────────────────────────────────────────────


def num(x: Any, digits: int = 4) -> str:
    """*x* to *digits* significant digits; counts grouped by thousands."""
    if x is None:
        return "none"
    if isinstance(x, bool):
        return str(x)
    if isinstance(x, int):
        return f"{x:,}"
    try:
        v = float(x)
    except (TypeError, ValueError):
        return str(x)
    if math.isnan(v):
        return "nan"
    if math.isinf(v):
        return "inf" if v > 0 else "-inf"
    if v == 0:
        return "0"
    if abs(v) >= 10**digits:
        return f"{v:,.0f}"
    if abs(v) < 1e-3:
        return f"{v:.{max(digits - 1, 1)}e}"
    return f"{v:.{digits}g}"


def ns(t: Any) -> str:
    """A time in ns with its unit: ns, us, ms or s."""
    try:
        v = float(t)
    except (TypeError, ValueError):
        return str(t)
    if not math.isfinite(v):
        return f"{num(v)} ns"
    for unit, k in (("s", 1e9), ("ms", 1e6), ("us", 1e3)):
        if abs(v) >= k:
            return f"{num(v / k)} {unit}"
    return f"{num(v)} ns"


def hz(f: Any) -> str:
    """A frequency in Hz with its unit: Hz, kHz, MHz or GHz."""
    try:
        v = float(f)
    except (TypeError, ValueError):
        return str(f)
    if not math.isfinite(v):
        return f"{num(v)} Hz"
    for unit, k in (("GHz", 1e9), ("MHz", 1e6), ("kHz", 1e3)):
        if abs(v) >= k:
            return f"{num(v / k)} {unit}"
    return f"{num(v)} Hz"


def us(t: Any) -> str:
    """A time in us, with its unit scaled."""
    try:
        return ns(float(t) * 1e3)
    except (TypeError, ValueError):
        return str(t)


def count(n: int, word: str, plural: str | None = None) -> str:
    return f"{n:,} {word if n == 1 else plural or word + 's'}"


def _pad(text: str, width: int) -> str:
    return text[:width].ljust(width)


def _join(parts: Iterable[str], s: Style) -> str:
    return s.g["sep"].join(p for p in parts if p)


def _wrap(parts: Sequence[str], s: Style, indent: str = "") -> list[str]:
    """*parts* joined by the separator, wrapped to the width."""
    out: list[str] = []
    line = ""
    sep = s.g["sep"]
    for part in parts:
        if not part:
            continue
        if not line:
            line = indent + part if out else part
        elif len(line) + len(sep) + len(part) <= s.width:
            line += sep + part
        else:
            out.append(line)
            line = indent + part
    if line:
        out.append(line)
    return out


# ── small drawings ──────────────────────────────────────────────────────────


def bar(fraction: float, cells: int, s: Style) -> str:
    """A bar *fraction* of *cells* long, to an eighth of a cell in Unicode."""
    if not math.isfinite(fraction):
        return "?"
    full = max(0.0, min(1.0, fraction)) * cells
    eighths = s.g["eighths"]
    if not eighths:
        n = int(round(full))
        return s.g["full"] * n
    k = int(full)
    rest = int(round((full - k) * 8))
    if rest == 8:
        k, rest = k + 1, 0
    text = s.g["full"] * k + (eighths[rest] if rest else "")
    return text if text or fraction <= 0 else eighths[1]


def spark(
    values: Sequence[float], cols: int, s: Style, lo: float | None = None, hi: float | None = None
) -> str:
    """A sparkline of *values*, averaged down to *cols* characters."""
    import numpy as np

    v = np.asarray(values, dtype=float)
    if v.size == 0:
        return ""
    if v.size > cols:
        edges = np.linspace(0, v.size, cols + 1).astype(int)
        v = np.array(
            [v[a:b].mean() if b > a else v[a] for a, b in zip(edges[:-1], edges[1:], strict=True)]
        )
    finite = v[np.isfinite(v)]
    if finite.size == 0:
        return "?" * len(v)
    low = float(finite.min()) if lo is None else lo
    high = float(finite.max()) if hi is None else hi
    chars = s.g["spark"]
    top = len(chars) - 1
    out = []
    for x in v:
        if not math.isfinite(x):
            out.append("?")
        elif high > low:
            out.append(chars[max(0, min(top, int(round((x - low) / (high - low) * top))))])
        else:
            out.append(chars[top] if high != 0 else chars[0])
    return "".join(out)


def _matrix(
    m: Any,
    s: Style,
    label: str,
    row_names: Sequence[str] | None = None,
    col_names: Sequence[str] | None = None,
) -> list[str]:
    """|m| as glyphs (block-averaged above 16 x 16) and, up to 6 x 6, numbers."""
    import numpy as np

    m = np.asarray(m)
    if m.ndim != 2 or m.size == 0:
        return [f"{label}: empty"]
    rows, cols = m.shape
    note = ""
    if rows > 16 or cols > 16:
        # Block means of |m|, a band of rows at a time: no copy of m.
        r = math.ceil(rows / 16)
        c = math.ceil(cols / 16)
        starts = np.arange(0, cols, c)
        a = np.empty((math.ceil(rows / r), len(starts)))
        for i in range(a.shape[0]):
            band = np.abs(m[i * r : (i + 1) * r]).sum(axis=0)
            a[i] = np.add.reduceat(band, starts) / (r * c)
        note = f" (block-averaged from {rows}{s.g['x']}{cols})"
    else:
        a = np.abs(m)
    finite = a[np.isfinite(a)]
    top = float(finite.max()) if finite.size else 0.0
    scale = top if top > 1.0 else 1.0
    heat = s.g["heat"]
    out = [f"{label}, {rows}{s.g['x']}{cols}{note}"]
    numbers = rows <= 6 and cols <= 6 and not note
    names = row_names if numbers and row_names and len(row_names) == rows else None
    if numbers and col_names and len(col_names) == cols:
        lead = " " * (2 * a.shape[1] + 4) + (" " * 6 if names else "")
        out.append(lead + "".join(f"{n:>9}" for n in col_names))
    for i, row in enumerate(a):
        glyphs = "".join(
            heat[min(len(heat) - 1, int(x / scale * (len(heat) - 1) + 0.5))] * 2
            if math.isfinite(x)
            else "??"
            for x in row
        )
        line = "  " + glyphs
        if numbers:
            prefix = f"  {names[i]:>4}" if names else ""
            line += (
                "  "
                + prefix
                + "".join(
                    f"{x:>9.4f}" if x >= 1e-6 or not math.isfinite(x) else f"{s.g['idle']:>9}"
                    for x in row
                )
            )
        out.append(line)
    steps = len(heat) - 1
    keys = []
    for k in range(steps + 1):
        lo = max(0.0, (k - 0.5) / steps) * scale
        keys.append(
            f"'{heat[k]}' {num(lo, 3)}+"
            if k
            else f"'{heat[0]}' below {num(0.5 / steps * scale, 3)}"
        )
    out.append("  " + ", ".join(keys))
    return out


# ── generic: a unit-scaled field list ───────────────────────────────────────

_SUFFIXES = (
    ("_hz", hz),
    ("_ns", ns),
    ("_us", us),
    ("_s", lambda v: ns(float(v) * 1e9)),
    ("_ghz", lambda v: hz(float(v) * 1e9)),
    ("_rad", lambda v: f"{num(v)} rad"),
)


def _fields(obj: Any) -> list[tuple[str, Any, bool]]:
    """(name, value, at its default) of *obj*'s public fields."""
    out: list[tuple[str, Any, bool]] = []
    if dataclasses.is_dataclass(obj):
        for f in dataclasses.fields(obj):
            if f.name.startswith("_") or not f.repr:
                continue
            value = getattr(obj, f.name)
            if f.default is not dataclasses.MISSING:
                default: Any = f.default
            elif f.default_factory is not dataclasses.MISSING:
                default = f.default_factory()
            else:
                default = dataclasses.MISSING
            try:
                same = default is not dataclasses.MISSING and bool(value == default)
            except Exception:  # noqa: BLE001 - arrays compare elementwise
                same = False
            out.append((f.name, value, same))
        return out
    names = getattr(type(obj), "_fields", None)
    if isinstance(names, tuple) and all(isinstance(n, str) for n in names):
        defaults = getattr(type(obj).__init__, "__kwdefaults__", None) or {}
        for name in names:
            value = getattr(obj, name, None)
            try:
                same = name in defaults and bool(value == defaults[name])
            except Exception:  # noqa: BLE001 - arrays compare elementwise
                same = False
            out.append((name, value, same))
        return out
    return out


def value_text(name: str, value: Any) -> str:
    """*value* of a field called *name*, in units where its name gives them."""
    if value is None:
        return "none"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, Time):
        return str(value)
    if isinstance(value, (int, float)):
        rate = name.rpartition("_per_")
        if rate[1] and "_" not in rate[2]:
            return f"{num(value)} {rate[0].rpartition('_')[2]}/{rate[2]}"
        for suffix, fmt in _SUFFIXES:
            if name.endswith(suffix):
                try:
                    return fmt(value)
                except (TypeError, ValueError):
                    break
        return num(value)
    if isinstance(value, str):
        return value if len(value) <= 40 else value[:39] + "…"
    if isinstance(value, Mapping):
        if not value:
            return "none"
        keys = [str(getattr(k, "value", k)) for k in list(value)[:6]]
        more = f" +{len(value) - 6}" if len(value) > 6 else ""
        return ", ".join(keys) + more
    if isinstance(value, (tuple, list)):
        if not value:
            return "none"
        shown = [value_text(name, v) for v in value[:6]]
        more = f", +{len(value) - 6}" if len(value) > 6 else ""
        return "(" + ", ".join(shown) + more + ")"
    text = repr(value)
    return text if len(text) <= 60 else text[:59] + "…"


def _field_name(name: str) -> str:
    rate = name.rpartition("_per_")
    if rate[1] and "_" not in rate[2]:
        return rate[0].rpartition("_")[0].replace("_", " ") or rate[0]
    for suffix, _ in _SUFFIXES:
        if name.endswith(suffix) and len(name) > len(suffix):
            name = name[: -len(suffix)]
            break
    return name.replace("_", " ")


def _parts(obj: Any) -> list[str]:
    """``name value`` of each field of *obj* not at its default, in units.
    A ``source`` (where the numbers came from) is left to the repr."""
    return [
        f"{_field_name(name)} {value_text(name, value)}"
        for name, value, default in _fields(obj)
        if not default and name != "source"
    ]


def _plain(obj: Any, s: Style) -> list[str]:
    """A type's repr and, under it, its fields that differ from their
    defaults, in units."""
    found = _fields(obj)
    head = short(obj) if _find(_SHORT, obj) else None
    if not found:
        return [head or repr(obj)]
    parts = [
        f"{_field_name(name)} {value_text(name, value)}"
        for name, value, default in found
        if not default
    ]
    head = head or type(obj).__name__
    if not parts:
        return [f"{head} (every field at its default)"]
    return _wrap([head, *parts], s, "  ")


# ── labels ──────────────────────────────────────────────────────────────────


def labels(system: Any) -> dict[int, str]:
    """By quantum system index, each qudit's label (its index where it has none)."""
    out: dict[int, str] = {}
    try:
        physical = system.physical_qudits
    except Exception:  # noqa: BLE001
        return out
    for index, qudit in physical.items():
        label = getattr(qudit, "label", None)
        out[int(index)] = str(label) if label else str(index)
    return out


def label_of(system: Any, index: int) -> str:
    """The label of qudit *index* of *system* (its index where it has none)."""
    try:
        qudit = system.physical_qudits[index]
    except Exception:  # noqa: BLE001
        return str(index)
    label = getattr(qudit, "label", None)
    return str(label) if label else str(index)


def _runs(names: Sequence[str], dash: str = "-") -> str:
    """*names* with runs of one prefix and consecutive numbers as ``D1-D9``."""
    groups: list[tuple[str, int, int] | str] = []
    for name in names:
        head = name.rstrip("0123456789")
        tail = name[len(head) :]
        if tail and not (len(tail) > 1 and tail[0] == "0"):
            n = int(tail)
            last = groups[-1] if groups else None
            if isinstance(last, tuple) and last[0] == head and last[2] + 1 == n:
                groups[-1] = (head, last[1], n)
                continue
            groups.append((head, n, n))
        else:
            groups.append(name)
    out = []
    for g in groups:
        if isinstance(g, str):
            out.append(g)
        elif g[1] == g[2]:
            out.append(f"{g[0]}{g[1]}")
        elif g[2] == g[1] + 1:
            out.append(f"{g[0]}{g[1]} {g[0]}{g[2]}")
        else:
            out.append(f"{g[0]}{g[1]}{dash}{g[0]}{g[2]}")
    return " ".join(out)


def _brief(names: Sequence[str], most: int = 40, dash: str = "-") -> str:
    text = _runs(names, dash)
    if len(text) <= most:
        return text
    return text[: most - 3].rsplit(" ", 1)[0] + " ..."


# ══ ScheduledKernel ═════════════════════════════════════════════════════════


def kernel_name(program: Any) -> str:
    """The name of the kernel a scheduled program was compiled from (or the
    function it was loaded as), kept on its metrics at compile time: every
    program made from it shares them, or copies the name with them."""
    return str(getattr(getattr(program, "metrics", None), "_name", "program"))


# Each program's walk, made by its first print: a program does not change.
_walks: weakref.WeakKeyDictionary[Any, _Walk] = weakref.WeakKeyDictionary()


def _walk(program: Any) -> _Walk:
    walk = _walks.get(program)
    if walk is None:
        walk = _walks[program] = _Walk(program)
    return walk


class _Walk:
    """A program's rolled tree (``PulseModule.site_tree``): per line its
    pulses and busy cycles over the whole program, its loops, and the
    events of one window, read without unrolling a loop past the window."""

    def __init__(self, program: Any) -> None:
        module = program._concrete() if program.rescheduled or program.carriers else program._module
        with program._lock:
            self.lines, self.tree = module.site_tree()
        n = len(self.lines)
        self.pulses = [0] * n
        self.busy = [0] * n
        self.loops: list[dict[str, Any]] = []
        self.branches = 0
        self.scheduled = True
        self._by_node: dict[int, dict[str, Any]] = {}
        took = self._total(self.tree, 0)
        for line, (c, b) in took.items():
            if 0 <= line < n:
                self.pulses[line] = c
                self.busy[line] = b

    def _total(self, nodes: Sequence[Any], depth: int) -> dict[int, list[int]]:
        took: dict[int, list[int]] = {}
        for node in nodes:
            kind = node[0]
            if kind == "for":
                loop: dict[str, Any] = {
                    "trips": int(node[1]),
                    "depth": depth,
                    "period": 0,
                    "start": None,
                }
                self.loops.append(loop)
                self._by_node[id(node)] = loop
                inner = self._total(node[2], depth + 1)
                self._shape(node[2], depth, loop)
                for line, (c, b) in inner.items():
                    mine = took.setdefault(line, [0, 0])
                    mine[0] += c * loop["trips"]
                    mine[1] += b * loop["trips"]
            elif kind == "if":
                self.branches += 1
                arms = [self._total(node[1], depth), self._total(node[2], depth)]
                for line in set(arms[0]) | set(arms[1]):
                    c, b = max((arm.get(line, [0, 0]) for arm in arms), key=lambda x: x[1])
                    mine = took.setdefault(line, [0, 0])
                    mine[0] += c
                    mine[1] += b
            elif _timed(node):
                start, length = node[4], node[5]
                if start is None or length is None or None in node[6]:
                    self.scheduled = False
                    continue
                if kind in ("drive", "readout", "probe"):
                    mine = took.setdefault(node[2], [0, 0])
                    mine[0] += 1
                    mine[1] += length
        return took

    def _shape(self, nodes: Sequence[Any], depth: int, loop: dict[str, Any]) -> None:
        # A loop's period (the shift of its rounds) and where its first round starts.
        for node in nodes:
            kind = node[0]
            if kind == "for":
                self._shape(node[2], depth, loop)
            elif kind == "if":
                self._shape(node[1], depth, loop)
                self._shape(node[2], depth, loop)
            elif _timed(node):
                start, shifts = node[4], node[6]
                if start is None or len(shifts) <= depth or shifts[depth] is None:
                    continue
                loop["period"] = max(loop["period"], int(shifts[depth]))
                if loop["start"] is None or start < loop["start"]:
                    loop["start"] = int(start)

    def window_loop(self) -> dict[str, Any] | None:
        """The first loop, outermost first, that repeats."""
        for loop in sorted(self.loops, key=lambda x: x["depth"]):
            if loop["trips"] > 1 and loop["period"] > 0 and loop["start"] is not None:
                return loop
        return None

    def events(self, a: int, b: int) -> tuple[list[tuple[str, int, int, int, bool]], bool]:
        """The timed events that start in [a, b): (kind, line, start, end,
        conditional), at most ``_EVENTS``; and whether some were left out."""
        out: list[tuple[str, int, int, int, bool]] = []
        state = {"seen": 0, "cut": False}

        def visit(nodes: Sequence[Any], rounds: tuple[int, ...], cond: bool) -> int:
            drawn = 0
            for node in nodes:
                if state["cut"]:
                    return drawn
                kind = node[0]
                if kind == "for":
                    for j in range(int(node[1])):
                        got = visit(node[2], (*rounds, j), cond)
                        drawn += got
                        if (got == 0 and j > 0) or state["cut"]:
                            break
                elif kind == "if":
                    drawn += visit(node[1], rounds, True)
                    drawn += visit(node[2], rounds, True)
                elif _timed(node):
                    start, length, shifts = node[4], node[5], node[6]
                    if start is None or length is None or None in shifts:
                        continue
                    at = start + sum(j * k for j, k in zip(rounds, shifts, strict=False))
                    if at >= b or at + length <= a and length > 0:
                        continue
                    state["seen"] += 1
                    if state["seen"] > _EVENTS:
                        state["cut"] = True
                        return drawn
                    drawn += 1
                    out.append((kind, int(node[2]), at, at + length, cond))
            return drawn

        visit(self.tree, (), False)
        return out, bool(state["cut"])


def _timed(node: Sequence[Any]) -> bool:
    return len(node) >= 7 and node[0] not in ("for", "if", "sync") and isinstance(node[2], int)


def _line_names(program: Any, names: dict[int, str]) -> list[tuple[str, str]]:
    """(who, role) of each line of *program*."""
    out = []
    for line in program.lines:
        who = "/".join(names.get(q, str(q)) for q in line.qudits) or "-"
        out.append((who, str(line.role)))
    return out


def _program_length(program: Any, walk: _Walk) -> int | None:
    clock = float(program.quantum_system.clock_ghz)
    try:
        return int(round(float(program.duration) * clock))
    except (ValueError, TypeError, AttributeError):
        return None


def _who(groups: Sequence[str], s: Style) -> str:
    if len(groups) == 1:
        return groups[0]
    return f"{_brief(groups, 14, s.g['dash'])}"


@_shorts("ScheduledKernel")
def _short_program(program: Any) -> str:
    # What the program keeps from its compile, not read from its module: a
    # repr costs the same for any program.
    system = program.quantum_system
    name = kernel_name(program)
    parts = [count(len(program.qudits), "qudit")]
    metrics = program.metrics
    ops = metrics.op_count
    if getattr(metrics, "_part", False):
        # A part of a split program: the count is the whole program's.
        parts.append("a part of the split program")
    elif ops:
        parts.append(count(ops, "op"))
    if program.parameters:
        parts.append("parameters " + ", ".join(program.parameters))
    text = f"<ScheduledKernel {name} on {system.name}: {', '.join(parts)}>"
    return text if len(text) <= 160 else text[:156] + "...>"


@_draws("ScheduledKernel")
def _draw_program(program: Any, s: Style, tail: Sequence[str] = ()) -> list[str]:
    g = s.g
    system = program.quantum_system
    clock = float(system.clock_ghz)
    name = kernel_name(program)
    walk = _walk(program)
    names = labels(system)
    rows = _line_names(program, names)
    length = _program_length(program, walk)
    head = [f"{name} on {system.name}"]
    if length is None or not walk.scheduled:
        head.append("lengths set by its run-time values")
        out = _wrap(head, s)
        out.append(
            "bind the values (program.bind(...), or lower the kernel with them) to draw "
            "its schedule"
        )
        if program.parameters:
            out.append("parameters: " + ", ".join(program.parameters))
        out.append("lines: " + ", ".join(f"{w} {r}" for w, r in rows))
        return [*out, *tail]
    head.append(f"{ns(length / clock)} ({length:,} cycles at {num(clock)} GHz)")
    head.append(count(sum(walk.pulses), "pulse"))
    try:
        timing = program.timing
        head.append(
            "exact timing"
            if timing.exact
            else f"timing can move at {count(len(timing.breaks), 'point')}"
        )
    except Exception:  # noqa: BLE001
        pass
    out = _wrap(head, s)
    loop = walk.window_loop()
    if loop is not None:
        a = loop["start"] if loop["start"] > loop["period"] else 0
        b = loop["start"] + loop["period"]
        drawn = "drawn: its first round" if a else "drawn: up to the end of its first round"
        out.extend(
            _wrap(
                [
                    f"rolled loop {g['x']}{loop['trips']:,} of {ns(loop['period'] / clock)} "
                    f"({loop['period']:,} cycles)",
                    drawn,
                ],
                s,
            )
        )
    else:
        a, b = 0, max(length, 1)
    if not rows:
        return [*out, "no lines: nothing is scheduled", *tail]
    events, cut = walk.events(a, b)
    # Lines alike in role, events in the window and totals fold into one row.
    by_line: dict[int, list[tuple[str, int, int, bool]]] = {}
    for kind, line, start, end, cond in events:
        if 0 <= line < len(rows) and kind != "wait":
            by_line.setdefault(line, []).append((kind, start, end, cond))
    folded: dict[tuple[Any, ...], list[int]] = {}
    for line, (_, role) in enumerate(rows):
        p = walk.pulses[line] if line < len(walk.pulses) else 0
        busy = walk.busy[line] if line < len(walk.busy) else 0
        key = (role, tuple(sorted(by_line.get(line, ()))), p, busy)
        folded.setdefault(key, []).append(line)
    groups = list(folded.values())
    shown: list[list[int] | None] = list(groups)
    if not s.full and len(groups) > 24:
        shown = [*groups[:16], None, *groups[-4:]]
    # The columns: who and role, the timeline, and the totals.
    heads: list[tuple[str, str, str]] = []
    for lines in shown:
        if lines is None:
            continue
        line = lines[0]
        p = walk.pulses[line] if line < len(walk.pulses) else 0
        busy = walk.busy[line] if line < len(walk.busy) else 0
        stat = f"{count(p, 'pulse')}, {ns(busy / clock)} busy" if p else "idle"
        if len(lines) == 1:
            label, tag = f"{rows[line][0]} {rows[line][1]}", f"L{line}"
        else:
            who = _runs([rows[k][0] for k in lines], g["dash"])
            if len(who) > 16:
                who = f"{rows[lines[0]][0]}{g['ell']}{rows[lines[-1]][0]}"
            label, tag = f"{who} {rows[line][1]}", f"{g['x']}{len(lines)}"
            stat += " each" if p else ""
        heads.append((label, tag, stat))
    name_w = min(max((len(a) + len(b) + 2 for a, b, _ in heads), default=8), 28)
    stat_w = min(max((len(c) for _, _, c in heads), default=4), 40)
    cells = max(10, s.width - name_w - stat_w - 2)
    used: set[str] = set()
    span = b - a

    def pattern(line: int) -> str:
        cells_: list[str] = [g["idle"]] * cells
        rank = [0] * cells
        for kind, start, end, cond in by_line.get(line, ()):
            glyph = "cond" if cond else kind if kind in ("drive", "readout") else "other"
            order = {"cond": 3, "readout": 2, "drive": 1, "other": 1}[glyph]
            i0 = min(int(round((max(start, a) - a) * cells / span)), cells - 1)
            i1 = max(int(round((min(end, b) - a) * cells / span)), i0 + 1)
            for i in range(max(i0, 0), min(i1, cells)):
                if order >= rank[i]:
                    cells_[i] = g[glyph]
                    rank[i] = order
            used.add(glyph)
        return "".join(cells_)

    end_label = ns(b / clock)
    start_label = ns(a / clock) if a else "0"
    out.append(
        " " * name_w
        + start_label
        + " " * max(1, cells - len(start_label) - len(end_label))
        + end_label
    )
    k = 0
    for lines in shown:
        if lines is None:
            out.append(" " * name_w + f"{g['ell']} {len(groups) - 20:,} more rows {g['ell']}")
            continue
        label, tag, stat = heads[k]
        k += 1
        room = name_w - len(tag) - 2
        out.append(f"{_pad(label, room)} {tag} {pattern(lines[0])} {stat}")
    legend: list[str] = []
    for glyph, word in (
        ("drive", "drive"),
        ("readout", "readout"),
        ("cond", "if a readout or answer says so"),
        ("other", "other pulse"),
    ):
        if glyph in used:
            legend.append(f"{g[glyph]} {word}")
    legend.append(f"{g['idle']} idle")
    out.append(" " * name_w + "  ".join(legend))
    if cut:
        out.append(" " * name_w + f"(the first {_EVENTS:,} events of the window drawn)")
    extra = []
    if walk.branches:
        try:
            from .summary import summary

            least = summary(program)["min_feedback_cycles"]
            if least is not None:
                extra.append(f"feedback: {least:,} cycles from a readout's end to what it decides")
        except Exception:  # noqa: BLE001
            pass
    if program.classical:
        names_called = sorted(
            {str(getattr(f, "base_name", None) or getattr(f, "name", f)) for f in program.classical}
        )
        extra.append("classical calls: " + ", ".join(names_called[:6]))
    if program.parameters:
        extra.append("run-time parameters: " + ", ".join(program.parameters))
    machine = getattr(program.options, "machine", None)
    control = getattr(machine, "_system", None)
    if control is not None and getattr(control, "controllers", None):
        extra.append(f"on {count(len(control.controllers), 'controller')}")
    out.extend(extra)
    out.extend(tail)
    return out


# ══ Detail and the schedule's events ════════════════════════════════════════


@_shorts("Detail")
def _short_detail(detail: Any) -> str:
    program = getattr(detail, "_program", None)
    of = f" of {kernel_name(program)}" if program is not None else ""
    events = detail.events
    if len(events) <= _EVENTS:
        pulses = sum(1 for e in events if type(e).__name__ == "Pulse")
    elif program is not None:
        pulses = sum(_walk(program).pulses)  # counted from the rolled program
    else:
        pulses = sum(1 for e in events[:_EVENTS] if type(e).__name__ == "Pulse")
    return (
        f"<Detail{of}: {count(len(detail.lines), 'line')}, {count(pulses, 'pulse')}, "
        f"{count(len(detail.events), 'event')}, "
        f"{count(len(detail.acquisitions), 'acquisition')}>"
    )


def _event_kinds(events: Sequence[Any]) -> str:
    """The kinds of *events* counted; of the first ``_EVENTS`` of a longer list."""
    kinds: dict[str, int] = {}
    if len(events) > _EVENTS:
        events = events[:_EVENTS]
        prefix = f"of the first {_EVENTS:,}: "
    else:
        prefix = ""
    for e in events:
        kind = type(e).__name__
        word = {"Pulse": "pulse", "Wait": "wait", "ToneChange": "tone change"}.get(kind, kind)
        kinds[word] = kinds.get(word, 0) + 1
    return prefix + ", ".join(count(n, w) for w, n in kinds.items())


@_draws("Detail")
def _draw_detail(detail: Any, s: Style) -> list[str]:
    program = getattr(detail, "_program", None)
    tail = [
        f"{count(len(detail.events), 'event')} ({_event_kinds(detail.events) or 'none'}), "
        f"{count(len(detail.acquisitions), 'acquisition')}; detail().events lists them"
    ]
    if program is None:
        return [_short_detail(detail), *tail]
    return list(_draw_program(program, s, tail))


@_shorts("_EventList", "Schedule")
def _short_events(events: Any) -> str:
    program = getattr(events, "_program", None)
    of = f" of {kernel_name(program)}" if program is not None else ""
    return f"<{len(events):,} scheduled events{of}>"


@_draws("_EventList", "Schedule")
def _draw_events(events: Any, s: Style) -> list[str]:
    program = getattr(events, "_program", None)
    tail = [f"{count(len(events), 'scheduled event')}; index or iterate to read them"]
    if program is None:
        return tail
    return list(_draw_program(program, s, tail))


@_draws("Pulse")
def _draw_pulse(p: Any, s: Style) -> list[str]:
    g = s.g
    wave = p.waveform or {}
    shape = wave.get("shape", "?")
    params = wave.get("params", {})
    head = [
        f"{p.kind} on line {p.line} (qudit {p.qudit})",
        f"cycles {p.start_cycles:,}{g['dash']}{p.start_cycles + p.duration_cycles:,}",
        shape
        + (
            " " + ", ".join(f"{k} {num(v)}" for k, v in params.items() if k != "duration")
            if isinstance(params, Mapping)
            else ""
        ),
    ]
    if p.frequency_hz is not None:
        head.append(f"tone {hz(p.frequency_hz)}")
    if p.phase_rad:
        head.append(f"phase {num(p.phase_rad)} rad")
    if p.iteration:
        head.append(f"round {p.iteration}")
    if p.conditions:
        head.append(count(len(p.conditions), "condition"))
    out = _wrap(head, s)
    out.extend(_iq(wave, int(p.duration_cycles), s))
    return out


def _iq(wave: Mapping[str, Any], cycles: int, s: Style, unit: str = "cycles") -> list[str]:
    """I and Q sparklines of a waveform the export can sample."""
    if not wave or cycles <= 0:
        return []
    try:
        from .controller import sample_waveform

        # A long pulse is sampled every n cycles (n of 1, 2, 5, 10, 20, ...,
        # a rate the export takes exactly), at most _SAMPLES samples, over
        # its whole multiples of n.
        step = 1
        while cycles > step * _SAMPLES:
            step = step * 5 // 2 if str(step)[0] == "2" else step * 2
        samples = sample_waveform(wave, cycles - cycles % step, 1 / step)
    except Exception:  # noqa: BLE001 - a custom waveform is not sampled here
        return ["  (no samples: the waveform is computed when the program runs)"]
    return _iq_lines(samples, s)


def _iq_lines(samples: Any, s: Style) -> list[str]:
    import numpy as np

    z = np.asarray(samples, dtype=complex)
    cols = max(10, min(s.width - 30, 64))
    out = []
    for name, part in (("I", z.real), ("Q", z.imag)):
        top = float(np.max(np.abs(part))) if part.size else 0.0
        if name == "Q" and top == 0.0:
            continue
        lo = min(0.0, float(part.min()))
        hi = max(0.0, float(part.max()))
        rng = f"{num(float(part.min()))} to {num(float(part.max()))}"
        out.append(f"  {name} {spark(part.tolist(), cols, s, lo, hi)}  {rng}")
    return out


# ══ QuantumSystem ═══════════════════════════════════════════════════════════


def _system_labels(system: Any) -> list[str]:
    names = labels(system)
    return [names.get(int(i), str(i)) for i in system.layout]


@_shorts("QuantumSystem")
def _short_system(system: Any) -> str:
    layout = tuple(system.layout)
    total = len(system.physical_qudits)
    who = _brief(_system_labels(system), 36)
    if len(layout) == total:
        parts = [f"{count(total, 'qudit')} {who}".rstrip()]
    else:
        parts = [f"{len(layout)} of {count(total, 'qudit')} ({who})"]
    parts.append(count(len(system.couplings), "coupling"))
    parts.append(f"{num(float(system.clock_ghz))} GHz")
    control = system.control_system
    if control is not None:
        controllers = getattr(control, "controllers", None)
        if controllers is None:
            parts.append("1 controller")
        else:
            parts.append(count(len(controllers), "controller"))
            links = getattr(control, "links", {}) or {}
            if links:
                parts.append(", ".join(f"link {k!r}" for k in list(links)[:2]))
    return f"<QuantumSystem {system.name}: {', '.join(parts)}>"


def _rows_of(system: Any) -> list[tuple[str, list[str]]]:
    """(label, cells) of each qudit of the layout: index, f01, T1, T2*, couplings."""
    degree: dict[int, int] = {}
    for c in system.couplings:
        for q in c.qudits:
            degree[q] = degree.get(q, 0) + 1
    rows = []
    physical = system.physical_qudits
    for i in system.layout:
        q = physical[int(i)]
        label = str(getattr(q, "label", None) or i)
        freq = getattr(q, "frequency_hz", None)
        rows.append(
            (
                label,
                [
                    str(int(i)),
                    hz(freq) if freq is not None else "-",
                    us(q.t1_us) if getattr(q, "t1_us", None) is not None else "-",
                    us(q.t2_star_us) if getattr(q, "t2_star_us", None) is not None else "-",
                    str(degree.get(int(i), 0)),
                ],
            )
        )
    return rows


def _table(
    header: Sequence[str], rows: Sequence[Sequence[str]], s: Style, columns: int = 1
) -> list[str]:
    widths = [max([len(header[k])] + [len(r[k]) for r in rows]) for k in range(len(header))]

    def fmt(r: Sequence[str]) -> str:
        return " " + "  ".join(
            r[k].ljust(widths[k]) if k == 0 else r[k].rjust(widths[k]) for k in range(len(r))
        )

    one = len(fmt(header))
    if columns > 1 and len(rows) > 10 and 2 * one + 3 <= s.width:
        half = (len(rows) + 1) // 2
        left, right = rows[:half], rows[half:]
        bar_ = f" {s.g['v']} "
        out = [fmt(header).ljust(one) + bar_ + fmt(header)]
        for k in range(half):
            line = fmt(left[k]).ljust(one)
            if k < len(right):
                line += bar_ + fmt(right[k])
            else:
                line += bar_.rstrip()
            out.append(line)
        return out
    return [fmt(header), *(fmt(r) for r in rows)]


def _range(values: Sequence[float | None], fmt: Callable[[Any], str], dash: str) -> str:
    finite = [v for v in values if v is not None and math.isfinite(v)]
    if not finite:
        return "-"
    lo, hi = min(finite), max(finite)
    return fmt(lo) if lo == hi else f"{fmt(lo)}{dash}{fmt(hi)}"


def _grid(system: Any, s: Style) -> list[str] | None:
    """The coupling graph drawn on a grid, when the qudits lie on one: by
    their sites' positions, or as numbered rows of a square lattice."""
    layout = [int(i) for i in system.layout]
    n = len(layout)
    if n < 4:
        return None
    names = labels(system)
    pairs = {tuple(sorted(c.qudits)) for c in system.couplings if len(c.qudits) == 2}
    place: dict[int, tuple[int, int]] = {}
    sited = getattr(getattr(system, "_description", None), "_sited", None)
    if sited:
        positions = sited[0]
        if len(positions) >= n:
            xs = sorted({round(p[0], 6) for p in positions})
            ys = sorted({round(p[1], 6) for p in positions})
            if len(xs) * len(ys) <= 4 * n:
                column = {x: k for k, x in enumerate(xs)}
                row = {y: k for k, y in enumerate(ys)}
                for i in layout:
                    p = positions[i] if i < len(positions) else None
                    if p is None:
                        return None
                    place[i] = (row[round(p[1], 6)], column[round(p[0], 6)])
    if not place:
        # Numbered rows of a lattice: qudit r * c + k at row r, column k,
        # with exactly the lattice's neighbours coupled.
        if not pairs or layout != list(range(n)):
            return None
        for c in range(2, n):
            if n % c or c * c > n * 4:
                continue
            r = n // c
            edges = set()
            for i in range(n):
                if i % c + 1 < c:
                    edges.add((i, i + 1))
                if i + c < n:
                    edges.add((i, i + c))
            if edges == pairs and r > 1:
                place = {i: (i // c, i % c) for i in range(n)}
                break
        if not place:
            return None
    rows_n = max(p[0] for p in place.values()) + 1
    cols_n = max(p[1] for p in place.values()) + 1
    cell = max(len(names.get(i, str(i))) for i in layout) + 1
    if cols_n * (cell + 1) + 2 > s.width:
        return None
    at = {v: k for k, v in place.items()}
    g = s.g
    out: list[str] = []
    shown_rows = list(range(rows_n))
    elided = None
    if not s.full and rows_n > 10:
        shown_rows = [0, 1, None, rows_n - 2, rows_n - 1]  # type: ignore[list-item]
        elided = (2, rows_n - 3)
    for k, r in enumerate(shown_rows):
        if r is None:
            assert elided is not None
            out.append(f"  {g['vdots']}  (rows {elided[0]}{g['dash']}{elided[1]} not shown)")
            continue
        line = " "
        below = " "
        for c in range(cols_n):
            q = at.get((r, c))
            text = names.get(q, str(q)) if q is not None else ""
            right = at.get((r, c + 1))
            link = (
                g["h"]
                if q is not None and right is not None and tuple(sorted((q, right))) in pairs
                else " "
            )
            line += text.rjust(cell) + link
            down = at.get((r + 1, c))
            mark = (
                g["v"]
                if q is not None and down is not None and tuple(sorted((q, down))) in pairs
                else " "
            )
            below += " " * (cell - 1) + mark + " "
        out.append(line.rstrip())
        nxt = shown_rows[k + 1] if k + 1 < len(shown_rows) else None
        if r < rows_n - 1 and below.strip() and nxt is not None:
            out.append(below.rstrip())
    diagonal = sum(
        1
        for a, b in pairs
        if a in place
        and b in place
        and abs(place[a][0] - place[b][0]) + abs(place[a][1] - place[b][1]) != 1
    )
    if diagonal:
        out.append(f"  (+{count(diagonal, 'coupling')} between qudits not side by side)")
    return out


def _adjacency(couplings: Sequence[Any], names: Mapping[int, str], s: Style) -> list[str]:
    """Each qudit with the most couplings left, then its neighbours, until
    every coupling is listed."""
    import heapq

    near: dict[int, set[int]] = {}
    pairs: list[tuple[int, ...]] = []
    for c in couplings:
        pair = tuple(c.qudits)
        if len(pair) == 2:
            near.setdefault(pair[0], set()).add(pair[1])
            near.setdefault(pair[1], set()).add(pair[0])
        else:
            pairs.append(pair)
    # The qudit with the most couplings left first (the lowest of a tie):
    # a heap whose stale entries are pushed again with their degree now.
    heap = [(-len(m), q) for q, m in near.items()]
    heapq.heapify(heap)
    hubs: list[tuple[int, list[int]]] = []
    while heap:
        degree, hub = heapq.heappop(heap)
        mates = near[hub]
        if not mates:
            continue
        if -degree != len(mates):
            heapq.heappush(heap, (-len(mates), hub))
            continue
        for m in mates:
            near[m].discard(hub)
        hubs.append((hub, sorted(mates)))
        near[hub] = set()
    for pair in pairs:
        hubs.append((pair[0], sorted(pair[1:])))
    hubs.sort()
    entries = [
        f"{names.get(h, str(h))} {s.g['h']} " + " ".join(names.get(m, str(m)) for m in mates)
        for h, mates in hubs
    ]
    if not entries:
        return []
    w = max(len(e) for e in entries) + 4
    per = max(1, min(4, (s.width - 2) // w))
    out = []
    for k in range(0, len(entries), per):
        out.append("  " + "".join(e.ljust(w) for e in entries[k : k + per]))
    return out


def _controllers_text(control: Any, names: dict[int, str], s: Style) -> list[str]:
    controllers = getattr(control, "controllers", None)
    if controllers is None:
        return ["control system: one controller, " + _controller_brief(control, names)]
    links = getattr(control, "links", {}) or {}
    out = [
        "control system: "
        + count(len(controllers), "controller")
        + (", " + ", ".join(f"link {k!r}" for k in links) if links else "")
    ]
    for k, c in enumerate(list(controllers)[:8]):
        out.append(f"  controllers[{k}]: " + _controller_brief(c, names))
    if len(controllers) > 8:
        out.append(f"  {s.g['ell']} {len(controllers) - 8} more")
    return out


def _line_list(lines: Any, names: dict[int, str]) -> str:
    out = []
    for line in lines or ():
        qudits = getattr(line, "qudits", None)
        if qudits is None:
            qudits = (line,)
        for q in qudits:
            try:
                out.append(names.get(int(q), str(q)))
            except (TypeError, ValueError):
                out.append(str(q))
    return _brief(out, 30) if out else "none"


def _controller_brief(c: Any, names: dict[int, str]) -> str:
    kind = " ".join(
        str(x)
        for x in (
            getattr(c, "backend_name", None) or getattr(c, "model", None),
            getattr(c, "version", None),
        )
        if x
    )
    parts = []
    if kind:
        parts.append(kind)
    if getattr(c, "drive_lines", None):
        parts.append("drive " + _line_list(c.drive_lines, names))
    if getattr(c, "readout_lines", None):
        parts.append("readout " + _line_list(c.readout_lines, names))
    if not getattr(c, "drive_lines", None) and not getattr(c, "readout_lines", None):
        parts.append("every line")
    return ", ".join(parts)


@_draws("QuantumSystem")
def _draw_system(system: Any, s: Style) -> list[str]:
    g = s.g
    layout = [int(i) for i in system.layout]
    total = len(system.physical_qudits)
    model = type(system.model).__name__ if getattr(system, "model", None) is not None else None
    calibration = getattr(system, "calibration", None)
    cal = None
    if calibration is not None:
        cal = getattr(calibration, "measurement_run", None) or getattr(calibration, "name", None)
    head = [
        f"QuantumSystem {system.name}",
        count(len(layout), "qudit")
        if len(layout) == total
        else f"{len(layout)} of {count(total, 'qudit')}",
        count(len(system.couplings), "coupling"),
        f"clock {num(float(system.clock_ghz))} GHz",
        model or "",
        f"calibration {cal}" if cal else "",
    ]
    age = getattr(system, "_age_ns", None)
    if age is not None:
        head.append(f"at drift age {ns(age)}")
    out = _wrap(head, s)
    names = labels(system)
    control = system.control_system
    if control is None:
        out.append("no control system (one ideal controller per line)")
    out.append("")
    rows = _rows_of(system)
    header = ["qudit", "", "f01", "T1", "T2*", "couplings"]
    # Qudits alike in every column but their index fold into one row.
    folded: dict[tuple[str, ...], list[tuple[str, list[str]]]] = {}
    for label, cells in rows:
        folded.setdefault(tuple(cells[1:]), []).append((label, cells))
    table: list[list[str]] = []
    for key, members in folded.items():
        if len(members) == 1:
            label, cells = members[0]
            # The index column only when the label is not the index itself.
            table.append([label, "" if label == cells[0] else cells[0], *cells[1:]])
        else:
            who = _brief([m[0] for m in members], 14, g["dash"])
            table.append([who, f"{g['x']}{len(members)}", *key])
    if len(table) > _TABLE_ROWS and not s.full:
        physical = system.physical_qudits
        qs = [physical[i] for i in layout]
        freq = _range([getattr(q, "frequency_hz", None) for q in qs], hz, g["dash"])
        anh = _range([getattr(q, "anharmonicity_hz", None) for q in qs], hz, g["dash"])
        t1 = _range([getattr(q, "t1_us", None) for q in qs], us, g["dash"])
        t2 = _range([getattr(q, "t2_star_us", None) for q in qs], us, g["dash"])
        out.extend(
            _wrap(
                [f"all qudits: f01 {freq}", f"anharmonicity {anh}", f"T1 {t1}", f"T2* {t2}"],
                s,
                "  ",
            )
        )
        out.append(f"  (format(qs, 'full') lists each of the {len(layout):,} qudits)")
    else:
        out.extend(_table(header, table, s, columns=2))
    inside = set(layout)
    every = list(system.couplings)
    couplings = [c for c in every if inside.issuperset(c.qudits)]
    out.append("")
    if len(couplings) < len(every):
        out.append(
            f"{count(len(couplings), 'coupling')} among these qudits, "
            f"of {len(every):,} in the system"
        )
    if couplings:
        strengths = [getattr(c, "strength_hz", None) for c in couplings]
        gates = sorted(
            {
                str(getattr(k, "value", k)).upper() if not isinstance(k, tuple) else str(k)
                for c in couplings
                for k in (getattr(c, "calibrations", None) or {})
            }
        )
        line = f"couplings ({len(couplings):,}; {_range(strengths, hz, g['dash'])}"
        if gates:
            line += "; calibrated " + ", ".join(gates[:4])
        out.append(line + ")")
        drawn = _grid(system, s) if len(couplings) == len(every) else None
        out.extend(drawn if drawn is not None else _adjacency(couplings, names, s))
    else:
        if not every:
            out.append("no couplings")
        drawn = _grid(system, s)
        if drawn is not None:
            out.append("sites")
            out.extend(drawn)
    if control is not None:
        out.append("")
        out.extend(_controllers_text(control, names, s))
    return out


@_shorts("Qudit")
def _short_qudit(q: Any) -> str:
    label = label_of(q.quantum_system, q.index)
    at = f" ({q.index})" if label != str(q.index) else ""
    logical = f", position {q.logical}" if q.logical != q.index else ""
    return f"<Qudit {label}{at} of {q.quantum_system.name}{logical}>"


@_draws("Qudit")
def _draw_qudit(q: Any, s: Style) -> list[str]:
    physical = q.quantum_system.physical_qudits[q.index]
    out: list[str] = _draw_physical(physical, s, _short_qudit(q)[1:-1])
    return out


@_shorts("Register", "_Handles")
def _short_register(r: Any) -> str:
    qudits = list(r)
    if not qudits:
        return "<Register of no qudits>"
    system = qudits[0].quantum_system
    names = labels(system)
    who = _brief([names.get(q.index, str(q.index)) for q in qudits], 40)
    if type(r).__name__ == "_Handles":
        return f"<{count(len(qudits), 'qudit')} {who} of {system.name}>"
    return f"<Register of {count(len(qudits), 'qudit')} {who} of {system.name}>"


@_draws("Register", "_Handles")
def _draw_register(r: Any, s: Style) -> list[str]:
    qudits = list(r)
    out = [_short_register(r)[1:-1]]
    if not qudits:
        return out
    names = labels(qudits[0].quantum_system)
    entries = [f"[{k}] {names.get(q.index, str(q.index))}" for k, q in enumerate(qudits)]
    w = max(len(e) for e in entries) + 2
    per = max(1, (s.width - 2) // w)
    rows = [entries[k : k + per] for k in range(0, len(entries), per)]
    if not s.full and len(rows) > 20:
        rows = [*rows[:18], [s.g["ell"]], rows[-1]]
    out.extend("  " + "".join(e.ljust(w) for e in row) for row in rows)
    return out


# ══ parts of a quantum system ═══════════════════════════════════════════════


@_draws("PhysicalQudit")
def _draw_physical(q: Any, s: Style, title: str | None = None) -> list[str]:
    label = getattr(q, "label", None)
    if title is None:
        title = f"{label} (qudit {q.index})" if label else f"qudit {q.index}"
    head = [title]
    if q.frequency_hz is not None:
        head.append(f"f01 {hz(q.frequency_hz)}")
    if q.anharmonicity_hz is not None:
        head.append(f"anharmonicity {hz(q.anharmonicity_hz)}")
    if q.t1_us is not None:
        head.append(f"T1 {_times(q.t1_us)}")
    if q.t2_star_us is not None:
        head.append(f"T2* {_times(q.t2_star_us)}")
    if getattr(q, "t2_echo_us", None) is not None:
        head.append(f"T2 echo {_times(q.t2_echo_us)}")
    if getattr(q, "thermal_population", 0):
        head.append(f"thermal population {num(q.thermal_population)}")
    out = _wrap(head, s, "  ")
    for word in ("drive", "readout", "tuning"):
        part = getattr(q, word, None)
        if part is not None:
            out.extend(_wrap([f"  {word}: {type(part).__name__}", *_parts(part)], s, "    "))
    calibrations = getattr(q, "calibrations", None) or {}
    if calibrations:
        keys = []
        for k in calibrations:
            if isinstance(k, tuple):
                keys.append(f"{getattr(k[0], 'value', k[0])} on {k[1][0]}-{k[1][1]}")
            else:
                keys.append(str(getattr(k, "value", k)))
        out.append("  calibrated: " + ", ".join(keys))
    site = getattr(q, "site", None)
    if site is not None:
        out.append(f"  site {site}")
    return out


def _times(value: Any) -> str:
    """A time in us, or one per transition."""
    if isinstance(value, Mapping):
        return ", ".join(f"{a}-{b} {us(v)}" for (a, b), v in list(value.items())[:4])
    return us(value)


@_draws("Coupling")
def _draw_coupling(c: Any, s: Style) -> list[str]:
    head = [
        f"Coupling {c.qudits[0]}{s.g['h']}{c.qudits[1]}"
        if len(c.qudits) == 2
        else f"Coupling {c.qudits}",
        f"strength {hz(c.strength_hz)}",
    ]
    operator = getattr(c, "operator", None)
    if operator is not None and str(operator) != "exchange":
        head.append(f"operator {getattr(operator, '__name__', operator)}")
    out = _wrap(head, s)
    for k, v in (getattr(c, "calibrations", None) or {}).items():
        gate = str(getattr(k, "value", k)).upper()
        out.extend(_wrap([f"  {gate}: {type(v).__name__}", *_parts(v)], s, "    "))
    return out


_WAVE_SHAPES: dict[str, Callable[[Any], tuple[dict[str, Any], int] | None]] = {}


def _drag_wave(p: Any) -> tuple[dict[str, Any], int] | None:
    duration = getattr(p, "duration_ns", None)
    if not duration:
        return None
    amplitude = p.amplitude if p.amplitude is not None else 1.0
    params = {
        "duration": float(duration),
        "amplitude": float(amplitude),
        "sigma": float(p.sigma_ns or duration / 4),
        "beta": float(getattr(p, "beta_ns", 0.0) or 0.0),
    }
    return {"shape": "drag", "params": params}, max(1, int(round(duration)))


def _readout_wave(p: Any) -> tuple[dict[str, Any], int] | None:
    duration = getattr(p, "duration_ns", None)
    if not duration:
        return None
    amplitude = p.amplitude if p.amplitude is not None else 1.0
    if p.sigma_ns:
        node = {
            "shape": "gaussian_square",
            "params": {
                "duration": float(duration),
                "amplitude": float(amplitude),
                "sigma": float(p.sigma_ns),
                "risefall": float(2 * p.sigma_ns),
            },
        }
    else:
        node = {
            "shape": "square",
            "params": {"duration": float(duration), "amplitude": float(amplitude)},
        }
    return node, max(1, int(round(duration)))


_WAVE_SHAPES["DragPulse"] = _drag_wave
_WAVE_SHAPES["ReadoutPulse"] = _readout_wave


@_draws("DragPulse", "ReadoutPulse")
def _draw_wave(p: Any, s: Style) -> list[str]:
    name = type(p).__name__
    parts = [name]
    for field, value, default in _fields(p):
        if value is None or default:
            continue
        parts.append(f"{_field_name(field)} {value_text(field, value)}")
    if name == "ReadoutPulse" and p.sigma_ns:
        parts.append("gaussian_square")
    out = _wrap(parts, s)
    made = _WAVE_SHAPES[name](p)
    if made is None:
        return out
    node, cycles = made
    try:
        from .controller import sample_waveform

        samples = sample_waveform(node, cycles, 1)
    except Exception:  # noqa: BLE001
        return out
    out.extend(_iq_lines(samples, s))
    out.append(f"  (1 sample per ns; {num(cycles)} ns)")
    return out


def _capabilities(supports: Iterable[Any]) -> list[str]:
    """What a controller supports, in the API's words."""
    words = []
    for c in supports:
        word = str(c)
        word = "runtime tone update" if word == "runtime_frame_update" else word.replace("_", " ")
        words.append(word)
    return words


def _listed(prefix: str, items: Sequence[str], s: Style, indent: str = "  ") -> list[str]:
    """*prefix* and *items* joined by commas, wrapped to the width."""
    out: list[str] = []
    line = prefix
    for k, item in enumerate(items):
        word = item + ("," if k < len(items) - 1 else "")
        if line.strip() and len(line) + 1 + len(word) > s.width:
            out.append(line)
            line = indent + word
        else:
            line = f"{line} {word}" if line.strip() else line + word
    out.append(line)
    return out


# ══ ControlSystem, Controller, Link ═════════════════════════════════════════


def _box(title: str, body: Sequence[str], width: int, s: Style) -> list[str]:
    g = s.g
    inner = width - 4
    top = g["tl"] + g["h"] + " " + title + " "
    top = top + g["h"] * max(0, width - len(top) - 1) + g["tr"]
    lines = [top]
    for text in body:
        lines.append(f"{g['v']} {_pad(text, inner)} {g['v']}")
    lines.append(g["bl"] + g["h"] * (width - 2) + g["br"])
    return lines


def _controller_body(c: Any) -> list[str]:
    body = []
    kind = " ".join(str(x) for x in (getattr(c, "model", None), getattr(c, "version", None)) if x)
    backend = getattr(c, "backend", None)
    if backend is not None:
        body.append(f"backend {getattr(backend, 'name', backend)}")
    if kind:
        body.append(kind)
    if c.drive_lines:
        body.append("drive lines   " + _line_list(c.drive_lines, {}))
    if c.readout_lines:
        body.append("readout lines " + _line_list(c.readout_lines, {}))
    if not c.drive_lines and not c.readout_lines:
        body.append("every line")
    clock = getattr(c, "clock_ghz", None)
    if clock:
        body.append(f"clock {num(clock)} GHz")
    memory = getattr(c, "waveform_memory_samples", None)
    if memory:
        body.append(f"waveform memory {memory:,} samples")
    tones = getattr(c, "max_frequencies_per_line", None)
    if tones:
        body.append(f"up to {count(tones, 'tone')} a line")
    latency = getattr(c, "feedback_latency_cycles", None)
    if latency:
        body.append(f"feedback {latency:,} cycles")
    return body


def _link_text(name: str, link: Any) -> list[str]:
    out = [f"'{name}'"]
    if link.fixed_ns:
        out.append(f"{ns(link.fixed_ns)} fixed")
    if link.feedback_ns:
        out.append(f"{ns(link.feedback_ns)} to feed")
    if link.bytes_per_ns:
        out.append(f"{num(link.bytes_per_ns)} B/ns")
    out.append(f"{link.slots} slots")
    return out


def _ends(link: Any, controllers: Sequence[Any]) -> list[int]:
    ends = []
    for c in link.controllers or ():
        for k, mine in enumerate(controllers):
            if mine is c or mine == c:
                ends.append(k)
                break
    return ends


@_draws("ControlSystem")
def _draw_control(control: Any, s: Style) -> list[str]:
    g = s.g
    controllers = list(control.controllers)
    links = dict(control.links or {})
    head = [
        "ControlSystem",
        count(len(controllers), "controller"),
        count(len(links), "link"),
    ]
    if control.max_concurrent_drives is not None:
        head.append(f"at most {count(control.max_concurrent_drives, 'drive')} at once")
    if control.max_concurrent_readouts is not None:
        head.append(f"at most {count(control.max_concurrent_readouts, 'readout')} at once")
    out = _wrap(head, s)
    if not controllers:
        out.append("no controllers listed: one ideal controller per line")
        for name, link in links.items():
            out.append(f"link {', '.join(_link_text(name, link))}")
        return out
    bodies = [_controller_body(c) for c in controllers]
    pair = None
    if len(controllers) == 2 and len(links) <= 1:
        pair = next(iter(links.items()), None)
    box_w = min(40, max(max(len(t) for t in b) for b in bodies) + 4)
    if len(controllers) == 2 and 2 * box_w + 18 <= s.width:
        gap = 18
        left = _box("controllers[0]", bodies[0], box_w, s)
        right = _box("controllers[1]", bodies[1], box_w, s)
        mid = [""] * max(len(left), len(right))
        if pair is not None:
            words = _link_text(*pair)
            arrow = g["left"] + g["h"] * (gap - 4) + g["right"]
            mid[1] = words[0].center(gap - 2)
            mid[2] = arrow.center(gap - 2)
            for k, w in enumerate(words[1:], start=3):
                if k < len(mid) - 1:
                    mid[k] = w.center(gap - 2)
        n = max(len(left), len(right))
        left += [" " * box_w] * (n - len(left))
        right += [""] * (n - len(right))
        for k in range(n):
            out.append(f"{left[k]} {mid[k]:^{gap - 2}} {right[k]}")
    else:
        for k, body in enumerate(bodies):
            out.extend(_box(f"controllers[{k}]", body, box_w, s))
        for name, link in links.items():
            ends = _ends(link, controllers)
            between = " and ".join(f"controllers[{k}]" for k in ends) or "every controller"
            out.extend(_listed(f"link {name!r}:", [*_link_text(name, link)[1:], between], s))
    if pair is None and len(controllers) == 2:
        for name, link in links.items():
            out.extend(_listed(f"link {name!r}:", _link_text(name, link)[1:], s))
    supports = getattr(controllers[0], "supports", None)
    if supports is not None and all(getattr(c, "supports", None) == supports for c in controllers):
        out.extend(_listed("supports:", _capabilities(supports), s))
    return out


@_draws("Controller")
def _draw_controller(c: Any, s: Style) -> list[str]:
    head = ["Controller", *(" ".join(x.split()) for x in _controller_body(c)[:3])]
    out = _wrap(head, s, "  ")
    rest = [
        f"{_field_name(name)} {value_text(name, value)}"
        for name, value, default in _fields(c)
        if not default
        and name
        not in (
            "drive_lines",
            "readout_lines",
            "model",
            "version",
            "backend",
            "supports",
            "waveform_memory_samples",
            "max_frequencies_per_line",
        )
    ]
    out.extend(_wrap(["  " + rest[0], *rest[1:]], s, "  ") if rest else [])
    supports = getattr(c, "supports", None)
    if supports is not None:
        out.extend(_listed("  supports:", _capabilities(supports), s, "    "))
    return out


@_draws("Link")
def _draw_link(link: Any, s: Style) -> list[str]:
    head = ["Link", *_link_text("", link)[1:]]
    if link.slot_bytes:
        head.append(f"{link.slot_bytes:,} B a slot")
    if link.per_controller:
        head.append("one per controller")
    out = _wrap(head, s)
    ends = list(link.controllers or ())
    for k, c in enumerate(ends):
        brief = " ".join(", ".join(_controller_body(c)[:3]).split())
        out.append(f"  {'between' if k == 0 else 'and'} {brief}")
    return out


# ══ SimulationResult, Branch ════════════════════════════════════════════════


def _level_names(result: Any) -> dict[int, str]:
    found = vars(result).get("_labels") if hasattr(result, "__dict__") else None
    if found is not None and not isinstance(found, Mapping):
        try:
            physical = found.physical_qudits
            found = {q: physical[q].label for q in result.qudits}
        except (IndexError, KeyError, AttributeError, TypeError):
            found = None
    return {q: str(v) for q, v in found.items() if v} if isinstance(found, Mapping) else {}


def _result_qudits(r: Any, names: Mapping[int, str], most: int) -> str:
    qudits = list(r.qudits)
    if all(q in names for q in qudits):
        return _brief([names[q] for q in qudits], most)
    if len(qudits) == 1:
        return f"qudit {qudits[0]}"
    return "qudits " + _brief([str(q) for q in qudits], most)


@_shorts("SimulationResult")
def _short_result(r: Any) -> str:
    names = _level_names(r)
    who = _result_qudits(r, names, 24)
    dims = sorted(set(r.dims))
    levels = f"{dims[0]} levels" if len(dims) == 1 else "levels " + "/".join(map(str, r.dims))
    parts = [f"{who} ({levels})", f"{num(r.times_ns[0])}{'-'}{ns(r.times_ns[1])}"]
    parts.append(count(len(r.measurements), "readout"))
    parts.append(count(len(r.branches), "branch", "branches"))
    parts.append("no shots" if r.records is None else count(len(r.records), "shot"))
    if r.acceptance != 1.0:
        parts.append(f"acceptance {num(r.acceptance)}")
    return f"<SimulationResult {', '.join(parts)}>"


@_draws("SimulationResult")
def _draw_result(r: Any, s: Style) -> list[str]:
    import numpy as np

    g = s.g
    names = _level_names(r)
    out = [_short_result(r)[1:-1].replace(", ", g["sep"])]
    cells = max(10, min(40, s.width - 30))
    # Populations: one block per qudit.
    out.append(f"populations at {ns(r.times_ns[1])}")
    for q in r.qudits[:8]:
        try:
            pops = r.level_populations(q)
        except Exception:  # noqa: BLE001
            continue
        who = names.get(q, f"qudit {q}")
        if len(r.qudits) > 1:
            out.append(f"  {who}")
        for level, p in enumerate(pops[:8]):
            out.append(
                f"  |{level}>  {num(p) if not math.isfinite(p) else f'{p:.4f}'}  {bar(p, cells, s)}"
            )
        if len(pops) > 8:
            rest = float(np.nansum(pops[8:]))
            out.append(f"  {g['ell']} {len(pops) - 8} more levels, sum {rest:.4f}")
    if len(r.qudits) > 8:
        out.append(f"  {g['ell']} {len(r.qudits) - 8} more qudits; level_populations(q) gives each")
    # The state.
    rho = np.asarray(r.density_matrix)
    if rho.ndim == 2 and rho.size:
        dim = rho.shape[0]
        basis = [f"|{k}>" for k in range(dim)] if len(r.qudits) == 1 else None
        out.extend(_matrix(rho, s, "density matrix |rho|", basis, basis))
        trace = float(np.real(np.trace(rho)))
        # tr(rho^2) as the sum of |rho_ij|^2: rho is Hermitian.
        purity = float(np.vdot(rho, rho).real) / (trace * trace) if trace else float("nan")
        out.append(f"  trace {trace:.4f}{g['sep']}purity {purity:.4f}")
    # Readouts.
    records = r.records
    for k, m in enumerate(r.measurements[:4]):
        who = names.get(m.qudit, f"qudit {m.qudit}")
        when = f"{num(m.start_ns)}{g['dash']}{ns(m.end_ns)}"
        head = f"readout {m.readout}{g['sep']}{who}{g['sep']}{when}"
        if records is None:
            out.append(head)
            continue
        # At most _SHOTS shots are counted: records scale with the shots.
        column = np.asarray(records[:_SHOTS])[:, k] if len(records) else np.zeros(0, dtype=int)
        taken = column[column >= 0]
        if len(records) > _SHOTS:
            head += f"{g['sep']}{count(len(taken), 'shot')} of the first {_SHOTS:,}"
        else:
            head += f"{g['sep']}{count(len(taken), 'shot')}"
        out.append(head)
        if len(taken):
            values, counts = np.unique(taken, return_counts=True)
            total = int(counts.sum())
            for v, c in zip(values.tolist(), counts.tolist(), strict=True):
                out.append(f"  {v:>3} {c:>9,}  {bar(c / total, cells, s)} {100 * c / total:.1f}%")
    if len(r.measurements) > 4:
        out.append(f"{g['ell']} {len(r.measurements) - 4} more readouts; records holds every shot")
    # Branches.
    # At most _SHOTS branches are read: sampled branches scale with the shots.
    every = r.branches
    read = every[:_SHOTS] if len(every) > _SHOTS else every
    if read and (len(every) > 1 or r.measurements):
        if read is every:
            out.append(f"branches ({len(every):,}, by probability)")
        else:
            out.append(f"branches (the likeliest of the first {len(read):,} of {len(every):,})")
        limit = len(read) if s.full else 8
        top = heapq.nlargest(
            limit,
            read,
            key=lambda b: b.probability if math.isfinite(b.probability) else -math.inf,
        )
        for b in top:
            out.append("  " + _branch_text(b, g))
        if len(read) > len(top):
            rest = max(
                0.0,
                math.fsum(b.probability for b in read) - math.fsum(b.probability for b in top),
            )
            more = "more" if read is every else "more of those read"
            out.append(f"  {g['ell']} {len(read) - len(top):,} {more}, probability {rest:.5f}")
    return out


def _branch_text(b: Any, g: Mapping[str, str]) -> str:
    text = f"levels {tuple(b.levels)}"
    outcomes = tuple(getattr(b, "outcomes", b.levels))
    if outcomes != tuple(b.levels):
        wrong = sum(x != y for x, y in zip(outcomes, b.levels, strict=False))
        text += f"  read {outcomes} {g['mark']} {count(wrong, 'misread')}"
    text += f"  {b.probability:.5f}" if math.isfinite(b.probability) else "  nan"
    if b.calls:
        called = sorted({c.function for c in b.calls})
        text += f"  {count(len(b.calls), 'call')} ({', '.join(called[:3])})"
    return text


@_draws("Branch")
def _draw_branch(b: Any, s: Style) -> list[str]:
    return ["Branch  " + _branch_text(b, s.g)]


# ══ KernelMap ═══════════════════════════════════════════════════════════════


def _closest_gate(m: Any) -> tuple[str, float] | None:
    from .gates import Gate

    best: tuple[str, float] | None = None
    import numpy as np

    d = 2 ** len(m.levels)
    candidates: list[tuple[str, Any]] = [("I", np.eye(d))]
    candidates += [(g.name, g) for g in Gate]
    for name, gate in candidates:
        try:
            e = m.error(gate)
        except Exception:  # noqa: BLE001
            continue
        if best is None or e < best[1]:
            best = (name, e)
    return best


@_shorts("KernelMap")
def _short_map(m: Any) -> str:
    who = ", ".join(f"qudit {q}" for q in m.qudits)
    levels = "/".join(map(str, m.levels))
    return f"<KernelMap {who} ({levels} levels)>"


@_draws("KernelMap")
def _draw_map(m: Any, s: Style) -> list[str]:
    g = s.g
    head = _short_map(m)[1:-1]
    parts = [head]
    best = _closest_gate(m)
    if best is not None:
        # An error within rounding of 0 (1e-16 on one machine, 0 on another) is 0.
        error = num(best[1], 3) if abs(best[1]) >= 1e-12 else "0"
        parts.append(f"closest gate {best[0]}, error {error}")
    try:
        leak = m.leakage()
        parts.append(f"leakage {num(leak, 3) if abs(leak) >= 1e-12 else '0'}")
    except Exception:  # noqa: BLE001
        pass
    if best is not None:
        try:
            from .gates import Gate

            gate = Gate[best[0]] if best[0] != "I" else None
            import numpy as np

            ideal = gate if gate is not None else np.eye(2 ** len(m.levels))
            paulis = m.pauli_error(ideal)
            top = sorted(paulis.items(), key=lambda kv: -kv[1])[:3]
            parts.append("Pauli error " + ", ".join(f"{k} {num(v, 3)}" for k, v in top))
        except Exception:  # noqa: BLE001
            pass
    out = _wrap(parts, s)
    out.extend(_matrix(m.superoperator, s, "superoperator |S|"))
    del g
    return out


# ══ EmulationResult ═════════════════════════════════════════════════════════

_CALLS = 100_000


@_draws("EmulationResult")
def _draw_emulation(run: Any, s: Style) -> list[str]:
    import numpy as np

    g = s.g
    sent = set(getattr(run, "_sent", ()) or ())
    # The calls of at most _CALLS shots are read: a run's calls scale with
    # its shots.
    shots = run.calls[:_CALLS] if len(run.calls) > _CALLS else run.calls
    traces = [c for i, shot in enumerate(shots) for k, c in enumerate(shot) if (i, k) not in sent]
    calls = sum(len(shot) for shot in shots)
    late = sum(not c.in_time for c in traces)
    whole = shots is run.calls
    head = [
        "EmulationResult",
        count(len(run.calls), "shot"),
        count(calls, "call") if whole else f"{calls:,} calls in the first {_CALLS:,} shots",
        f"{late:,} late ({100 * late / len(traces):.1f}%)" if traces else "0 late",
    ]
    if run.wall_s > 0:
        # Past _CALLS shots, the rate of the shots read, scaled to all of them.
        rate = calls / run.wall_s * (1 if whole else len(run.calls) / len(shots))
        head.append(f"{'' if whole else 'about '}{num(rate)} calls/s")
    head.append(f"{num(run.wall_s)} s wall")
    out = _wrap(head, s)
    if not whole:
        out.append(f"late calls and latencies of the first {_CALLS:,} shots")
    if not traces:
        out.append("no answered calls")
        return out
    latency = np.array([c.latency_ns for c in traces], dtype=float)
    budgets = np.array([c.budget_ns for c in traces], dtype=float)
    finite = latency[np.isfinite(latency)]
    if not finite.size:
        out.append("no finite latency")
        return out
    budget = float(np.median(budgets)) if budgets.size else float("nan")
    one = bool(budgets.size) and bool(np.all(budgets == budgets[0]))
    out.append(f"answer latency, budget {num(budget)} ns" + ("" if one else " (median)"))
    bins = 8
    lo, hi = float(finite.min()), float(finite.max())
    if hi <= lo:
        hi = lo + 1.0
    edges = np.linspace(lo, hi, bins + 1)
    counts, _ = np.histogram(finite, bins=edges)
    most = int(counts.max()) or 1
    cells = max(10, min(36, s.width - 50))
    ranges = [f"{num(edges[k])}{g['dash']}{num(edges[k + 1])} ns" for k in range(bins)]
    rw = max(len(x) for x in ranges)
    for k in range(bins):
        a, b = edges[k], edges[k + 1]
        shown = bar(counts[k] / most, cells, s)
        line = f"  {ranges[k]:>{rw}} {int(counts[k]):>7,}  {shown:<{cells}}"
        if math.isfinite(budget) and (a <= budget < b or (k == bins - 1 and budget == b)):
            line += f" {g['tick']} budget {num(budget)} ns is in this bin"
        out.append(line)
    if math.isfinite(budget) and budget < lo:
        out.append(f"  {g['tick']} budget {num(budget)} ns is below every answer")
    elif math.isfinite(budget) and budget > hi:
        out.append(f"  {g['tick']} budget {num(budget)} ns is above every answer")
    q = np.percentile(finite, [50, 90, 99])
    out.append(
        f"  median {num(q[0])} ns{g['sep']}p90 {num(q[1])} ns{g['sep']}p99 {num(q[2])} ns"
        f"{g['sep']}max {num(hi)} ns"
    )
    return out


# ══ the rest ════════════════════════════════════════════════════════════════


@_shorts("Pulse")
def _short_pulse(p: Any) -> str:
    wave = p.waveform or {}
    shape = wave.get("shape", "waveform") if isinstance(wave, Mapping) else "waveform"
    end = p.start_cycles + p.duration_cycles
    cond = f", {count(len(p.conditions), 'condition')}" if p.conditions else ""
    return (
        f"<Pulse {p.kind} on line {p.line} (qudit {p.qudit}), cycles {p.start_cycles:,}-{end:,}: "
        f"{shape}{cond}>"
    )


@_draws("CompiledKernel")
def _draw_compiled(c: Any, s: Style) -> list[str]:
    d = c._dispatch
    kernel = c.kernel
    system = c.quantum_system
    out = [f"CompiledKernel {kernel.__qualname__}{kernel.__signature__}"]
    parts = [
        f"for {system.name}" if system is not None else "for the quantum system it is called with"
    ]
    parts.append(f"schedule {d.options.schedule}")
    passes = [str(getattr(p, "value", p)) for p in d.options.passes]
    if passes:
        parts.append("passes " + ", ".join(passes))
    out.extend(_wrap(parts, s, "  ") if parts else [])
    out[1:] = ["  " + x.lstrip() for x in out[1:]]
    info = c.cache_info()
    out.append(f"  compiled {count(info.compiled, 'time')}, {info.size:,} cached")
    return out
