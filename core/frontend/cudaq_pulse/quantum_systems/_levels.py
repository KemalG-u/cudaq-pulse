# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Residual ZZ entries that name the levels they couple
(``ResidualZZ(..., levels=(i, j))``), and the quantum systems that have some.

Imported at the first such entry: an entry without levels, and a system
whose entries name none, are built, compared, printed, pickled, written and
fingerprinted by ``base.py`` as before.
"""

from __future__ import annotations

import threading
from collections.abc import Sequence
from dataclasses import field, make_dataclass
from typing import Any

from .._errors import InvalidTypeError, InvalidValueError, _hide
from .._pickling import rebuilt
from .base import ResidualZZ, _Description

# pytest leaves this module's lines out of a PulseError's traceback.
__tracebackhide__ = _hide

_LOCK = threading.Lock()


def pair_levels(levels: Any) -> tuple[int, int]:
    """*levels* as a tuple: one level of each of the two qudits, an int of 0
    or more."""
    if isinstance(levels, Sequence) and not isinstance(levels, (str, bytes)):
        levels = tuple(levels)
        if len(levels) == 2 and all(
            level.__class__ is not bool and isinstance(level, int) for level in levels
        ):
            if min(levels) >= 0:
                return (int(levels[0]), int(levels[1]))
            raise InvalidValueError(
                f"levels names level {min(levels)}; a level is 0 or more, as (2, 2)"
            )
    raise InvalidTypeError(
        f"levels must name one level of each of the two qudits, as (2, 2); got {levels!r}"
    )


def _post_init(self: Any) -> None:
    # What dataclasses.replace and copy.replace pass, as the constructor
    # takes it.
    set_ = object.__setattr__
    if self.qudits.__class__ is not tuple and isinstance(self.qudits, Sequence):
        set_(self, "qudits", tuple(self.qudits))
    set_(self, "levels", pair_levels(self.levels))


def _reduce(self: Any) -> tuple[Any, ...]:
    return (ResidualZZ, (self.qudits, self.rate_hz, self.levels))


# The class of a ResidualZZ given levels: one more field. Named as the class
# it extends, as its entries print.
LeveledZZ: type[ResidualZZ] = make_dataclass(
    "ResidualZZ",
    [("levels", "tuple[int, int]", field())],
    bases=(ResidualZZ,),
    namespace={"__post_init__": _post_init, "__reduce__": _reduce},
    frozen=True,
    module=ResidualZZ.__module__,
)


def leveled(entry: ResidualZZ, levels: Any) -> None:
    """Make *entry*, just built by ``ResidualZZ.__init__``, the entry that
    couples *levels*."""
    set_ = object.__setattr__
    set_(entry, "levels", pair_levels(levels))
    set_(entry, "__class__", LeveledZZ)


class LevelsDescription:
    """What a description adds when some of its ResidualZZ entries name
    levels: the entries by index (``_levels_zz``), and their levels in the
    fingerprint. Mixed in before the description's own class, with no
    storage of its own, so a description changes to it in place."""

    __slots__ = ()
    # The description class it extends; set on each class made from it.
    _without_levels: type[_Description]

    @property
    def _levels_zz(self) -> tuple[tuple[int, Any], ...]:
        entries: Sequence[Any] = self.residual_zz  # type: ignore[attr-defined]
        return tuple((i, x) for i, x in enumerate(entries) if x.levels is not None)

    @property
    def _fingerprint_extra(self) -> tuple[Any, ...]:
        extra: tuple[Any, ...] = super()._fingerprint_extra  # type: ignore[misc]
        return (*extra, ("levels", tuple((i, x.levels) for i, x in self._levels_zz)))

    @_fingerprint_extra.setter
    def _fingerprint_extra(self, value: tuple[Any, ...]) -> None:
        # A description with readout crosstalk writes its own extra once it
        # is built, into its slot: the levels are added when it is read.
        # The classes after this one: another mixin may come before it.
        mro = type(self).__mro__
        for klass in mro[mro.index(LevelsDescription) + 1 :]:
            found = klass.__dict__.get("_fingerprint_extra")
            if found is not None:
                found.__set__(self, value)
                return

    def __reduce__(self) -> tuple[Any, ...]:
        # As the description it extends: building that again checks the
        # entries, which makes it this class again.
        reduced: Any = super().__reduce__()
        function: Any = reduced[0]
        arguments: tuple[Any, ...] = reduced[1]
        if function is rebuilt and arguments[0] is type(self):
            arguments = (self._without_levels, *arguments[1:])
        return (function, arguments, *reduced[2:])


_CLASSES: dict[type, type] = {}


def levels_class(cls: type) -> type:
    """The class of a description of *cls* whose ResidualZZ entries name
    levels; *cls* itself if it is one."""
    if issubclass(cls, LevelsDescription):
        return cls
    found = _CLASSES.get(cls)
    if found is None:
        with _LOCK:
            found = _CLASSES.get(cls)
            if found is None:
                found = type(
                    f"_Levels{cls.__name__.lstrip('_')}",
                    (LevelsDescription, cls),
                    {"__slots__": (), "__module__": cls.__module__, "_without_levels": cls},
                )
                _CLASSES[cls] = found
    return found
