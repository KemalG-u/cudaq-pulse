# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Schedule visualization (needs matplotlib, the ``[viz]`` extra)."""

from .._errors import _hide
from .timeline import plot_schedule, save_schedule

# pytest leaves this module's lines out of a PulseError's traceback.
__tracebackhide__ = _hide

__all__ = ["plot_schedule", "save_schedule"]
