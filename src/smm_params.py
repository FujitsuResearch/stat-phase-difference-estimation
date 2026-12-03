# Copyright (c) 2026 Fujitsu Limited
# SPDX-License-Identifier: BSD-3-Clause-Clear
"""Angle-dependent parameters of the STAR-magic mutation (SMM) protocol."""
from __future__ import annotations
from smm_data import rus_clock_starv3_modified

MODES = ("acc", "spd")
_MODE_NAME = {"acc": "accuracy", "spd": "speed"}
_CACHE: dict = {}


def _funcs(p_ph: float, mode: str):
    key = (p_ph, mode)
    if key not in _CACHE:
        _CACHE[key] = rus_clock_starv3_modified(p_ph, _MODE_NAME[mode])
    return _CACHE[key]


def alpha_rus(theta: float, p_ph: float, mode: str) -> float:
    return float(_funcs(p_ph, mode)[0](theta))


def c_smm(theta: float, p_ph: float, mode: str) -> float:
    """Return C_smm in clocks."""
    return float(_funcs(p_ph, mode)[1](theta)) * 1e6
