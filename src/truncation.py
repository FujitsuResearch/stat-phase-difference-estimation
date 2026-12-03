# Copyright (c) 2026 Fujitsu Limited
# SPDX-License-Identifier: BSD-3-Clause-Clear
"""Truncation orders and Fourier coefficients for the resource estimation."""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from acdf_core import (ACDF_BUDGET, ASYMPTOTIC_BETA, TruncationTable,
                       beta_heaviside, chebyshev_degree, coeff_F_abs,
                       fourier_sum, max_mode, truncation_order_beta)

__all__ = ["fourier_coeffs", "truncation_order_beta", "TruncationTable",
           "ACDF_BUDGET", "ASYMPTOTIC_BETA", "max_mode", "fourier_sum"]

#: alias
_beta_heaviside = beta_heaviside
_chebyshev_degree = chebyshev_degree


def fourier_coeffs(K: int, beta: float,
                   asymptotic: Optional[bool] = None) -> Tuple[np.ndarray, np.ndarray]:
    """Return |F_n| for n = 1, 3, 5, ..., 2K+1 (the n = 0 term 1/2 is added separately)."""
    a = coeff_F_abs(K, beta, asymptotic)
    n = np.arange(1, 2 * K + 2, 2)
    return n, a[n - 1]
