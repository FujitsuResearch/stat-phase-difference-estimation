# Copyright (c) 2026 Fujitsu Limited
# SPDX-License-Identifier: BSD-3-Clause-Clear
"""Estimators of the ACDF and UDF."""

from __future__ import annotations

from typing import Tuple

import numpy as np

# --- Appendix C is implemented in acdf_core ----------------------------------
from acdf_core import (ACDF_BUDGET, ASYMPTOTIC_BETA, max_mode, coeff_F,
                       coeff_F_abs, fourier_sum, truncation_order_beta)

__all__ = [
    # re-exported from acdf_core
    "ACDF_BUDGET", "ASYMPTOTIC_BETA", "max_mode", "coeff_F", "coeff_F_abs",
    "fourier_sum", "truncation_order_beta", "truncation_order_beta_opt_new",
    # specific to this module
    "prob_to_overlap",
    "one_dim_cdf", "one_dim_udf",
    "one_dim_cdf_reference", "one_dim_udf_reference",
]


def truncation_order_beta_opt_new(delta: float,
                                  epsilon_step_func: float) -> list:
    """Alias of ``acdf_core.truncation_order_beta`` returning a list ``[d, beta]``."""
    d, beta = truncation_order_beta(delta, epsilon_step_func)
    return [d, beta]


# ---------------------------------------------------------------------------
# Shot noise
# ---------------------------------------------------------------------------
def prob_to_overlap(prob_measure: float, n_shot: int, rng=None) -> float:
    """Draw Bernoulli outcomes of the Hadamard test; ``n_shot = 0`` means no shot noise."""
    if n_shot == 0:
        return 2.0 * prob_measure - 1.0
    rng = np.random.default_rng() if rng is None else rng
    draws = np.where(rng.random(n_shot) <= prob_measure, 1.0, -1.0)
    return float(draws.mean())


# ---------------------------------------------------------------------------
# 1-D estimators
# ---------------------------------------------------------------------------
def _grouped(k_values, real, imag):
    """Collapse repeated ``k`` into ``(unique k, summed Re, summed Im)``."""
    k = np.asarray(k_values, dtype=np.int64)
    uniq, inverse = np.unique(k, return_inverse=True)
    re_sum = np.bincount(inverse, weights=np.asarray(real, dtype=float),
                         minlength=uniq.size)
    im_sum = np.bincount(inverse, weights=np.asarray(imag, dtype=float),
                         minlength=uniq.size)
    return uniq, re_sum, im_sum, len(k)


def _split(overlaps) -> Tuple[np.ndarray, np.ndarray]:
    arr = np.asarray(overlaps, dtype=object) if np.asarray(overlaps).dtype == object \
        else np.asarray(overlaps)
    return arr[:, 1].astype(float), arr[:, 2].astype(float)


def one_dim_cdf(x, overlaps, k_values, d_k: int, beta: float) -> np.ndarray:
    """ACDF estimator."""
    x = np.asarray(x, dtype=float)
    if overlaps is None or len(overlaps) == 0:
        return np.full_like(x, 0.5)
    weight = coeff_F_abs(d_k, beta).sum()
    if weight == 0.0:
        return np.full_like(x, 0.5)
    re, im = _split(overlaps)
    uniq, re_sum, im_sum, n = _grouped(k_values, re, im)
    angle = np.outer(uniq, x)
    total = 2.0 * re_sum @ np.sin(angle) + 2.0 * im_sum @ np.cos(angle)
    return 0.5 + total / n * weight


def one_dim_udf(x, overlaps, k_values, d_k: int, beta: float) -> np.ndarray:
    """Unnormalised distribution function, i.e. the derivative of the ACDF."""
    x = np.asarray(x, dtype=float)
    if overlaps is None or len(overlaps) == 0:
        return np.zeros_like(x)
    weight = coeff_F_abs(d_k, beta).sum()
    if weight == 0.0:
        return np.zeros_like(x)
    re, im = _split(overlaps)
    uniq, re_sum, im_sum, n = _grouped(k_values, re, im)
    angle = np.outer(uniq, x)
    total = 2.0 * (uniq * re_sum) @ np.cos(angle) - 2.0 * (uniq * im_sum) @ np.sin(angle)
    return total / n * weight


def one_dim_cdf_reference(x, overlaps, k_values, d_k: int, beta: float):
    """Direct loop over the samples, kept for validation."""
    if not isinstance(overlaps, np.ndarray) or overlaps.size == 0:
        return 0.5
    weight = np.sum([abs(coeff_F(k, d_k, beta))
                     for k in range(1, max_mode(d_k) + 1)])
    if weight == 0:
        return 0.5
    total = 0.0
    for i in range(len(overlaps)):
        k = k_values[i]
        _, re, im = overlaps[i]
        total = total + (2.0 * re * np.sin(k * x) + 2.0 * im * np.cos(k * x))
    return 0.5 + total / len(overlaps) * weight


def one_dim_udf_reference(x, overlaps, k_values, d_k: int, beta: float):
    """Direct loop over the samples, kept for validation."""
    if not isinstance(overlaps, np.ndarray) or overlaps.size == 0:
        return 0.0
    weight = np.sum([abs(coeff_F(k, d_k, beta))
                     for k in range(1, max_mode(d_k) + 1)])
    if weight == 0:
        return 0.0
    total = 0.0
    for i in range(len(overlaps)):
        k = k_values[i]
        _, re, im = overlaps[i]
        total = total + (2.0 * k * re * np.cos(k * x) - 2.0 * k * im * np.sin(k * x))
    return total / len(overlaps) * weight
