# Copyright (c) 2026 Fujitsu Limited
# SPDX-License-Identifier: BSD-3-Clause-Clear
"""Importance sampling of the 2D-ACDF of Fig. 8."""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from acdf_core import coeff_F_abs, max_mode


def _pieces(real: np.ndarray, imag: np.ndarray, j: np.ndarray, t: np.ndarray,
            s: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Coefficients of cos(t y) and sin(t y) in alpha and beta, per sample."""
    R0, I0 = real[0][j, t], imag[0][j, t]
    R1, I1 = real[1][j, t], imag[1][j, t]
    zero = (t == 0)

    Ac = np.where(zero, I0, np.where(s == 0, -R0, R1))
    As = np.where(zero, 0.0, np.where(s == 0, I0, I1))
    Bc = np.where(zero, R0, np.where(s == 0, I0, -I1))
    Bs = np.where(zero, 0.0, np.where(s == 0, R0, R1))
    # j = 0: the term is real, so alpha takes the coefficients of beta
    Ac = np.where(j == 0, Bc, Ac)
    As = np.where(j == 0, Bs, As)
    return Ac, As, Bc, Bs


def _assemble(X, Y, real, imag, d_diff, d_E, beta_diff, beta_E,
              j_idx, t_idx, s_idx, weight, n_sample):
    """Shared back end: scatter the per-sample coefficients and contract."""
    X = np.asarray(X, float)
    Y = np.asarray(Y, float)
    kE = max_mode(d_E)
    jw = 0.25 + float(coeff_F_abs(d_diff, beta_diff).sum())

    uj, inv = np.unique(np.asarray(j_idx, int), return_inverse=True)
    nJ, nT = uj.size, kE + 1

    Ac, As, Bc, Bs = _pieces(real, imag, np.asarray(j_idx, int),
                             np.asarray(t_idx, int), np.asarray(s_idx, int))
    w = np.asarray(weight, float)
    flat = inv * nT + np.asarray(t_idx, int)
    size = nJ * nT
    Mac = np.bincount(flat, weights=w * Ac, minlength=size).reshape(nJ, nT)
    Mas = np.bincount(flat, weights=w * As, minlength=size).reshape(nJ, nT)
    Mbc = np.bincount(flat, weights=w * Bc, minlength=size).reshape(nJ, nT)
    Mbs = np.bincount(flat, weights=w * Bs, minlength=size).reshape(nJ, nT)

    tt = np.arange(nT)
    CK = np.cos(np.outer(tt, Y))            # (nT, nY)
    SK = np.sin(np.outer(tt, Y))
    A = Mac @ CK + Mas @ SK                 # (nJ, nY)
    B = Mbc @ CK + Mbs @ SK

    CJ = np.cos(np.outer(X, uj))            # (nX, nJ)
    SJ = np.sin(np.outer(X, uj))
    acc = CJ @ A + SJ @ B
    return acc / n_sample * jw


def two_dim_cdf_twoaxis_sampled(X, Y, real, imag, d_diff, d_E,
                                beta_diff, beta_E, n_sample,
                                seed: Optional[int] = None,
                                return_draws: bool = False):
    """2D-ACDF with BOTH Fourier indices importance-sampled."""
    kE = max_mode(d_E)
    wk = np.concatenate([[0.5], coeff_F_abs(d_E, beta_E)])[: kE + 1]
    W = float(wk.sum())
    cj = np.concatenate([[0.25], coeff_F_abs(d_diff, beta_diff)])

    ss = np.random.SeedSequence(seed)
    rj, rt, rs = (np.random.default_rng(x) for x in ss.spawn(3))

    j_idx = rj.choice(cj.size, size=n_sample, p=cj / cj.sum())
    t_idx = rt.choice(kE + 1, size=n_sample, p=wk / W)
    s_idx = rs.integers(0, 2, size=n_sample)
    s_idx[t_idx == 0] = 0

    # 2 W for the t draw; a further 2 for the s draw when t >= 1.
    weight = np.where(t_idx == 0, 2.0 * W, 4.0 * W)

    Z = _assemble(X, Y, real, imag, d_diff, d_E, beta_diff, beta_E,
                  j_idx, t_idx, s_idx, weight, n_sample)
    if return_draws:
        return Z, (j_idx, t_idx, s_idx)
    return Z
