# Copyright (c) 2026 Fujitsu Limited
# SPDX-License-Identifier: BSD-3-Clause-Clear
"""Fourier-series approximation of the Heaviside function and truncation order (Appendix C)."""
from __future__ import annotations

import math
import os
import json
from typing import Optional, Tuple

import numpy as np
from scipy.optimize import minimize
from scipy.special import ive, lambertw

__all__ = [
    "ACDF_BUDGET", "ASYMPTOTIC_BETA",
    "max_mode", "coeff_F", "coeff_F_abs", "fourier_sum",
    "chebyshev_degree", "beta_heaviside", "truncation_order_beta",
    "TruncationTable",
]

ACDF_BUDGET = 0.5

ASYMPTOTIC_BETA = 1.0e6


# ---------------------------------------------------------------------------
# Fourier coefficients
# ---------------------------------------------------------------------------
def max_mode(d: int) -> int:
    """Largest Fourier mode 2d+1 (the largest element of S) for truncation order d."""
    return 2 * d + 1


def coeff_F(n: int, d: int, beta: float) -> complex:
    """Coefficient F_n of Appendix C (scalar version, for checks)."""
    if n == 0:
        return 0.5
    if n % 2 == 0 or n > 2 * d + 1:
        return 0.0
    if n == 2 * d + 1:
        result = ive(d, beta) / (2 * d + 1)          # the last coefficient contains I_d only
    else:
        j = (n - 1) // 2
        result = (ive(j, beta) + ive(j + 1, beta)) / (2 * j + 1)
    return result * complex(0.0, -1.0) * np.sqrt(beta / (2 * np.pi))


def coeff_F_abs(d: int, beta: float,
                asymptotic: Optional[bool] = None) -> np.ndarray:
    """Return |F_k| for k = 1, ..., 2d+1 (zero for even k)."""
    if asymptotic is None:
        asymptotic = beta > ASYMPTOTIC_BETA

    k = np.arange(1, 2 * d + 2)
    out = np.zeros(k.size, dtype=float)
    odd = (k % 2 == 1)
    scale = float(np.sqrt(beta / (2.0 * np.pi)))

    inner = odd & (k != 2 * d + 1)
    j = (k[inner] - 1) // 2
    if asymptotic:
        # sqrt(2 pi beta) e^{-beta} I_j(beta) -> exp(-j^2 / 2beta)
        out[inner] = np.exp(-j.astype(float) ** 2 / (2.0 * beta)) / (2 * j + 1) / np.pi
    else:
        out[inner] = np.abs((ive(j, beta) + ive(j + 1, beta)) / (2 * j + 1)) * scale

    edge = odd & (k == 2 * d + 1)
    if edge.any():
        if asymptotic:
            out[edge] = math.exp(-d ** 2 / (2.0 * beta)) / (2 * d + 1) / (2.0 * np.pi)
        else:
            out[edge] = abs(ive(d, beta) / (2 * d + 1)) * scale
    return out


def fourier_sum(d: int, beta: float, asymptotic: Optional[bool] = None) -> float:
    """Rescaling factor F = sum_{j in S} |F_j| = 2 sum_k |F_k| + 1/2."""
    return 2.0 * float(coeff_F_abs(d, beta, asymptotic).sum()) + 0.5


# ---------------------------------------------------------------------------
# Truncation order and steepness
# ---------------------------------------------------------------------------
def chebyshev_degree(beta: float, e1: float, e2: float) -> float:
    """Lemma 5 of Wan et al.: d >= sqrt(t * w_{eps_1})."""
    w = lambertw(8.0 / (np.pi * e1 ** 2))
    if e2 < 1.0 / np.sqrt(2.0 * np.pi * w):
        eps = e2 * np.sqrt(2.0 * np.pi * w)
        t = (np.log(1.0 / eps) - beta) / lambertw(
            (1.0 / math.e) * ((1.0 / beta) * np.log(1.0 / eps) - 1.0))
    else:
        t = beta
    return np.sqrt(t * w).real


def beta_heaviside(delta: float, e3: float) -> float:
    """Condition on beta in Theorem 3 of Wan et al."""
    b = 1.0 / (4.0 * np.sin(delta) ** 2) * lambertw(2.0 / (np.pi * e3 ** 2))
    return max(b.real, 1.0)


def truncation_order_beta(delta: float, eta: float) -> Tuple[int, float]:
    """Return (d, beta) for delta = tau * eps and the initial-state fidelity eta."""
    def obj(x):
        if min(x) <= 1e-8 or max(x) >= 0.999:
            return 1e9
        with np.errstate(divide="ignore", invalid="ignore"):
            v = chebyshev_degree(beta_heaviside(delta, x[2]), x[0], x[1])
        return 1e9 if not np.isfinite(v) else v

    cons = ({"type": "ineq", "fun": lambda x: ACDF_BUDGET * eta - sum(x)},
            {"type": "ineq", "fun": lambda x: x[0]},
            {"type": "ineq", "fun": lambda x: x[1]},
            {"type": "ineq", "fun": lambda x: x[2]})
    with np.errstate(divide="ignore", invalid="ignore"):
        r = minimize(obj, x0=[ACDF_BUDGET * eta / 3.0] * 3,
                     constraints=cons, method="COBYLA",
                     options={"rhobeg": 0.1 * ACDF_BUDGET * eta, "tol": 1e-12,
                              "maxiter": 20000})
        beta = beta_heaviside(delta, r.x[2])
    return max(math.ceil(r.fun), 2), float(beta)


DEFAULT_CACHE = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                              os.pardir, "data", "truncation_cache.json"))


class TruncationTable:
    """Log-grid cache of ``truncation_order_beta``."""

    _VERSION = 3

    def __init__(self, etas=(0.80, 0.90, 0.95), n: int = 45,
                 path: str = DEFAULT_CACHE):
        self.path = path
        if os.path.exists(path):
            try:
                with open(path) as fh:
                    blob = json.load(fh)
            except (OSError, ValueError):
                blob = None
            if (isinstance(blob, dict)
                    and blob.get("version") == self._VERSION
                    and blob.get("budget") == ACDF_BUDGET
                    and {float(e) for e in blob.get("tables", {})} >= set(etas)):
                self.tab = {float(e): {k: np.array(v, float) for k, v in t.items()}
                            for e, t in blob["tables"].items()}
                return
            print(f"[acdf_core] {path} does not match ACDF_BUDGET={ACDF_BUDGET}; "
                  f"rebuilding the cache")

        self.tab = {}
        ds = np.logspace(-6, np.log10(0.5), n)
        for eta in etas:
            K, B = [], []
            for d in ds:
                k, b = truncation_order_beta(float(d), eta)
                K.append(k)
                B.append(b)
            self.tab[eta] = dict(ds=ds, K=np.array(K, float), B=np.array(B, float))
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w") as fh:
            json.dump({"version": self._VERSION, "budget": ACDF_BUDGET,
                       "tables": {repr(float(e)): {k: np.asarray(v, float).tolist()
                                                   for k, v in t.items()}
                                  for e, t in self.tab.items()}}, fh)

    def __call__(self, delta: float, eta: float) -> Tuple[int, float]:
        T = self.tab[min(self.tab, key=lambda e: abs(e - eta))]
        lg = np.log10(np.clip(delta, 1e-6, 0.5))
        d = math.ceil(np.exp(np.interp(lg, np.log10(T["ds"]), np.log(T["K"]))))
        b = float(np.exp(np.interp(lg, np.log10(T["ds"]), np.log(T["B"]))))
        return max(d, 2), b
