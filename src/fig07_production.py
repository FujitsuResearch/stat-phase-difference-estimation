# Copyright (c) 2026 Fujitsu Limited
# SPDX-License-Identifier: BSD-3-Clause-Clear
"""Data generation for Fig. 7."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

import fourier
from hubbard import HubbardModel
from overlaps import coulomb_overlaps, hopping_overlaps
from trotter import TrotterSettings

__all__ = ["Config", "build_tables", "run_production", "summary_table", "exact_curves"]


# ===========================================================================
# Settings
# ===========================================================================
@dataclass
class Config:
    n_site: int = 6
    n_electrons: int = 6
    hopping: float = 1.0
    epsilon: float = 1.0e-3

    u_values: Tuple[float, ...] = (0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0)
    panels: Tuple[str, ...] = ("h", "u")
    tau: Dict[str, float] = field(default_factory=lambda: {"h": 4.0, "u": 32.0})
    delta: Dict[str, float] = field(default_factory=lambda: {"h": 0.02, "u": 0.02})

    epsilon_trunc: Dict[str, Optional[float]] = field(
        default_factory=lambda: {"h": None, "u": None})

    theta_threshold: float = 0.1
    inner_steps: int = 4                    # effective step 0.1/4 = 0.025

    n_shot: int = 1                         # one shot per Hadamard test
    C: float = 32.0                         # N_sample = C (F/eta)^2
    n_realization: int = 2000               # number of independent realizations used for the error bars
    chunk: int = 50                         # realizations per task in phase 2

    n_realization_scan: int = 500

    x_min: float = -math.pi / 2
    x_max: float = math.pi / 2
    x_points: int = 40001                   # resolution 2.0e-5 at tau = 4

    seed0: int = 20260101

    def trotter(self) -> TrotterSettings:
        return TrotterSettings(theta_threshold=self.theta_threshold,
                               inner_steps=self.inner_steps)

    def x_grid(self) -> np.ndarray:
        return np.linspace(self.x_min, self.x_max, self.x_points)

    def resolution(self, panel: str) -> float:
        return (self.x_max - self.x_min) / (self.x_points - 1) / self.tau[panel]

    def effective_step(self) -> float:
        return self.theta_threshold / self.inner_steps

    def sigma_predicted(self) -> float:
        """Predicted standard deviation of Delta E."""
        return self.epsilon * math.sqrt(2.0 / self.C)


# ===========================================================================
# Helpers
# ===========================================================================
def _model(U: float, cfg: Config) -> HubbardModel:
    return HubbardModel(cfg.n_site, cfg.hopping, U, U / 2.0, 0.0)


def _weights_and_exact(U: float, panel: str, cfg: Config):
    """Return (eta, dominance, exact difference)."""
    m = _model(U, cfg)
    sec = m.sector_indices(cfg.n_electrons)
    w, v = np.linalg.eigh(m.sparse_hamiltonian(cfg.n_electrons).toarray())
    p = np.abs(v.conj().T @ m.free_ground_state(cfg.n_electrons)[sec]) ** 2
    shifted = (m.shifted(delta_t=cfg.delta[panel]) if panel == "h"
               else m.shifted(delta_U=cfg.delta[panel]))
    w2, _ = np.linalg.eigh(shifted.sparse_hamiltonian(cfg.n_electrons).toarray())
    return float(p[0]), float(p[0] / p[1:].max()), float(w2[0] - w[0])


# ===========================================================================
# Phase 1: overlap tables
# ===========================================================================
def _build_one(U: float, panel: str, cfg: Config) -> Dict:
    t0 = time.perf_counter()
    tau, delta = cfg.tau[panel], cfg.delta[panel]
    m = _model(U, cfg)
    eta, dominance, exact = _weights_and_exact(U, panel, cfg)

    eps_trunc = cfg.epsilon_trunc.get(panel) or cfg.epsilon
    d, beta = fourier.truncation_order_beta_opt_new(tau * eps_trunc, eta)
    d, beta = int(d), float(beta)

    fn = hopping_overlaps if panel == "h" else coulomb_overlaps
    depth = fourier.max_mode(d)
    table = fn(m, cfg.n_electrons, delta, tau, depth, cfg.trotter())
    probs = np.ascontiguousarray(table.as_published())          # (d+1, 2)

    f_abs = fourier.coeff_F_abs(d, beta)
    weight_sum = float(f_abs.sum())
    F_total = 2.0 * weight_sum + 0.5

    # noiseless estimate
    x = cfg.x_grid()
    k = np.arange(1, depth + 1)
    re = f_abs * (2.0 * probs[k, 0] - 1.0)
    im = f_abs * (2.0 * probs[k, 1] - 1.0)
    ang = np.outer(k, x)
    udf = (k * re) @ np.cos(ang) - (k * im) @ np.sin(ang)
    est_noiseless = float(-x[int(np.argmax(udf))] / tau)

    return dict(U=U, panel=panel, tau=tau, delta=delta, eta=eta,
                dominance=dominance, d=d, beta=beta, f_abs=f_abs,
                weight_sum=weight_sum, F_total=F_total, probs=probs,
                exact=exact, est_noiseless=est_noiseless,
                systematic=est_noiseless - exact,
                eps_trunc=eps_trunc,
                trotter=table.settings, build_seconds=time.perf_counter() - t0)


def build_tables(cfg: Config = Config(), n_jobs: int = -1,
                 verbose: int = 5) -> Dict[Tuple[float, str], Dict]:
    """Phase 1: overlap tables and (d, beta, eta) for each (U, panel)."""
    from joblib import Parallel, delayed

    tasks = [(U, p) for U in cfg.u_values for p in cfg.panels]
    print(f"Phase 1: {len(tasks)} overlap tables, n_jobs={n_jobs}")
    t0 = time.perf_counter()
    out = Parallel(n_jobs=n_jobs, verbose=verbose)(
        delayed(_build_one)(U, p, cfg) for U, p in tasks)
    print(f"  done in {time.perf_counter() - t0:.0f}s")
    return {(r["U"], r["panel"]): r for r in out}


# ===========================================================================
# Phase 2: sampling
# ===========================================================================
def _estimate_chunk(payload: Dict, C: float, n_real: int, seed: int,
                    cfg: Config) -> np.ndarray:
    """Run one chunk of independent realizations and return the estimates."""
    d_max = fourier.max_mode(payload["d"])
    f_abs = payload["f_abs"]
    W = payload["weight_sum"]
    probs = payload["probs"]
    tau = payload["tau"]
    n_sample = int(math.ceil(C * (payload["F_total"] / payload["eta"]) ** 2))
    x = cfg.x_grid()
    rng = np.random.default_rng(seed)
    p = f_abs / W

    out = np.empty(n_real)
    for i in range(n_real):
        k = rng.choice(d_max, size=n_sample, p=p) + 1
        pr = np.clip(probs[k, 0], 0.0, 1.0)
        pi = np.clip(probs[k, 1], 0.0, 1.0)
        if cfg.n_shot > 0:
            re = 2.0 * rng.binomial(cfg.n_shot, pr) / cfg.n_shot - 1.0
            im = 2.0 * rng.binomial(cfg.n_shot, pi) / cfg.n_shot - 1.0
        else:
            re, im = 2.0 * pr - 1.0, 2.0 * pi - 1.0
        uniq, inv = np.unique(k, return_inverse=True)
        re_s = np.bincount(inv, weights=re, minlength=uniq.size)
        im_s = np.bincount(inv, weights=im, minlength=uniq.size)
        ang = np.outer(uniq, x)
        udf = (2.0 * (uniq * re_s) @ np.cos(ang)
               - 2.0 * (uniq * im_s) @ np.sin(ang)) / n_sample * W
        out[i] = -x[int(np.argmax(udf))] / tau        # argmax over the whole grid
    return out


def _collect(tables, cfg, C, n_real, n_jobs, verbose, tag):
    from joblib import Parallel, delayed

    jobs, index = [], []
    for key, payload in tables.items():
        n_chunk = max(1, math.ceil(n_real / cfg.chunk))
        per = math.ceil(n_real / n_chunk)
        for c in range(n_chunk):
            m = min(per, n_real - c * per)
            if m <= 0:
                continue
            seed = (cfg.seed0 + int(1000 * key[0]) * 7919
                    + (0 if key[1] == "h" else 104729)
                    + int(C) * 1299709 + c * 15485863)
            jobs.append(delayed(_estimate_chunk)(payload, C, m, seed, cfg))
            index.append(key)
    print(f"Phase 2 [{tag}]: {len(jobs)} chunks, n_jobs={n_jobs}")
    t0 = time.perf_counter()
    chunks = Parallel(n_jobs=n_jobs, verbose=verbose)(jobs)
    print(f"  done in {time.perf_counter() - t0:.0f}s")

    acc: Dict[Tuple[float, str], List[np.ndarray]] = {}
    for key, arr in zip(index, chunks):
        acc.setdefault(key, []).append(arr)
    return {k: np.concatenate(v) for k, v in acc.items()}


def run_production(tables, cfg: Config = Config(), n_jobs: int = -1,
                   verbose: int = 5) -> List[Dict]:
    """Phase 2: n_realization realizations with C = cfg.C."""
    vals = _collect(tables, cfg, cfg.C, cfg.n_realization, n_jobs, verbose,
                    f"C={cfg.C:g}")
    out = []
    for key, payload in tables.items():
        v = vals[key]
        exact = payload["exact"]
        rec = {k: payload[k] for k in
               ("U", "panel", "tau", "delta", "eta", "dominance", "d", "beta",
                "F_total", "exact", "est_noiseless", "systematic", "trotter")}
        rec.update(
            C=cfg.C,
            n_sample=int(math.ceil(cfg.C * (payload["F_total"] / payload["eta"]) ** 2)),
            n_realization=len(v),
            mean=float(v.mean()), std=float(v.std(ddof=1)),
            sem=float(v.std(ddof=1) / math.sqrt(len(v))),
            bias=float(v.mean() - exact),
            rmse=float(np.sqrt(((v - exact) ** 2).mean())),
            frac_within_eps=float(np.mean(np.abs(v - exact) < cfg.epsilon)),
            q16=float(np.quantile(v, 0.16)), q84=float(np.quantile(v, 0.84)),
            resolution=cfg.resolution(payload["panel"]),
            values=v)
        out.append(rec)
    out.sort(key=lambda r: (r["panel"], r["U"]))
    return out


# ===========================================================================
# Output
# ===========================================================================
def summary_table(res: Sequence[Dict], cfg: Config = Config()) -> str:
    L = [f"eps = {cfg.epsilon:g},  C = {cfg.C:g},  N_shot = {cfg.n_shot},  "
         f"inner_steps = {cfg.inner_steps} (effective step {cfg.effective_step():g}),  "
         f"N_realization = {cfg.n_realization}",
         f"predicted sigma_dE = eps sqrt(2/C) = {cfg.sigma_predicted():.2e}", ""]
    for panel in cfg.panels:
        rows = [r for r in res if r["panel"] == panel]
        L.append(f"--- panel {panel}  (tau = {cfg.tau[panel]:g}, "
                 f"delta = {cfg.delta[panel]:g}, "
                 f"grid resolution = {cfg.resolution(panel):.2e}) ---")
        L.append(f"{'U':>5}{'eta':>8}{'p0/pmax':>9}{'d':>5}{'F':>7}{'N_s':>7}"
                 f"{'exact':>12}{'mean':>12}{'bias':>11}{'std':>11}"
                 f"{'system.':>11}{'within':>8}")
        for r in rows:
            L.append(f"{r['U']:5.2f}{r['eta']:8.4f}{r['dominance']:9.2f}{r['d']:5d}"
                     f"{r['F_total']:7.3f}{r['n_sample']:7d}{r['exact']:+12.6f}"
                     f"{r['mean']:+12.6f}{r['bias']:+11.2e}{r['std']:11.2e}"
                     f"{r['systematic']:+11.2e}{r['frac_within_eps']:8.1%}")
        L.append("")
    return "\n".join(L)


def exact_curves(cfg: Config = Config(), n_grid: int = 200):
    """Exact curves for the dashed lines: Delta E and the physical quantity obtained from it (Hellmann-Feynman)."""
    u = np.linspace(0.05, max(cfg.u_values), n_grid)
    out = {}
    for panel in cfg.panels:
        dE = np.array([_weights_and_exact(float(x), panel, cfg)[2] for x in u])
        out[panel] = dict(U=u, dE=dE, derivative=dE / cfg.delta[panel])
    out["h"]["physical"] = cfg.hopping * out["h"]["derivative"]
    out["u"]["physical"] = out["u"]["derivative"]
    return out
