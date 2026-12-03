# Copyright (c) 2026 Fujitsu Limited
# SPDX-License-Identifier: BSD-3-Clause-Clear
"""Data generation for Figs. 5 and 6."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

import numpy as np

import fourier
from hubbard import HubbardModel
import hubbard
from overlaps import coulomb_overlaps, hopping_overlaps, spe_overlaps
from trotter import TrotterSettings

__all__ = ["Config", "build_fig5_tables", "cost_table", "fig6_scan", "fig6_table"]


# ===========================================================================
# Settings
# ===========================================================================
@dataclass
class Config:
    n_site: int = 6
    n_electrons: int = 6
    hopping: float = 1.0
    U: float = 4.0                          # operating point of Fig. 5 and fixed values of Fig. 6
    epsilon: float = 1.0e-3

    #: same settings as Fig. 7
    tau: Dict[str, float] = field(default_factory=lambda: {"h": 4.0, "u": 32.0})
    delta: Dict[str, float] = field(default_factory=lambda: {"h": 0.02, "u": 0.02})
    #: precision used to set the truncation order (None means epsilon)
    epsilon_trunc: Dict[str, Optional[float]] = field(
        default_factory=lambda: {"h": None, "u": None})

    theta_threshold: float = 0.1
    inner_steps: int = 4
    n_shot: int = 1
    C: float = 32.0

    spe_inner_steps: int = 8

    sampled: bool = True
    seed: int = 20260201

    x_min: float = -math.pi / 2
    x_max: float = math.pi / 2
    x_points: int = 40001

    #: delta_lambda scanned in Fig. 6
    delta_scan: Tuple[float, ...] = (0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2)

    #: exclude the identity term from the L1 norm
    traceless_l1: bool = True

    def model(self, **shift) -> HubbardModel:
        m = HubbardModel(self.n_site, self.hopping, self.U, self.U / 2.0, 0.0)
        return m.shifted(**shift) if shift else m

    def eta(self) -> float:
        m = self.model()
        return float(m.initial_state_overlap(self.n_electrons))

    def spe_tau(self) -> float:
        """Time step of SPE."""
        h = self.model().pauli_hamiltonian()
        lam = h.l1_norm_traceless if self.traceless_l1 else h.l1_norm
        return (math.pi / 3.0) / lam

    def x_grid(self) -> np.ndarray:
        return np.linspace(self.x_min, self.x_max, self.x_points)


# ===========================================================================
# Helpers
# ===========================================================================
def _l1_derivative(cfg: Config, panel: str, probe: float = 1e-6) -> float:
    """Pauli L1 norm of dH/dlambda, obtained numerically from the coefficient differences."""
    a = cfg.model().pauli_hamiltonian()
    if panel == "h":
        b = cfg.model(delta_t=probe).pauli_hamiltonian()
    elif hubbard.MU_FOLLOWS_U:
        m = cfg.model()
        b = HubbardModel(m.n_site, m.t, m.U + probe, (m.U + probe) / 2.0,
                         m.h, m.periodic).pauli_hamiltonian()
    else:
        b = cfg.model(delta_U=probe).pauli_hamiltonian()
    ca = {(t.x_mask, t.z_mask, t.y_count): t.coeff for t in a.terms}
    cb = {(t.x_mask, t.z_mask, t.y_count): t.coeff for t in b.terms}
    keys = set(ca) | set(cb)
    if cfg.traceless_l1:
        keys = {k for k in keys if k[0] or k[1]}
    return float(sum(abs(cb.get(k, 0.0) - ca.get(k, 0.0)) for k in keys) / probe)


def _trunc(cfg: Config, tau: float, eps: float, eta: float):
    d, b = fourier.truncation_order_beta_opt_new(tau * eps, eta)
    return int(d), float(b)


def _F(d: int, beta: float) -> float:
    return float(2.0 * fourier.coeff_F_abs(d, beta).sum() + 0.5)


def _n_sample(cfg: Config, F: float, eta: float) -> int:
    return int(math.ceil(cfg.C * (F / eta) ** 2))


# ===========================================================================
# Fig. 5 -- overlap tables
# ===========================================================================
def _spec_fig5(cfg: Config) -> Dict[str, Dict]:
    """Return (tau, d, beta, F, N_sample) for each of the five series of Fig. 5."""
    eta = cfg.eta()
    out = {}
    for panel in ("h", "u"):
        tau = cfg.tau[panel]
        eps = cfg.epsilon_trunc[panel] or cfg.epsilon
        d, b = _trunc(cfg, tau, eps, eta)
        F = _F(d, b)
        out[f"ours_{panel}"] = dict(kind="ours", panel=panel, tau=tau, d=d, beta=b,
                                    F=F, n_sample=_n_sample(cfg, F, eta),
                                    eps_trunc=eps)
    tau_s = cfg.spe_tau()
    d, b = _trunc(cfg, tau_s, cfg.epsilon, eta)
    F = _F(d, b)
    for key, panel in (("spe_base", None), ("spe_h", "h"), ("spe_u", "u")):
        out[key] = dict(kind="spe", panel=panel, tau=tau_s, d=d, beta=b, F=F,
                        n_sample=_n_sample(cfg, F, eta), eps_trunc=cfg.epsilon)
    out["_eta"] = eta
    return out


def _build_one(key: str, spec: Dict, cfg: Config) -> Dict:
    t0 = time.perf_counter()
    set_seed = TrotterSettings(theta_threshold=cfg.theta_threshold,
                               inner_steps=cfg.inner_steps)
    set_spe = TrotterSettings(theta_threshold=float("inf"),
                              inner_steps=cfg.spe_inner_steps)
    if spec["kind"] == "ours":
        panel = spec["panel"]
        fn = hopping_overlaps if panel == "h" else coulomb_overlaps
        tbl = fn(cfg.model(), cfg.n_electrons, cfg.delta[panel], spec["tau"],
                 fourier.max_mode(spec["d"]), set_seed)
    else:
        shift = {} if spec["panel"] is None else (
            {"delta_t": cfg.delta["h"]} if spec["panel"] == "h"
            else {"delta_U": cfg.delta["u"]})
        tbl = spe_overlaps(cfg.model(**shift), cfg.n_electrons, spec["tau"],
                           fourier.max_mode(spec["d"]), set_spe, spe_rule=False)
    rec = dict(spec)
    rec.update(key=key, probs=np.ascontiguousarray(tbl.as_published()),
               trotter=tbl.settings, seconds=time.perf_counter() - t0)
    return rec


def build_fig5_tables(cfg: Config = Config(), n_jobs: int = 5,
                      verbose: int = 5) -> Dict[str, Dict]:
    """Build the overlap tables of the five series (two for the proposed method, three for SPE)."""
    from joblib import Parallel, delayed

    spec = _spec_fig5(cfg)
    eta = spec.pop("_eta")
    keys = list(spec)
    print(f"eta = {eta:.6f},  SPE tau = {cfg.spe_tau():.6f}")
    for k in keys:
        s = spec[k]
        print(f"  {k:10s} tau={s['tau']:8.5f}  d={s['d']:6d}  F={s['F']:.3f}  "
              f"N_sample={s['n_sample']:6d}")
    t0 = time.perf_counter()
    out = Parallel(n_jobs=n_jobs, verbose=verbose)(
        delayed(_build_one)(k, spec[k], cfg) for k in keys)
    print(f"done in {time.perf_counter() - t0:.0f}s")
    res = {r["key"]: r for r in out}
    res["_eta"] = eta
    return res


# ===========================================================================
# Fig. 5 -- cost table
# ===========================================================================
def cost_table(cfg: Config = Config()) -> str:
    """Cost comparison at the same precision."""
    spec = _spec_fig5(cfg)
    eta = spec.pop("_eta")
    rows = []
    for key in ("ours_h", "ours_u", "spe_base"):
        s = spec[key]
        f = fourier.coeff_F_abs(s["d"], s["beta"])
        k = np.arange(1, fourier.max_mode(s["d"]) + 1)
        Et = s["tau"] * float(f @ k) / float(f.sum())      # E[|J|] tau
        runs = 2 if s["kind"] == "spe" else 1
        rows.append((key, s["d"], s["F"], s["n_sample"] * runs, Et,
                     s["n_sample"] * runs * Et, s["tau"] * (2 * s["d"] + 1)))
    L = [f"same target precision eps = {cfg.epsilon:g},  U = {cfg.U:g},  "
         f"eta = {eta:.4f},  C = {cfg.C:g}",
         f"{'':10s}{'d':>7}{'F':>7}{'N_sample':>10}{'E[|J|]tau':>11}"
         f"{'total evol.':>13}{'T_max':>9}"]
    for r in rows:
        tag = "  x2 runs" if r[0] == "spe_base" else ""
        L.append(f"{r[0]:10s}{r[1]:7d}{r[2]:7.3f}{r[3]:10d}{r[4]:11.2f}"
                 f"{r[5]:13.3e}{r[6]:9.1f}{tag}")
    o_h, o_u, s = rows[0], rows[1], rows[2]
    L.append("")
    L.append(f"  dE_h : d {s[1]/o_h[1]:6.1f}x,  N_sample {s[3]/o_h[3]:5.2f}x,  "
             f"total evolution time {s[5]/o_h[5]:5.2f}x")
    L.append(f"  dE_U : d {s[1]/o_u[1]:6.1f}x,  N_sample {s[3]/o_u[3]:5.2f}x,  "
             f"total evolution time {s[5]/o_u[5]:5.2f}x")
    L.append(f"  T_max is common to both methods (Table I: O(1/eps))")
    return "\n".join(L)


# ===========================================================================
# Fig. 5 -- reconstruction
# ===========================================================================
def _sum_blocks(k: np.ndarray, x: np.ndarray, w_cos: np.ndarray,
                w_sin: np.ndarray, offset: float, block: int = 512) -> np.ndarray:
    """sum_k [w_cos_k cos(k x) + w_sin_k sin(k x)] + offset, evaluated in blocks of x."""
    out = np.empty_like(x, dtype=float)
    for a in range(0, x.size, block):
        xb = x[a:a + block]
        ang = np.outer(k, xb)
        out[a:a + block] = w_cos @ np.cos(ang) + w_sin @ np.sin(ang)
    return out + offset


def _udf(rec: Dict, x: np.ndarray, cfg: Config, rng=None) -> np.ndarray:
    d, beta, probs = rec["d"], rec["beta"], rec["probs"]
    f = fourier.coeff_F_abs(d, beta)
    d_max = fourier.max_mode(d)
    W = float(f.sum())
    if cfg.sampled and rng is not None:
        n = rec["n_sample"]
        k = rng.choice(d_max, size=n, p=f / W) + 1
        pr = np.clip(probs[k, 0], 0, 1)
        pi = np.clip(probs[k, 1], 0, 1)
        re = 2.0 * rng.binomial(cfg.n_shot, pr) / cfg.n_shot - 1.0
        im = 2.0 * rng.binomial(cfg.n_shot, pi) / cfg.n_shot - 1.0
        uniq, inv = np.unique(k, return_inverse=True)
        re_s = np.bincount(inv, weights=re, minlength=uniq.size) / n * W
        im_s = np.bincount(inv, weights=im, minlength=uniq.size) / n * W
        kk = uniq
    else:
        kk = np.arange(1, d_max + 1)
        re_s = f * (2.0 * probs[kk, 0] - 1.0)
        im_s = f * (2.0 * probs[kk, 1] - 1.0)
    return _sum_blocks(kk, x, 2.0 * kk * re_s, -2.0 * kk * im_s, 0.0)


def _acdf(rec: Dict, x: np.ndarray, cfg: Config, rng=None) -> np.ndarray:
    """ACDF estimator built from the same samples as the UDF."""
    d, beta, probs = rec["d"], rec["beta"], rec["probs"]
    f = fourier.coeff_F_abs(d, beta)
    d_max = fourier.max_mode(d)
    W = float(f.sum())
    if cfg.sampled and rng is not None:
        n = rec["n_sample"]
        k = rng.choice(d_max, size=n, p=f / W) + 1
        pr = np.clip(probs[k, 0], 0, 1)
        pi = np.clip(probs[k, 1], 0, 1)
        re = 2.0 * rng.binomial(cfg.n_shot, pr) / cfg.n_shot - 1.0
        im = 2.0 * rng.binomial(cfg.n_shot, pi) / cfg.n_shot - 1.0
        uniq, inv = np.unique(k, return_inverse=True)
        re_s = np.bincount(inv, weights=re, minlength=uniq.size) / n * W
        im_s = np.bincount(inv, weights=im, minlength=uniq.size) / n * W
        kk = uniq
    else:
        kk = np.arange(1, d_max + 1)
        re_s = f * (2.0 * probs[kk, 0] - 1.0)
        im_s = f * (2.0 * probs[kk, 1] - 1.0)
    return _sum_blocks(kk, x, 2.0 * im_s, 2.0 * re_s, 0.5)


# ===========================================================================
# Fig. 6 -- delta_lambda scan (analytic, no circuit simulation)
# ===========================================================================
def fig6_scan(cfg: Config = Config()) -> Dict:
    """Dependence of d and N_sample on delta_lambda (SPE does not depend on delta_lambda)."""
    eta = cfg.eta()
    _h = cfg.model().pauli_hamiltonian()
    lamH = _h.l1_norm_traceless if cfg.traceless_l1 else _h.l1_norm
    tau_s = (math.pi / 3.0) / lamH
    d_s, b_s = _trunc(cfg, tau_s, cfg.epsilon, eta)
    F_s = _F(d_s, b_s)
    N_s = _n_sample(cfg, F_s, eta) * 2

    out = dict(eta=eta, lambda_H=lamH, tau_spe=tau_s, d_spe=d_s, F_spe=F_s,
               n_sample_spe=N_s, panels={})
    for panel in ("h", "u"):
        lam_d = _l1_derivative(cfg, panel)
        rows = []
        for dl in cfg.delta_scan:
            tau = (math.pi / 3.0) / (lam_d * dl)        # tau ||dH/dlambda|| dlambda <= pi/3
            d, b = _trunc(cfg, tau, cfg.epsilon, eta)
            F = _F(d, b)
            n = _n_sample(cfg, F, eta)
            rows.append(dict(delta=dl, tau=tau, d=d, beta=b, F=F, n_sample=n,
                             d_ratio=d_s / d, n_ratio=N_s / n))
        out["panels"][panel] = dict(lambda_deriv=lam_d, rows=rows)
    return out


def fig6_table(scan: Dict, cfg: Config = Config()) -> str:
    L = [f"U = {cfg.U:g},  eps = {cfg.epsilon:g},  eta = {scan['eta']:.4f},  "
         f"C = {cfg.C:g}",
         f"SPE: Lambda_H = {scan['lambda_H']:.3f}, tau = {scan['tau_spe']:.5f}, "
         f"d = {scan['d_spe']}, F = {scan['F_spe']:.3f}, "
         f"N_sample = {scan['n_sample_spe']} (2 runs)", ""]
    for panel in ("h", "u"):
        p = scan["panels"][panel]
        L.append(f"--- panel {panel}:  ||dH/dlambda||_1 = {p['lambda_deriv']:.3f} ---")
        L.append(f"{'delta':>9}{'tau':>10}{'d':>7}{'F':>7}{'N_sample':>10}"
                 f"{'d ratio':>10}{'N ratio':>9}")
        for r in p["rows"]:
            L.append(f"{r['delta']:9.3f}{r['tau']:10.3f}{r['d']:7d}{r['F']:7.3f}"
                     f"{r['n_sample']:10d}{r['d_ratio']:10.1f}{r['n_ratio']:9.2f}")
        L.append("")
    return "\n".join(L)


# ===========================================================================
