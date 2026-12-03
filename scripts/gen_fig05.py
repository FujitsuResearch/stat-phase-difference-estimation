#!/usr/bin/env python3
# Copyright (c) 2026 Fujitsu Limited
# SPDX-License-Identifier: BSD-3-Clause-Clear
"""Generate the plot data of Fig. 5.

    python scripts/gen_fig05.py --n-jobs 5
"""
from __future__ import annotations

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
DATA = os.path.join(ROOT, "data")

import argparse
import time

import numpy as np

import fourier
import hubbard
from fig05_fig06 import Config, build_fig5_tables, _acdf, _udf, _spec_fig5

# --- plotting grids -------------------------------------------------------
X_MAIN = np.linspace(-1.5, 1.5, 8001)          # main panels
N_INSET = 4001                                 # number of inset points
ZOOM = {"h": 3.0, "u": 3.0}                    # inset half-width / |tau_spe * dE|

SAMPLED = False

SERIES = ("ours_h", "ours_u", "spe_base", "spe_h", "spe_u")

WIN_HALF = 5.0e-4
WIN_PTS_PER_WIDTH = 30   # points per peak width pi/(2d+1)
Q_MIN = 1.0e-4           # minimum weight of a level that gets a window


def refined_grid(cfg, d_spe: int) -> np.ndarray:
    """Add fine windows around each level of the three SPE series (H, H+dh, H+dU) to X_MAIN."""
    tau_spe = cfg.spe_tau()
    dx = np.pi / (2 * d_spe + 1) / WIN_PTS_PER_WIDTH
    m0 = cfg.model()
    sec = m0.sector_indices(cfg.n_electrons)
    psi = m0.free_ground_state(cfg.n_electrons)[sec]
    centers = []
    for model in (m0, cfg.model(delta_t=cfg.delta["h"]), cfg.model(delta_U=cfg.delta["u"])):
        w, v = np.linalg.eigh(model.sparse_hamiltonian(cfg.n_electrons).toarray())
        q = np.abs(v.conj().T @ psi) ** 2
        centers.extend(tau_spe * w[q > Q_MIN])
    win = np.arange(-WIN_HALF, WIN_HALF + dx / 2, dx)
    pts = [X_MAIN] + [c + win for c in centers if X_MAIN[0] <= c <= X_MAIN[-1]]
    return np.unique(np.concatenate(pts))


def save_tables(path: str, tables: dict) -> None:
    """Save the overlap tables G(j tau); later runs can reuse them with --tables."""
    arrs = {f"{k}_probs": tables[k]["probs"] for k in SERIES}
    meta = {k: {kk: tables[k][kk] for kk in ("tau", "d", "beta", "F", "n_sample", "kind", "panel")
                if kk in tables[k]} for k in SERIES}
    np.savez_compressed(path, meta=np.array(repr(meta)), **arrs)


def load_tables(path: str, spec: dict) -> dict:
    """Load saved tables and check that they are deep enough for the current (d, beta) (j <= 2d+1)."""
    z = np.load(path, allow_pickle=False)
    out = {}
    for k in SERIES:
        probs = z[f"{k}_probs"]
        rec = dict(spec[k]); rec.update(key=k, probs=probs)
        need = fourier.max_mode(int(rec["d"]))
        assert probs.shape[0] > need, f"{k}: table depth {probs.shape[0]-1} < required 2d+1 = {need}"
        out[k] = rec
    return out
ROWS = (("acdf", _acdf), ("udf", _udf))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-jobs", type=int, default=5)
    ap.add_argument("--out", default=os.path.join(DATA, "fig05_plotdata.npz"))
    ap.add_argument("--tables", default=None,
                    help="use saved overlap tables (fig05_tables.npz) and skip the circuit simulation")
    ap.add_argument("--save-tables", default=os.path.join(DATA, "fig05_tables.npz"))
    a = ap.parse_args()

    cfg = Config()
    cfg.sampled = SAMPLED

    assert hubbard.MU_FOLLOWS_U and hubbard.DROP_IDENTITY, "hubbard.MU_FOLLOWS_U and DROP_IDENTITY must be True"
    assert fourier.max_mode(10) == 21, "max_mode must be 2d+1"
    print(f"ACDF_BUDGET = {fourier.ACDF_BUDGET}")

    spec = _spec_fig5(cfg)
    eta = spec.pop("_eta")

    # --- exact values ------------------------------------------------------
    e0, _ = cfg.model().ground_state(cfg.n_electrons)
    exact = {}
    for panel in ("h", "u"):
        sh = (cfg.model(delta_t=cfg.delta["h"]) if panel == "h"
              else cfg.model(delta_U=cfg.delta["u"]))
        e1, _ = sh.ground_state(cfg.n_electrons)
        exact[panel] = e1 - e0

    # --- overlap tables ----------------------------------------------------
    if a.tables:
        tables = load_tables(a.tables, spec)
    else:
        tables = build_fig5_tables(cfg, n_jobs=a.n_jobs)
        tables.pop("_eta", None)
        if a.save_tables:
            save_tables(a.save_tables, tables)
            print(f"saved tables: {a.save_tables}")
    x_main = refined_grid(cfg, int(tables["spe_base"]["d"]))
    print(f"main grid: {x_main.size} points")

    # --- inset grids -------------------------------------------------------
    tau_spe = cfg.spe_tau()
    x_ins = {}
    for panel in ("h", "u"):
        c = tau_spe * e0                                  # rise positions of SPE
        w = ZOOM[panel] * abs(tau_spe * exact[panel])
        x_ins[panel] = np.linspace(c - w, c + w, N_INSET)

    # --- all curves --------------------------------------------------------
    out = {}
    t0 = time.perf_counter()
    for row, fn in ROWS:
        for key in SERIES:
            rec = tables[key]
            rng = np.random.default_rng(cfg.seed + hash(key) % 1000) if SAMPLED else None
            out[f"{row}_main_{key}"] = fn(rec, x_main, cfg, rng)
            for panel in ("h", "u"):
                rng2 = (np.random.default_rng(cfg.seed + hash(key) % 1000)
                        if SAMPLED else None)
                out[f"{row}_ins{panel}_{key}"] = fn(rec, x_ins[panel], cfg, rng2)
            print(f"  {row:4s} {key:10s} done  [{time.perf_counter()-t0:.0f}s]",
                  flush=True)

    # --- scalars -----------------------------------------------------------
    meta = dict(eta=eta, e0=e0, tau_spe=tau_spe, sampled=SAMPLED,
                epsilon=cfg.epsilon, C=cfg.C, n_shot=cfg.n_shot,
                lambda_H=cfg.model().pauli_hamiltonian().l1_norm_traceless,
                zoom=ZOOM)
    for key in SERIES:
        r = tables[key]
        meta[f"{key}_tau"] = r["tau"]
        meta[f"{key}_d"] = int(r["d"])
        meta[f"{key}_F"] = float(r["F"])
        meta[f"{key}_nsample"] = int(r["n_sample"])
        meta[f"{key}_Tmax"] = (2 * int(r["d"]) + 1) * r["tau"]
    for panel in ("h", "u"):
        meta[f"exact_{panel}"] = exact[panel]
        meta[f"tau_{panel}"] = cfg.tau[panel]
        meta[f"delta_{panel}"] = cfg.delta[panel]

    np.savez_compressed(a.out, x_main=x_main,
                        x_ins_h=x_ins["h"], x_ins_u=x_ins["u"],
                        meta=np.array(repr(meta)), **out)
    print(f"\nsaved: {a.out}")
    print(f"  eta = {eta:.6f}   tau_SPE = {tau_spe:.6f}   E0 = {e0:.6f}")
    for key in SERIES:
        print(f"  {key:10s} tau={meta[f'{key}_tau']:9.6f}  d={meta[f'{key}_d']:6d}  "
              f"F={meta[f'{key}_F']:.4f}  N={meta[f'{key}_nsample']:5d}  "
              f"T_max={meta[f'{key}_Tmax']:8.1f}")
    for panel in ("h", "u"):
        print(f"  exact dE_{panel} = {exact[panel]:+.8f}   "
              f"tau*dE = {cfg.tau[panel]*exact[panel]:+.6f}")


if __name__ == "__main__":
    main()
