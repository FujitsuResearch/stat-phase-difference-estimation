#!/usr/bin/env python3
# Copyright (c) 2026 Fujitsu Limited
# SPDX-License-Identifier: BSD-3-Clause-Clear
"""Generate the plot data of Fig. 7.

    python scripts/gen_fig07.py --n-jobs 8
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
from fig07_production import (Config, build_tables, run_production,
                              exact_curves, summary_table)

N_GRID_EXACT = 121          # number of U points of the dashed curves


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-jobs", type=int, default=-1)
    ap.add_argument("--out", default=os.path.join(DATA, "fig07_plotdata.npz"))
    a = ap.parse_args()

    cfg = Config()
    assert hubbard.MU_FOLLOWS_U and hubbard.DROP_IDENTITY, "hubbard.MU_FOLLOWS_U and DROP_IDENTITY must be True"
    assert fourier.max_mode(10) == 21, "max_mode must be 2d+1"
    print(f"ACDF_BUDGET = {fourier.ACDF_BUDGET}   C = {cfg.C}")
    # Fig. 7 uses the same truncation delta = tau*eps as Fig. 5
    assert all(v is None for v in cfg.epsilon_trunc.values()), \
        "epsilon_trunc must be None (= epsilon)"

    t0 = time.perf_counter()
    tables = build_tables(cfg, n_jobs=a.n_jobs)
    print(f"Phase 1 done in {time.perf_counter()-t0:.0f}s", flush=True)

    t0 = time.perf_counter()
    res = run_production(tables, cfg, n_jobs=a.n_jobs)
    print(f"Phase 2 done in {time.perf_counter()-t0:.0f}s", flush=True)

    print()
    print(summary_table(res, cfg))

    t0 = time.perf_counter()
    curves = exact_curves(cfg, n_grid=N_GRID_EXACT)
    print(f"exact curves done in {time.perf_counter()-t0:.0f}s", flush=True)

    data = dict(epsilon=float(cfg.epsilon), C=float(cfg.C),
                n_shot=int(cfg.n_shot), n_realization=int(cfg.n_realization),
                sigma_predicted=float(cfg.sigma_predicted()),
                effective_step=float(cfg.effective_step()),
                hopping=float(cfg.hopping))
    for panel in cfg.panels:
        rs = [r for r in res if r["panel"] == panel]
        rs.sort(key=lambda r: r["U"])
        conv = cfg.hopping / cfg.delta[panel] if panel == "h" else 1.0 / cfg.delta[panel]
        data[f"U_{panel}"] = np.array([r["U"] for r in rs], float)
        data[f"tau_{panel}"] = float(rs[0]["tau"])
        data[f"delta_{panel}"] = float(cfg.delta[panel])
        data[f"conv_{panel}"] = float(conv)          # conversion factor from Delta E to the physical quantity
        for k in ("exact", "mean", "std", "systematic", "bias",
                  "frac_within_eps", "eta", "dominance", "d", "F_total",
                  "n_sample", "est_noiseless"):
            data[f"{k}_{panel}"] = np.array([r[k] for r in rs], float)
        # physical quantity (vertical axis of Fig. 7)
        data[f"y_exact_{panel}"] = data[f"exact_{panel}"] * conv
        data[f"y_mean_{panel}"] = data[f"mean_{panel}"] * conv
        data[f"y_err_{panel}"] = data[f"std_{panel}"] * abs(conv)
        # dashed curves
        data[f"curve_U_{panel}"] = curves[panel]["U"]
        data[f"curve_y_{panel}"] = curves[panel]["physical"]

    np.savez_compressed(a.out, **data)
    print(f"\nsaved: {a.out}")
    smax = max(abs(data[f"systematic_{p}"]).max() for p in cfg.panels)
    stds = np.concatenate([data[f"std_{p}"] for p in cfg.panels])
    frac = np.concatenate([data[f"frac_within_eps_{p}"] for p in cfg.panels])
    print(f"  max |systematic|            = {smax:.3e}")
    print(f"  std range                   = {stds.min():.2e} -- {stds.max():.2e}")
    print(f"  mean std / predicted        = {stds.mean()/cfg.sigma_predicted():.3f}")
    print(f"  min frac within epsilon     = {frac.min():.1%}")


if __name__ == "__main__":
    main()
