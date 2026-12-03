#!/usr/bin/env python3
# Copyright (c) 2026 Fujitsu Limited
# SPDX-License-Identifier: BSD-3-Clause-Clear
"""Generate the plot data of Fig. 6.

    python scripts/gen_fig06.py
"""
from __future__ import annotations

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
DATA = os.path.join(ROOT, "data")

import argparse

import numpy as np

import fourier
import hubbard
from fig05_fig06 import Config, fig6_scan


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(DATA, "fig06_plotdata.npz"))
    a = ap.parse_args()

    cfg = Config()
    assert hubbard.MU_FOLLOWS_U and hubbard.DROP_IDENTITY, "hubbard.MU_FOLLOWS_U and DROP_IDENTITY must be True"
    assert fourier.max_mode(10) == 21, "max_mode must be 2d+1"
    print(f"ACDF_BUDGET = {fourier.ACDF_BUDGET}")

    sc = fig6_scan(cfg)

    data = dict(
        delta=np.array([r["delta"] for r in sc["panels"]["h"]["rows"]], float),
        d_spe=int(sc["d_spe"]), F_spe=float(sc["F_spe"]),
        n_spe=int(sc["n_sample_spe"]), tau_spe=float(sc["tau_spe"]),
        lambda_H=float(sc["lambda_H"]), eta=float(sc["eta"]),
        epsilon=float(cfg.epsilon), U=float(cfg.U),
    )
    for panel in ("h", "u"):
        rows = sc["panels"][panel]["rows"]
        data[f"lam_{panel}"] = float(sc["panels"][panel]["lambda_deriv"])
        data[f"tau_{panel}"] = np.array([r["tau"] for r in rows], float)
        data[f"d_{panel}"] = np.array([r["d"] for r in rows], int)
        data[f"n_{panel}"] = np.array([r["n_sample"] for r in rows], int)
        data[f"dratio_{panel}"] = np.array([r["d_ratio"] for r in rows], float)
        data[f"nratio_{panel}"] = np.array([r["n_ratio"] for r in rows], float)

    np.savez_compressed(a.out, **data)
    print(f"saved: {a.out}")
    print(f"  lambda_H = {data['lambda_H']}   tau_SPE = {data['tau_spe']:.6f}   "
          f"d_SPE = {data['d_spe']}   N_SPE = {data['n_spe']} (2 runs combined)")
    for panel in ("h", "u"):
        print(f"  panel {panel}: ||dH/d{panel}||_1 = {data[f'lam_{panel}']:.4f}")
        print(f"    d ratio  : {data[f'dratio_{panel}'].min():.1f} "
              f"-- {data[f'dratio_{panel}'].max():.1f}")
        print(f"    N ratio  : {data[f'nratio_{panel}'].min():.2f} "
              f"-- {data[f'nratio_{panel}'].max():.2f}")


if __name__ == "__main__":
    main()
