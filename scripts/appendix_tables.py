#!/usr/bin/env python3
# Copyright (c) 2026 Fujitsu Limited
# SPDX-License-Identifier: BSD-3-Clause-Clear
"""Print the T_shot column of Table II and the tables of Appendix E."""
from __future__ import annotations

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
DATA = os.path.join(ROOT, "data")

import argparse

import numpy as np

import star_resource as sr
from run_table import collect
from smm_params import alpha_rus, c_smm
from truncation import fourier_coeffs


def details(r: dict, eta: float) -> dict:
    n, p, ours, tau, K = r["n"], r["p"], r["ours"], r["tau"], r["d"]
    beta, tt, dU, mode = r["beta"], r["tau_trotter"], r["dU"], r["mode"]
    lam, _W, _Np, Ns = sr.lattice_params(n)
    gt = sr.gate_table(Ns, tt, dU, ours)
    C_step = sum(c * c_smm(th, p, mode) for c, th in gt)
    A_step = sum(c * alpha_rus(th, p, mode) * th for c, th in gt)
    N_rot = sum(c for c, _ in gt)
    T_max = (2 * K + 1) * tau
    nn, f = fourier_coeffs(K, beta)
    F = 2.0 * f.sum() + 0.5
    runs = 1 if ours else 2
    N_circ = 2 * r["n_sample"] * runs
    mean_j = 2.0 * float((f * nn).sum()) / F            # <|j|> averaged over all of S (including j = 0)
    gam = np.exp(sr_mitig_exponent() * A_step * (nn * tau) / tt * p)
    return dict(
        T_shot=r["d_code"] * C_step * T_max / tt / 1e6,
        eps_alg=r["eps_alg"], eps_T=r["eps_trotter"], tau_T=tt,
        theta=lam * tt / N_rot, N_rot=N_rot, T_max=T_max, G_max=N_rot * T_max / tt,
        F=F, N_sample=r["n_sample"], N_circ=N_circ,
        T_evo=N_circ * mean_j * tau, G_total=N_circ * N_rot * mean_j * tau / tt,
        gamma2=float((f * nn * gam).sum() / (f * nn).sum()))


def sr_mitig_exponent() -> float:
    """Default of star_resource.evaluate (gamma^2 = e^{4P})."""
    import inspect
    return float(inspect.signature(sr.evaluate).parameters["mitig_exponent"].default)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eta", type=float, default=0.90)
    ap.add_argument("--budget", type=float, default=5e5)
    a = ap.parse_args()
    rows = collect(a.eta, a.budget)
    rows.sort(key=lambda r: (-r["p"], r["n"], r["meth"] != "Ours"))
    D = [(r, details(r, a.eta)) for r in rows]

    print(f"Table II, T_shot column  (eta = {a.eta})")
    for r, x in D:
        print(f"  p={r['p']:.0e} {r['n']:>2}x{r['n']:<2} {r['meth']:6s} T_shot = {x['T_shot']:.1e} s")

    print("\ntab:app-circuit")
    print(f"  {'p':>6} {'lattice':>7} {'meth':6} {'eps_alg':>8} {'eps_Trot':>8} {'tau_Trot':>8} "
          f"{'theta_L':>8} {'N_rot':>6} {'T_max':>6} {'G_max':>9}")
    for r, x in D:
        print(f"  {r['p']:6.0e} {r['n']:>3}x{r['n']:<3} {r['meth']:6s} {x['eps_alg']:8.1e} {x['eps_T']:8.1e} "
              f"{x['tau_T']:8.1e} {x['theta']:8.1e} {x['N_rot']:6d} {x['T_max']:6.0f} {x['G_max']:9.2e}")

    print("\ntab:app-sampling")
    print(f"  {'p':>6} {'lattice':>7} {'meth':6} {'F':>5} {'N_sample':>8} {'N_circ':>7} "
          f"{'T_evo':>9} {'G_total':>9} {'gamma^2':>9}")
    for r, x in D:
        g = f"{x['gamma2']:.3g}" if x["gamma2"] < 1e3 else f"{x['gamma2']:.2e}"
        print(f"  {r['p']:6.0e} {r['n']:>3}x{r['n']:<3} {r['meth']:6s} {x['F']:5.2f} {x['N_sample']:8.0f} "
              f"{x['N_circ']:7.0f} {x['T_evo']:9.2e} {x['G_total']:9.2e} {g:>9}")


if __name__ == "__main__":
    main()
