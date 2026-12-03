#!/usr/bin/env python3
# Copyright (c) 2026 Fujitsu Limited
# SPDX-License-Identifier: BSD-3-Clause-Clear
"""Print Table II."""
from __future__ import annotations

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
DATA = os.path.join(ROOT, "data")
import argparse
from star_resource import (best, shift_and_budget, tau_max, EPS_TARGET, F_BIAS,
                      DELTA_GAP, SHOTS_PER_SAMPLE, TROTTER_W)

Q_BUDGET = 5e5          # physical-qubit budget (single cryostat)
P_LIST = (1e-3, 5e-4, 1e-4)
LATTICES = (6, 8, 10)
MODE_LABEL = {"acc": "A", "spd": "S"}
DMRG_SEC = {6: 2.2e5, 8: 1.5e9, 10: 7.1e9}   # Yoshioka et al., U/t = 4, target accuracy 0.01, single CPU


def print_setup():
    print(f"target precision on Delta E : eps       = {EPS_TARGET:.1e}")
    print(f"finite-difference bias      : f * eps   = {F_BIAS * EPS_TARGET:.1e}  (f = {F_BIAS})")
    print(f"budget for eps_alg+eps_Trot : (1-f)*eps = {(1 - F_BIAS) * EPS_TARGET:.1e}")
    print(f"charge gap                  : {DELTA_GAP}")
    print(f"shots per sampled mode      : {SHOTS_PER_SAMPLE}  (real + imaginary, "
              f"Lin-Tong estimator)")
    print()
    print(f"{'lattice':>8}{'Var':>7}{'delta_U':>11}{'bias(dE)':>11}{'eps_g':>9}{'tau_max':>9}{'W_FS':>10}")
    for n in LATTICES:
        dU, rest, eps_g = shift_and_budget(n)
        var = n * n / 4.0
        print(f"{n:6d}x{n:<1d}{var:7.1f}{dU:11.3e}{(var / DELTA_GAP) * dU ** 2:11.2e}"
              f"{eps_g:9.3f}{tau_max(n, dU):9.2f}{TROTTER_W[n]:10.1e}")


def collect(eta, budget):
    rows = []
    for p in P_LIST:
        for n in LATTICES:
            o = best(n, p, eta, ours=True)
            s = best(n, p, eta, ours=False)
            for r, meth in ((o, "Ours"), (s, "2-SPE")):
                k = int(budget // r["n_phys"])        # 0 if the budget is exceeded (dagger in Table II)
                par = r["days"] / k if k else float("nan")
                rows.append(dict(p=p, n=n, meth=meth, k=k,
                                 par=par, ratio=s["days"] / o["days"], **r))
    return rows


def fmt_sci(x, digits=1):
    from math import floor, log10
    if x == 0:
        return "0"
    e = floor(log10(abs(x)))
    m = x / 10 ** e
    return f"${m:.{digits}f}\\times10^{{{e}}}$"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eta", type=float, default=0.90)
    ap.add_argument("--budget", type=float, default=Q_BUDGET)
    ap.add_argument("--latex", action="store_true")
    ap.add_argument("--setup", action="store_true")
    a = ap.parse_args()

    if a.setup:
        print_setup()
        return

    rows = collect(a.eta, a.budget)

    if a.latex:
        for p in P_LIST:
            print(f"\\hline\n\\multicolumn{{11}}{{c}}{{$p_{{\\rm phys}}={fmt_sci(p,0)[1:-1]}$}}\\\\\n\\hline")
            for r in [r for r in rows if r["p"] == p]:
                lat = f"${r['n']}\\times{r['n']}$" if r["meth"] == "Ours" else ""
                tau = f"${r['tau']:g}$" if r["tau"] >= 0.1 else fmt_sci(r["tau"])
                k_cell = f"${r['k']}$$^{{\\dagger}}$" if r["k"] == 0 else f"${r['k']}$"
                par_cell = "---" if r["k"] == 0 else f"${r['par']:.3g}$"
                print(f"{lat:14s} & {r['meth']:6s} & {MODE_LABEL[r['mode']]} & {tau} & ${r['d']}$ & "
                      f"{fmt_sci(r['eps_alg'])} & ${r['d_code']}$ & {fmt_sci(r['n_phys'])} & "
                      f"{k_cell} & ${r['days']:.3g}$ & {par_cell} \\\\")
        return

    print_setup()
    print()
    hdr = (f"{'p_ph':>8}{'lattice':>9}{'method':>8}{'pre':>4}{'tau':>8}{'d':>7}"
           f"{'eps_alg':>10}{'F':>7}{'Nsample':>9}{'T_max':>8}"
           f"{'d_code':>7}{'N_phys':>10}{'k*':>4}{'T_total':>11}{'T/k*':>10}{'ratio':>7}")
    print(f"eta = {a.eta},  Q_budget = {a.budget:.0e}")
    print(hdr)
    print("-" * len(hdr))
    for i, r in enumerate(rows):
        rat = f"{r['ratio']:7.1f}" if r["meth"] == "Ours" else " " * 7
        lat = f"{r['n']}x{r['n']}"
        par_txt = f"{r['par']:10.4g}" if r["k"] else f"{'---':>10}"
        print(f"{r['p']:8.0e}{lat:>9}{r['meth']:>8}{MODE_LABEL[r['mode']]:>4}"
              f"{r['tau']:8.4g}{r['d']:7d}{r['eps_alg']:10.2e}{r['F_sum']:7.2f}"
              f"{r['n_sample']:9.1f}{r['T_max']:8.1f}{r['d_code']:7d}{r['n_phys']:10d}"
              f"{r['k']:4d}{r['days']:11.4g}{par_txt}{rat}")
        if i % 6 == 5:
            print()

    print("Comparison with DMRG (single processor each), p_phys = 5e-4:")
    for n in LATTICES:
        d = DMRG_SEC[n] / 86400.0
        o = [r for r in rows if r["p"] == 5e-4 and r["n"] == n and r["meth"] == "Ours"][0]
        s = [r for r in rows if r["p"] == 5e-4 and r["n"] == n and r["meth"] == "2-SPE"][0]
        print(f"  {n}x{n}: DMRG {d:9.1f} d | Ours {o['days']:8.1f} d (x{d/o['days']:6.1f})"
              f" | 2-SPE {s['days']:9.1f} d (x{d/s['days']:5.2f})"
              f" | Ours vs GPU-accelerated DMRG: x{d/10/o['days']:5.2f}")


if __name__ == "__main__":
    main()
