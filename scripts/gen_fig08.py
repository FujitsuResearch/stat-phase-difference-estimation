#!/usr/bin/env python3
# Copyright (c) 2026 Fujitsu Limited
# SPDX-License-Identifier: BSD-3-Clause-Clear
"""Generate the plot data of Fig. 8.

    python scripts/gen_fig08.py --n-jobs 8
"""
from __future__ import annotations

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
DATA = os.path.join(ROOT, "data")

import argparse
import math
import time

import numpy as np
from joblib import Parallel, delayed

import fourier
import hubbard
from hubbard import HubbardModel
from trotter import TrotterSettings, build_propagator

# --- settings of Fig. 8 ---------------------------------------------------
N_SITE, N_ELECTRON = 6, 6
T_HOP, U, DELTA_H = 1.0, 10.0, 0.02
TAU_DIFF = 4.0
EPS_DIFF, EPS_E = 1.0e-3, 0.5
SETTINGS = TrotterSettings(theta_threshold=0.1, inner_steps=4)   # same as Figs. 5-7
N_SHOT = 0                       # infinite-shot limit
C_SAMPLE = 32.0                  # N_sample = C (F_diff F_E / eta)^2 (joint estimation)
SEED = 20260531

X_RANGE = (-0.5, 1.5, 0.004)      # tau_diff * Delta E axis (displayed with reversed sign)
Y_RANGE = (-1.2, 0.8, 0.004)      # tau_E * E axis


def _chunk_k(mat0, B, C0s, k0, k1):
    C = np.ascontiguousarray(C0s[:, k0:k1])
    n_j = B.shape[1]
    block = np.empty((n_j, k1 - k0), dtype=np.complex128)
    for j in range(n_j):
        block[j, :] = B[:, j].conj() @ C
        if j < n_j - 1:
            C = mat0 @ C
    return block


def joint_overlaps_parallel(model, n_electrons, delta_t, tau_diff, tau_E,
                            depth_diff, depth_E, settings, n_jobs=4,
                            chunks_per_job=1, verbose=5):
    psi = model.free_ground_state(n_electrons)
    sector = model.sector_indices(n_electrons)

    t0 = time.perf_counter()
    prop_0 = build_propagator(model, n_electrons, tau_diff, settings, sector)
    prop_1 = build_propagator(model.shifted(delta_t=delta_t), n_electrons,
                              tau_diff, settings, sector)
    prop_E = build_propagator(model, n_electrons, tau_E, settings, sector)
    print(f"  propagators built in {time.perf_counter()-t0:.1f} s", flush=True)

    psi_sec = prop_0.project(psi)

    B = np.empty((psi_sec.size, depth_diff + 1), dtype=np.complex128)
    B[:, 0] = psi_sec
    for j in range(1, depth_diff + 1):
        B[:, j] = prop_1.matrix @ B[:, j - 1]

    C0 = {}
    for s, V in enumerate((prop_E.matrix, prop_E.matrix.conj().T)):
        M = np.empty((psi_sec.size, depth_E + 1), dtype=np.complex128)
        M[:, 0] = psi_sec
        for k in range(1, depth_E + 1):
            M[:, k] = V @ M[:, k - 1]
        C0[s] = M

    n_chunks = max(1, n_jobs * chunks_per_job)
    edges = np.linspace(0, depth_E + 1, n_chunks + 1).astype(int)
    tasks = [(s, int(x), int(y))
             for s in (0, 1) for x, y in zip(edges[:-1], edges[1:]) if y > x]

    t0 = time.perf_counter()
    res = Parallel(n_jobs=n_jobs, verbose=verbose)(
        delayed(_chunk_k)(prop_0.matrix, B, C0[s], x, y) for s, x, y in tasks)
    print(f"  scan done in {time.perf_counter()-t0:.1f} s", flush=True)

    out = np.empty((2, depth_diff + 1, depth_E + 1), dtype=np.complex128)
    for (s, x, y), block in zip(tasks, res):
        out[s, :, x:y] = block
    return out


from fig08_twoaxis import two_dim_cdf_twoaxis_sampled


# ---------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-jobs", type=int, default=4)
    ap.add_argument("--out", default=os.path.join(DATA, "fig08_plotdata.npz"))
    ap.add_argument("--save-table", default=os.path.join(DATA, "fig08_joint_table.npz"),
                    help="also save the overlap table (for resampling)")
    ap.add_argument("--load-table", default=None,
                    help="load a saved overlap table (skip joint_overlaps)")
    a = ap.parse_args()

    assert hubbard.MU_FOLLOWS_U and hubbard.DROP_IDENTITY, "hubbard.MU_FOLLOWS_U and DROP_IDENTITY must be True"
    assert fourier.max_mode(10) == 21, "max_mode must be 2d+1"
    print(f"ACDF_BUDGET = {fourier.ACDF_BUDGET}   C_SAMPLE = {C_SAMPLE}")

    model = HubbardModel(N_SITE, T_HOP, U, U / 2.0, 0.0)
    lam_H = model.pauli_hamiltonian().l1_norm_traceless          # 27.0
    tau_E = (math.pi / 3.0) / lam_H                              # 0.0387851
    eta = model.initial_state_overlap(N_ELECTRON)

    d_diff, beta_diff = fourier.truncation_order_beta_opt_new(TAU_DIFF * EPS_DIFF, eta)
    d_E, beta_E = fourier.truncation_order_beta_opt_new(tau_E * EPS_E, eta)
    d_diff, d_E = int(d_diff), int(d_E)
    depth_diff, depth_E = fourier.max_mode(d_diff), fourier.max_mode(d_E)

    F_diff = 2.0 * fourier.coeff_F_abs(d_diff, beta_diff).sum() + 0.5
    F_E = 2.0 * fourier.coeff_F_abs(d_E, beta_E).sum() + 0.5
    n_sample = int(math.ceil(C_SAMPLE * (F_diff * F_E / eta) ** 2))

    print(f"Lambda_H = {lam_H}   tau_E = {tau_E:.7f}   eta = {eta:.9f}")
    print(f"d_diff = {d_diff}  beta_diff = {beta_diff:.6e}  depth = {depth_diff}")
    print(f"d_E    = {d_E}   beta_E    = {beta_E:.6e}  depth = {depth_E}")
    print(f"F_diff = {F_diff:.4f}  F_E = {F_E:.4f}  ->  N_sample = {n_sample}")
    print(f"grid = 2 x {depth_diff+1} x {depth_E+1} "
          f"= {2*(depth_diff+1)*(depth_E+1):,}", flush=True)

    if a.load_table:
        ov = np.load(a.load_table)["overlaps"]
        print(f"  table loaded: {a.load_table}  shape={ov.shape}", flush=True)
    else:
        ov = joint_overlaps_parallel(model, N_ELECTRON, DELTA_H, TAU_DIFF, tau_E,
                                     depth_diff, depth_E, SETTINGS, n_jobs=a.n_jobs)

    # --- sanity checks ------------------------------------------------------
    assert ov.shape == (2, depth_diff + 1, depth_E + 1)
    assert abs(ov[0, 0, 0] - 1.0) < 1e-9, "overlap at j = k = 0 is not 1"
    assert not np.allclose(ov[0, 0, :3], 1.0, atol=1e-6), \
        "<psi|V^k|psi> equals 1 (energy-axis evolution applied to the wrong side)"
    assert np.abs(ov).max() <= 1.0 + 1e-9, "unitarity violated"
    print(f"  ov[0,0,:5] = {np.round(ov[0,0,:5], 4)}")

    if a.save_table and not a.load_table:
        np.savez_compressed(a.save_table, overlaps=ov)
        print(f"  table saved: {a.save_table}")

    # --- 2D-ACDF ------------------------------------------------------------
    real, imag = ov.real.copy(), ov.imag.copy()
    jj = np.arange(ov.shape[1])[None, :, None]
    kk = np.arange(ov.shape[2])[None, None, :]
    zero = np.broadcast_to((jj == 0) & (kk == 0), ov.shape)
    even = np.broadcast_to(((kk != 0) & (kk % 2 == 0)) |
                           ((jj != 0) & (jj % 2 == 0)), ov.shape)
    real[even & ~zero] = 0.0
    imag[even & ~zero] = 0.0
    real[zero], imag[zero] = 1.0, 0.0

    X = np.arange(*X_RANGE)
    Y = np.arange(*Y_RANGE)
    t0 = time.perf_counter()
    Z = two_dim_cdf_twoaxis_sampled(X, Y, real, imag, d_diff, d_E,
                                    beta_diff, beta_E, n_sample, seed=SEED)
    n_circ = 2 * n_sample
    print(f"2D-ACDF ({Z.shape}) "
          f"in {time.perf_counter()-t0:.2f} s   n_circuits = {n_circ:,}", flush=True)

    # --- guide lines and exact values ---------------------------------------
    e0, _ = model.ground_state(N_ELECTRON)
    dE_h = model.energy_shift(N_ELECTRON, delta_t=DELTA_H)
    guide_x, guide_y = -TAU_DIFF * dE_h, tau_E * e0

    idx = model.sector_indices(N_ELECTRON)
    w0, v0 = np.linalg.eigh(model.sparse_hamiltonian(N_ELECTRON).toarray())
    w1, _ = np.linalg.eigh(
        model.shifted(delta_t=DELTA_H).sparse_hamiltonian(N_ELECTRON).toarray())
    q = np.abs(v0.conj().T @ model.free_ground_state(N_ELECTRON)[idx]) ** 2
    top = np.argsort(q)[::-1][:4]
    lev_x = -TAU_DIFF * (w1[top] - w0[top])
    lev_y = tau_E * w0[top]

    np.savez_compressed(
        a.out, X=X, Y=Y, Z=Z, guide_x=guide_x, guide_y=guide_y,
        lev_k=top, lev_q=q[top], lev_x=lev_x, lev_y=lev_y,
        lev_E=w0[top], lev_dE=w1[top] - w0[top],
        U=U, delta_h=DELTA_H, tau_diff=TAU_DIFF, tau_E=tau_E,
        eps_diff=EPS_DIFF, eps_E=EPS_E, eta=eta, lambda_H=lam_H,
        d_diff=d_diff, beta_diff=beta_diff, d_E=d_E, beta_E=beta_E,
        depth_diff=depth_diff, depth_E=depth_E,
        F_diff=F_diff, F_E=F_E, n_sample=n_sample, n_shot=N_SHOT, seed=SEED,
        n_circuits=n_circ,
        peak_width_diff=np.pi / depth_diff, peak_width_E=np.pi / depth_E)

    print(f"\nsaved: {a.out}")
    print(f"  guide = ({guide_x:+.6f}, {guide_y:+.6f})")
    print(f"{'k':>5}{'q':>9}{'E':>12}{'dE_h':>11}{'x=-tau dE':>12}{'y=tau_E E':>12}")
    for i, k in enumerate(top):
        print(f"{k:5d}{q[k]:9.4f}{w0[k]:12.5f}{w1[k]-w0[k]:11.5f}"
              f"{lev_x[i]:12.5f}{lev_y[i]:12.5f}")
    sep_x = abs(lev_x[0] - lev_x[1])
    sep_y = abs(lev_y[0] - lev_y[1])
    print(f"  separation/width: difference axis {sep_x/(np.pi/depth_diff):.1f}, "
          f"energy axis {sep_y/(np.pi/depth_E):.1f}")


if __name__ == "__main__":
    main()
