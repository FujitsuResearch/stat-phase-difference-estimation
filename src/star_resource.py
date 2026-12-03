# Copyright (c) 2026 Fujitsu Limited
# SPDX-License-Identifier: BSD-3-Clause-Clear
"""Resource estimation for the 2D Fermi-Hubbard model on the STAR architecture (Sec. V)."""
from __future__ import annotations
import math
import numpy as np
from scipy.optimize import minimize_scalar

from truncation import fourier_coeffs, TruncationTable
from smm_params import alpha_rus, c_smm, MODES

TRUNC = TruncationTable()

# --- physical and algorithmic parameters -------------------------------------
EPS_TARGET = 1.0e-2
F_BIAS     = 0.10       # fraction of eps allocated to the finite-difference bias
DELTA_GAP  = 1.29       # representative gap (1D Lieb-Wu charge gap at U = 4, h = 1)

SHOTS_PER_SAMPLE = 2    # real part + imaginary part (fixed)
C_SAMPLE   = 32.0

TROTTER_W = {6: 4.2e3, 8: 7.5e3, 10: 1.2e4}   # W of Kivlichan et al., Quantum 4, 296 (2020), Table 6

D_ANC = 21
N_ANC_PATCH = 10
TAU_GRID = (0.06, 0.125, 0.25, 0.5, 1, 2, 3, 4, 6, 8, 12, 16, 24, 32)


def shift_and_budget(n: int, eps: float = EPS_TARGET, f: float = F_BIAS,
                     gap: float = DELTA_GAP):
    """Return (delta_U, budget for eps_alg + eps_Trotter, eps_g)."""
    var = n * n / 4.0
    dU = math.sqrt(f * eps * gap / var)
    return dU, (1.0 - f) * eps, eps / dU


def tau_max(n: int, dU: float) -> float:
    """tau * ||dH/dU|| * dU <= pi/3 with ||dH/dU|| = N_size^2/4 (all terms commute)."""
    return (math.pi / 3.0) / ((n * n / 4.0) * dU)


def lattice_params(n: int, h: float = 1.0, U: float = 4.0):
    """Return (Lambda, W, N_patch, N_sites)."""
    Ns = n * n
    N_sys = 2 * Ns + 1
    N_patch = 2 * N_sys + math.ceil(np.sqrt(8.0 * N_sys)) + 11   # +1 of the fast block layout and 10 patches for state preparation
    return (4.0 * h + U / 4.0) * Ns, TROTTER_W[n], N_patch, Ns


def gate_table(Ns: int, tau_trot: float, dU: float, ours: bool):
    """Return [(count, angle)] per Trotter step."""
    if ours:
        return [(16 * Ns, 0.25 * tau_trot),        # hopping alpha
                (2 * Ns, 0.50 * tau_trot),         # interaction alpha
                (2 * Ns, dU * tau_trot / 16.0)]    # interaction beta
    return [(32 * Ns, 0.125 * tau_trot),           # SPE: controlled rotation = 2 x half-angle rotation
            (4 * Ns, 0.25 * tau_trot)]


def _code_distance(clocks: float, N_patch: int, p_ph: float) -> int:
    """Smallest code distance for which the logical Clifford error stays below 1% (Sec. V A)."""
    d = 1
    while d < 400:
        d += 2
        p_L = 0.1 * (100.0 * p_ph) ** ((d + 1.0) / 2.0)
        if p_L < 0.01 / (d * clocks * N_patch):
            return d
    return d


def evaluate(n, tau, p_ph, mode, eta, *, ours=True, dU=None, eps_tot=None,
             mitig_exponent=4.0, percircuit=False):
    """Run time and resources for a given (lattice, tau, p_ph, prescription)."""
    if dU is None or eps_tot is None:
        dU, eps_tot, _ = shift_and_budget(n)
    lam, W, N_patch, Ns = lattice_params(n)
    runs = 1 if ours else 2

    def pack(ratio):
        e_alg = ratio * eps_tot
        e_trot = (1.0 - ratio) * eps_tot
        K, beta = TRUNC(tau * e_alg, eta)
        tau_trot = np.sqrt(e_trot / W)
        gt = gate_table(Ns, tau_trot, dU, ours)
        C_step = sum(cnt * c_smm(th, p_ph, mode) for cnt, th in gt)        # clocks/step
        A_step = sum(cnt * alpha_rus(th, p_ph, mode) * th for cnt, th in gt)
        # the longest circuit has the largest Fourier mode n = 2K+1
        d_max = _code_distance(C_step * (2 * K + 1) * tau / tau_trot, N_patch, p_ph)
        return e_alg, e_trot, K, beta, tau_trot, C_step, A_step, d_max

    def breakdown(ratio):
        e_alg, e_trot, K, beta, tt, C_step, A_step, d_max = pack(ratio)
        nn, f = fourier_coeffs(K, beta)        # same rule for both methods
        # S contains +-n and n = 0: both signs are counted in the normalization and the sum
        norm = 2.0 * f.sum() + 0.5
        clocks = C_step * (nn * tau) / tt                     # total number of clocks for each mode
        gam = np.exp(mitig_exponent * A_step * (nn * tau) / tt * p_ph)
        if percircuit:
            dc = np.array([_code_distance(c, N_patch, p_ph) for c in clocks], float)
        else:
            dc = np.full_like(clocks, float(d_max))
        t_per_sample = 2.0 * (f * dc * clocks * gam).sum() / norm   # [micro sec]
        return e_alg, e_trot, K, beta, tt, C_step, A_step, d_max, t_per_sample, dc, norm

    def total_hours(ratio):
        *_, t_per_sample, _, norm = breakdown(ratio)
        if not np.isfinite(t_per_sample):
            return 1e30
        n_sample = C_SAMPLE * (norm / eta) ** 2
        return runs * SHOTS_PER_SAMPLE * t_per_sample * n_sample / 1e6 / 3600.0

    res = minimize_scalar(total_hours, bounds=(0.05, 0.95), method="bounded")
    e_alg, e_trot, K, beta, tt, C_step, A_step, d_max, t_ps, dc, norm = breakdown(res.x)
    return dict(lattice=n, ours=ours, mode=mode, tau=tau, d=K, beta=beta, dU=dU,
                eps_alg=e_alg, eps_trotter=e_trot, tau_trotter=tt,
                theta_hop=gate_table(Ns, tt, dU, ours)[0][1],
                theta_int=gate_table(Ns, tt, dU, ours)[1][1],
                theta_beta=gate_table(Ns, tt, dU, ours)[2][1] if ours else None,
                d_code=d_max, d_code_min=int(dc.min()),
                n_phys=2 * N_patch * d_max ** 2,
                F_sum=norm, n_sample=C_SAMPLE * (norm / eta) ** 2,
                T_max=(2 * K + 1) * tau, LTp=lam * (2 * K + 1) * tau * p_ph,
                days=res.fun / 24.0)


def best(n, p_ph, eta, *, ours=True, **kw):
    """Optimize over tau and the prescription."""
    dU, eps_tot, eps_g = shift_and_budget(n)
    if ours:
        taus = [t for t in TAU_GRID if t <= tau_max(n, dU)]
    else:
        taus = [(math.pi / 3) / lattice_params(n)[0]]      # SPE: tau ||H|| <= pi/3
    out = None
    for mode in MODES:
        for tau in taus:
            r = evaluate(n, float(tau), p_ph, mode, eta, ours=ours,
                         dU=dU, eps_tot=eps_tot, **kw)
            if out is None or r["days"] < out["days"]:
                out = r
    out["eps_g"] = eps_g
    return out
