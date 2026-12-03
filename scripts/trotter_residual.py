#!/usr/bin/env python3
# Copyright (c) 2026 Fujitsu Limited
# SPDX-License-Identifier: BSD-3-Clause-Clear
"""Trotter errors of the numerical demonstrations (Sec. IV B)."""
from __future__ import annotations

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
DATA = os.path.join(ROOT, "data")

import numpy as np

from fig07_production import Config
from hubbard import HubbardModel
from trotter import TrotterSettings, build_propagator


def ground_shift(model: HubbardModel, n_electrons: int, settings: TrotterSettings) -> float:
    """Difference between the ground-state energy of one Trotterized segment and the exact value."""
    seg = settings.theta_threshold
    prop = build_propagator(model, n_electrons, seg, settings)
    w, v = np.linalg.eig(prop.matrix)
    h = model.sparse_hamiltonian(n_electrons).toarray()
    e, u = np.linalg.eigh(h)
    g = u[:, 0]
    k = int(np.argmax(np.abs(v.conj().T @ g)))         # eigenvector closest to the exact ground state
    e_eff = -np.angle(w[k]) / seg
    period = 2.0 * np.pi / seg
    e_eff = e[0] + ((e_eff - e[0] + period / 2.0) % period - period / 2.0)  # align the branch
    return float(e_eff - e[0])


def main() -> None:
    cfg = Config()
    settings = cfg.trotter()
    print(f"settings: theta_threshold={settings.theta_threshold}, inner_steps={settings.inner_steps}")
    print(f"{'U':>5} {'panel':>5} {'dE0(lam)':>12} {'dE0(lam+dlam)':>14} {'diff shift':>12}")
    worst_single, worst_diff = 0.0, 0.0
    for U in cfg.u_values:
        m = HubbardModel(cfg.n_site, cfg.hopping, U, U / 2.0, 0.0)
        s0 = ground_shift(m, cfg.n_electrons, settings)
        for panel in cfg.panels:
            sh = (m.shifted(delta_t=cfg.delta[panel]) if panel == "h"
                  else m.shifted(delta_U=cfg.delta[panel]))
            s1 = ground_shift(sh, cfg.n_electrons, settings)
            print(f"{U:5.1f} {panel:>5} {s0:+12.3e} {s1:+14.3e} {s1 - s0:+12.3e}")
            worst_single = max(worst_single, abs(s0), abs(s1))
            worst_diff = max(worst_diff, abs(s1 - s0))
    print(f"\nmax |shift of a single eigenvalue| = {worst_single:.2e}")
    print(f"max |shift of the difference|      = {worst_diff:.2e}  (eps = {cfg.epsilon:g})")


if __name__ == "__main__":
    main()
