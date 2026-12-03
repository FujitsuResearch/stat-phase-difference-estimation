# Copyright (c) 2026 Fujitsu Limited
# SPDX-License-Identifier: BSD-3-Clause-Clear
"""Hadamard-test overlaps G(j tau)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from hubbard import HubbardModel
from trotter import SectorPropagator, TrotterSettings, build_propagator

__all__ = ["OverlapTable", "spe_overlaps", "hopping_overlaps",
           "coulomb_overlaps", "joint_overlaps"]


@dataclass
class OverlapTable:
    """``G(j tau)`` and the corresponding Hadamard-test probabilities."""

    depths: np.ndarray          #: j = 0 .. d
    overlaps: np.ndarray        #: complex G(j tau)
    settings: str = ""

    @property
    def prob_real(self) -> np.ndarray:
        return 0.5 * (1.0 + self.overlaps.real)

    @property
    def prob_imag(self) -> np.ndarray:
        return 0.5 * (1.0 + self.overlaps.imag)

    def as_published(self) -> np.ndarray:
        """``(depth+1, 2)`` array of ``[prob_real, prob_imag]``."""
        out = np.stack([self.prob_real, self.prob_imag], axis=1)
        out[0] = (1.0, 0.0)
        even = (self.depths % 2 == 0) & (self.depths != 0)
        out[even] = (0.0, 0.0)
        return out


def _march(psi: np.ndarray, prop_a: SectorPropagator,
           prop_b: SectorPropagator, depth: int) -> np.ndarray:
    """``<W_b^j psi | W_a^j psi>`` for ``j = 0 .. depth``."""
    a = prop_a.project(psi)
    b = prop_b.project(psi)
    out = np.empty(depth + 1, dtype=np.complex128)
    out[0] = np.vdot(b, a)
    for j in range(1, depth + 1):
        a = prop_a.step(a)
        b = prop_b.step(b)
        out[j] = np.vdot(b, a)
    return out


# ---------------------------------------------------------------------------
def spe_overlaps(model: HubbardModel, n_electrons: int, tau: float, depth: int,
                 settings: TrotterSettings = TrotterSettings(),
                 spe_rule: bool = True) -> OverlapTable:
    """Statistical phase estimation: ``G(j tau) = <psi_0| e^{-i H j tau} |psi_0>``."""
    if spe_rule:
        import math

        settings = TrotterSettings(theta_threshold=float("inf"),
                                   inner_steps=max(1, math.ceil(100 * tau)))
    psi = model.free_ground_state(n_electrons)
    prop = build_propagator(model, n_electrons, tau, settings)
    identity = SectorPropagator(np.eye(prop.dim, dtype=np.complex128),
                                prop.sector, prop.settings)
    return OverlapTable(np.arange(depth + 1), _march(psi, prop, identity, depth),
                        prop.settings.describe())


def hopping_overlaps(model: HubbardModel, n_electrons: int, delta_t: float,
                     tau: float, depth: int,
                     settings: TrotterSettings = TrotterSettings()) -> OverlapTable:
    """``G(j tau) = <psi_0| e^{i H(t+dt) j tau} e^{-i H(t) j tau} |psi_0>``."""
    psi = model.free_ground_state(n_electrons)
    sector = model.sector_indices(n_electrons)
    prop_0 = build_propagator(model, n_electrons, tau, settings, sector)
    prop_1 = build_propagator(model.shifted(delta_t=delta_t), n_electrons, tau,
                              settings, sector)
    return OverlapTable(np.arange(depth + 1), _march(psi, prop_0, prop_1, depth),
                        prop_0.settings.describe())


def coulomb_overlaps(model: HubbardModel, n_electrons: int, delta_U: float,
                     tau: float, depth: int,
                     settings: TrotterSettings = TrotterSettings()) -> OverlapTable:
    """``G(j tau) = <psi_0| e^{i H(U+dU) j tau} e^{-i H(U) j tau} |psi_0>``."""
    psi = model.free_ground_state(n_electrons)
    sector = model.sector_indices(n_electrons)
    prop_0 = build_propagator(model, n_electrons, tau, settings, sector)
    prop_1 = build_propagator(model.shifted(delta_U=delta_U), n_electrons, tau,
                              settings, sector)
    return OverlapTable(np.arange(depth + 1), _march(psi, prop_0, prop_1, depth),
                        prop_0.settings.describe())


# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Joint estimation (Fig. 8)
# ---------------------------------------------------------------------------
@dataclass
class JointOverlapTable:
    """The two-dimensional scan behind Fig. 8."""

    overlaps: np.ndarray        #: complex, shape (2, depth_diff+1, depth_E+1)
    settings: str = ""

    def as_published(self) -> np.ndarray:
        """``(2*(d_diff+1)*(d_E+1), 2)`` of ``[prob_real, prob_imag]``, C order."""
        pr = 0.5 * (1.0 + self.overlaps.real)
        pi = 0.5 * (1.0 + self.overlaps.imag)
        out = np.stack([pr, pi], axis=-1)
        n_s, n_j, n_k = self.overlaps.shape
        j = np.arange(n_j)[None, :, None]
        k = np.arange(n_k)[None, None, :]
        zero = (j == 0) & (k == 0)
        even = ((k != 0) & (k % 2 == 0)) | ((j != 0) & (j % 2 == 0))
        out[np.broadcast_to(zero, self.overlaps.shape)] = (1.0, 0.0)
        out[np.broadcast_to(even & ~zero, self.overlaps.shape)] = (0.0, 0.0)
        return out.reshape(-1, 2)


def joint_overlaps(model: HubbardModel, n_electrons: int, delta_t: float,
                   tau_diff: float, tau_E: float, depth_diff: int, depth_E: int,
                   settings: TrotterSettings = TrotterSettings()
                   ) -> JointOverlapTable:
    """Joint estimation of energy levels and their differences (Fig. 8)."""
    psi = model.free_ground_state(n_electrons)
    sector = model.sector_indices(n_electrons)
    prop_0 = build_propagator(model, n_electrons, tau_diff, settings, sector)
    prop_1 = build_propagator(model.shifted(delta_t=delta_t), n_electrons,
                              tau_diff, settings, sector)
    prop_E = build_propagator(model, n_electrons, tau_E, settings, sector)

    psi_sec = prop_0.project(psi)
    out = np.empty((2, depth_diff + 1, depth_E + 1), dtype=np.complex128)

    for s, V in enumerate((prop_E.matrix, prop_E.matrix.conj().T)):
        # columns of C are V_s^k |psi_0> for k = 0 .. depth_E
        C = np.empty((psi_sec.size, depth_E + 1), dtype=np.complex128)
        C[:, 0] = psi_sec
        for k in range(1, depth_E + 1):
            C[:, k] = V @ C[:, k - 1]

        b = psi_sec.copy()
        out[s, 0, :] = C.conj().T @ b if False else b.conj() @ C
        for j in range(1, depth_diff + 1):
            C = prop_0.matrix @ C
            b = prop_1.step(b)
            out[s, j, :] = b.conj() @ C

    return JointOverlapTable(out, prop_0.settings.describe())
