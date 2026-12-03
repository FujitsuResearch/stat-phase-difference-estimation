# Copyright (c) 2026 Fujitsu Limited
# SPDX-License-Identifier: BSD-3-Clause-Clear
"""First-order Trotter propagators."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np

from hubbard import HubbardModel, PauliSum, _parity_sign

__all__ = ["TrotterSettings", "SectorPropagator", "build_propagator"]


@dataclass(frozen=True)
class TrotterSettings:
    """Discretisation of one evolution by ``tau``."""

    theta_threshold: float = 0.1
    inner_steps: Optional[int] = None

    def resolve(self, tau: float, n_site: int) -> "ResolvedTrotter":
        if tau > self.theta_threshold:
            repetition = math.ceil(tau / self.theta_threshold)
            tau_inner = tau / repetition
        else:
            repetition = 1
            tau_inner = tau
        steps = (self.inner_steps if self.inner_steps is not None
                 else math.ceil(2 * n_site * self.theta_threshold))
        return ResolvedTrotter(tau=tau, tau_inner=tau_inner,
                               repetition=repetition, inner_steps=int(steps))


@dataclass(frozen=True)
class ResolvedTrotter:
    tau: float
    tau_inner: float
    repetition: int
    inner_steps: int

    @property
    def effective_step(self) -> float:
        """Time per elementary product-formula factor."""
        return self.tau_inner / self.inner_steps

    def describe(self) -> str:
        return (f"tau={self.tau:g} -> {self.repetition} x tau_inner={self.tau_inner:g}, "
                f"{self.inner_steps} inner Trotter step(s), "
                f"effective step {self.effective_step:g}")


# ---------------------------------------------------------------------------
def _compile_layer(pauli: PauliSum, angle: float):
    """Pre-compute the product formula for one elementary step."""
    dim = 1 << pauli.n_qubits
    idx = np.arange(dim)

    phase_exponent = np.zeros(dim, dtype=np.float64)
    offdiag = []
    for term in pauli.terms:
        theta = angle * term.coeff.real
        if theta == 0.0:
            continue
        if term.x_mask == 0:
            # Z-type (or identity): diagonal, contributes exp(-i theta * sign)
            signs = _parity_sign(idx & term.z_mask) if term.z_mask else 1.0
            phase_exponent = phase_exponent + theta * signs
        else:
            perm = idx ^ term.x_mask
            signs = _parity_sign(idx & term.z_mask) * ((-1j) ** term.y_count)
            offdiag.append((math.cos(theta), -1j * math.sin(theta), perm,
                            signs.astype(np.complex128)))
    return np.exp(-1j * phase_exponent), offdiag


def _apply_layer(block: np.ndarray, layer) -> np.ndarray:
    diag_phase, offdiag = layer
    shape = (-1,) + (1,) * (block.ndim - 1)
    block = block * diag_phase.reshape(shape)
    for cos_t, msin_t, perm, signs in offdiag:
        block = cos_t * block + msin_t * (block[perm] * signs.reshape(shape))
    return block


def _one_step_matrix(pauli: PauliSum, tau_inner: float, inner_steps: int,
                     sector: np.ndarray) -> np.ndarray:
    """Dense matrix of one ``tau_inner`` propagator, restricted to ``sector``."""
    dim = 1 << pauli.n_qubits
    block = np.zeros((dim, sector.size), dtype=np.complex128)
    block[sector, np.arange(sector.size)] = 1.0

    layer = _compile_layer(pauli, tau_inner / inner_steps)
    for _ in range(inner_steps):
        block = _apply_layer(block, layer)

    mat = block[sector, :]
    leaked = (np.linalg.norm(block) ** 2 - np.linalg.norm(mat) ** 2) / sector.size
    if leaked > 1e-10:
        raise RuntimeError(
            f"the propagator leaves the particle-number sector "
            f"(relative leak {leaked:.2e}); check the Hamiltonian construction")
    return mat


def _matrix_power(mat: np.ndarray, power: int) -> np.ndarray:
    """``mat ** power`` by repeated squaring (exact, not an approximation)."""
    if power == 1:
        return mat
    result = np.eye(mat.shape[0], dtype=mat.dtype)
    base = mat
    while power:
        if power & 1:
            result = result @ base
        power >>= 1
        if power:
            base = base @ base
    return result


class SectorPropagator:
    """Trotter propagator for one value of ``tau``, on the particle-number sector."""

    def __init__(self, matrix: np.ndarray, sector: np.ndarray,
                 settings: ResolvedTrotter):
        self.matrix = matrix
        self.sector = sector
        self.settings = settings

    @property
    def dim(self) -> int:
        return self.matrix.shape[0]

    def project(self, full_state: np.ndarray) -> np.ndarray:
        """Restrict a full-space vector to the sector."""
        return np.ascontiguousarray(full_state[self.sector])

    def step(self, vec: np.ndarray) -> np.ndarray:
        return self.matrix @ vec

    def unitarity_error(self) -> float:
        m = self.matrix
        return float(np.max(np.abs(m.conj().T @ m - np.eye(m.shape[0]))))


def build_propagator(model: HubbardModel, n_electrons: int, tau: float,
                     settings: TrotterSettings = TrotterSettings(),
                     sector: Optional[np.ndarray] = None) -> SectorPropagator:
    """Assemble the ``exp(-i H tau)`` Trotter propagator for *model*."""
    resolved = settings.resolve(tau, model.n_site)
    sector = model.sector_indices(n_electrons) if sector is None else sector
    pauli = model.pauli_hamiltonian()
    step = _one_step_matrix(pauli, resolved.tau_inner, resolved.inner_steps, sector)
    full = _matrix_power(step, resolved.repetition)
    return SectorPropagator(full, sector, resolved)
