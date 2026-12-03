# Copyright (c) 2026 Fujitsu Limited
# SPDX-License-Identifier: BSD-3-Clause-Clear
"""Fermi-Hubbard ring: Jordan-Wigner transformation and exact diagonalization."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Dict, List, Sequence, Tuple

import numpy as np
import scipy.sparse
import scipy.sparse.linalg

MU_FOLLOWS_U = True


DROP_IDENTITY = True


__all__ = ["HubbardModel", "PauliTerm", "PauliSum"]


# ---------------------------------------------------------------------------
# Pauli representation
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class PauliTerm:
    """A Pauli string ``c * P`` in mask form."""

    coeff: complex
    x_mask: int
    z_mask: int
    y_count: int

    @property
    def key(self) -> Tuple[int, int]:
        return (self.x_mask, self.z_mask)


class PauliSum:
    """A real Hermitian sum of Pauli strings, ordered canonically."""

    def __init__(self, terms: Sequence[PauliTerm], n_qubits: int):
        self.n_qubits = n_qubits
        merged: Dict[Tuple[int, int, int], complex] = {}
        for t in terms:
            k = (t.x_mask, t.z_mask, t.y_count)
            merged[k] = merged.get(k, 0.0) + t.coeff
        self.terms: List[PauliTerm] = [
            PauliTerm(c, x, z, y) for (x, z, y), c in sorted(merged.items())
            if abs(c) > 1e-14
        ]

    def __len__(self) -> int:
        return len(self.terms)

    @property
    def l1_norm(self) -> float:
        """Pauli L1 norm of all terms (including the identity and one-body Z terms)."""
        return float(sum(abs(t.coeff) for t in self.terms))

    @property
    def l1_norm_traceless(self) -> float:
        """Pauli L1 norm without the identity term."""
        return float(sum(abs(t.coeff) for t in self.terms
                         if t.x_mask or t.z_mask))

    # -- action on state vectors ------------------------------------------
    def apply_term(self, term: PauliTerm, vec: np.ndarray) -> np.ndarray:
        """``P @ vec`` for a single Pauli string; ``vec`` may be 1-D or 2-D."""
        dim = 1 << self.n_qubits
        idx = np.arange(dim)
        signs = _parity_sign(idx & term.z_mask)
        phase = (-1j) ** term.y_count
        out = vec[idx ^ term.x_mask] if term.x_mask else vec.copy()
        shape = (-1,) + (1,) * (vec.ndim - 1)
        return out * (phase * signs).reshape(shape)

    def to_sparse(self) -> scipy.sparse.csr_matrix:
        """Full-space sparse matrix; used for cross-checks, not in hot loops."""
        dim = 1 << self.n_qubits
        idx = np.arange(dim)
        mat = scipy.sparse.csr_matrix((dim, dim), dtype=np.complex128)
        for t in self.terms:
            data = t.coeff * ((-1j) ** t.y_count) * _parity_sign(idx & t.z_mask)
            mat = mat + scipy.sparse.csr_matrix(
                (data, (idx ^ t.x_mask, idx)), shape=(dim, dim))
        return mat


def _parity_sign(masked: np.ndarray) -> np.ndarray:
    """``(-1)**popcount(masked)``, vectorised."""
    v = masked.astype(np.uint64).copy()
    parity = np.zeros_like(v)
    while np.any(v):
        parity ^= v & np.uint64(1)
        v >>= np.uint64(1)
    return 1.0 - 2.0 * parity.astype(np.float64)


def _jw_hopping(p: int, q: int, coeff: float, n_qubits: int) -> List[PauliTerm]:
    """Jordan-Wigner image of ``coeff * (a_p^dag a_q + a_q^dag a_p)``, ``p < q``."""
    if p > q:
        p, q = q, p
    z_string = 0
    for r in range(p + 1, q):
        z_string |= 1 << (n_qubits - 1 - r)
    bp, bq = 1 << (n_qubits - 1 - p), 1 << (n_qubits - 1 - q)
    # (XX + YY)/2 dressed with the Z string
    return [
        PauliTerm(0.5 * coeff, bp | bq, z_string, 0),               # X_p Z.. X_q
        PauliTerm(0.5 * coeff, bp | bq, z_string | bp | bq, 2),     # Y_p Z.. Y_q
    ]


def _jw_number(p: int, coeff: float, n_qubits: int) -> List[PauliTerm]:
    """``coeff * n_p`` -> ``coeff/2 (I - Z_p)``."""
    bp = 1 << (n_qubits - 1 - p)
    return [PauliTerm(0.5 * coeff, 0, 0, 0), PauliTerm(-0.5 * coeff, 0, bp, 0)]


def _jw_number_number(p: int, q: int, coeff: float, n_qubits: int) -> List[PauliTerm]:
    """``coeff * n_p n_q`` -> ``coeff/4 (I - Z_p - Z_q + Z_p Z_q)``."""
    bp, bq = 1 << (n_qubits - 1 - p), 1 << (n_qubits - 1 - q)
    c = 0.25 * coeff
    return [PauliTerm(c, 0, 0, 0), PauliTerm(-c, 0, bp, 0),
            PauliTerm(-c, 0, bq, 0), PauliTerm(c, 0, bp | bq, 0)]


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
class HubbardModel:
    """One-dimensional spinful Fermi-Hubbard chain with periodic boundaries."""

    def __init__(self, n_site: int, t: float, U: float, mu: float,
                 h: float = 0.0, periodic: bool = True):
        self.n_site = n_site
        self.t = t
        self.U = U
        self.mu = mu
        self.h = h
        self.periodic = periodic
        self.n_qubits = 2 * n_site

    # -- Hamiltonian -------------------------------------------------------
    def bonds(self) -> List[Tuple[int, int]]:
        b = [(i, i + 1) for i in range(self.n_site - 1)]
        if self.periodic and self.n_site > 2:
            b.append((self.n_site - 1, 0))
        return b

    def pauli_hamiltonian(self) -> PauliSum:
        n = self.n_qubits
        terms: List[PauliTerm] = []
        for i, j in self.bonds():
            for spin in (0, 1):
                terms += _jw_hopping(2 * i + spin, 2 * j + spin, -self.t, n)
        for i in range(self.n_site):
            terms += _jw_number_number(2 * i, 2 * i + 1, self.U, n)
            terms += _jw_number(2 * i, -self.mu - self.h, n)
            terms += _jw_number(2 * i + 1, -self.mu + self.h, n)
        ps = PauliSum(terms, n)
        if DROP_IDENTITY:
            ps = PauliSum([t for t in ps.terms if t.x_mask or t.z_mask], n)
        return ps

    def one_body_matrix(self) -> np.ndarray:
        """The quadratic part, in the spin-orbital basis."""
        n = self.n_qubits
        m = np.zeros((n, n), dtype=float)
        for i, j in self.bonds():
            for spin in (0, 1):
                p, q = 2 * i + spin, 2 * j + spin
                m[p, q] -= self.t
                m[q, p] -= self.t
        for i in range(self.n_site):
            m[2 * i, 2 * i] -= self.mu + self.h
            m[2 * i + 1, 2 * i + 1] -= self.mu - self.h
        return m

    # -- particle-number sector -------------------------------------------
    def sector_indices(self, n_electrons: int) -> np.ndarray:
        """Basis-state indices with exactly ``n_electrons`` occupied orbitals."""
        n = self.n_qubits
        out = [sum(1 << (n - 1 - p) for p in occ)
               for occ in combinations(range(n), n_electrons)]
        return np.array(sorted(out), dtype=np.int64)

    def sparse_hamiltonian(self, n_electrons: int) -> scipy.sparse.csr_matrix:
        """Hamiltonian restricted to the ``n_electrons`` sector."""
        idx = self.sector_indices(n_electrons)
        full = self.pauli_hamiltonian().to_sparse().tocsr()
        return full[idx][:, idx]

    # -- exact states ------------------------------------------------------
    def ground_state(self, n_electrons: int) -> Tuple[float, np.ndarray]:
        """Exact ground state, returned as a full-space vector."""
        idx = self.sector_indices(n_electrons)
        h = self.sparse_hamiltonian(n_electrons)
        if h.shape[0] <= 200:
            w, v = np.linalg.eigh(h.toarray())
            energy, vec = float(w[0]), v[:, 0]
        else:
            v0 = np.real(self.free_ground_state(n_electrons)[idx])
            nrm = np.linalg.norm(v0)
            if not np.isfinite(nrm) or nrm < 1e-12:
                v0 = np.ones(h.shape[0])
                nrm = np.linalg.norm(v0)
            v0 = v0 / nrm
            w, v = scipy.sparse.linalg.eigsh(h, k=1, which="SA", v0=v0, tol=0.0)
            energy, vec = float(w[0]), v[:, 0]
        full = np.zeros(1 << self.n_qubits, dtype=np.complex128)
        full[idx] = vec
        return energy, full

    def free_ground_state(self, n_electrons: int) -> np.ndarray:
        """Slater determinant of the ``n_electrons`` lowest one-body orbitals."""
        w, v = np.linalg.eigh(self.one_body_matrix())
        orbitals = v[:, np.argsort(w)[:n_electrons]]          # (n_qubits, n_e)

        idx = self.sector_indices(n_electrons)
        n = self.n_qubits
        amps = np.empty(len(idx), dtype=np.complex128)
        for a, state in enumerate(idx):
            occ = [p for p in range(n) if (state >> (n - 1 - p)) & 1]
            amps[a] = np.linalg.det(orbitals[occ, :])
        full = np.zeros(1 << n, dtype=np.complex128)
        full[idx] = amps
        nrm = np.linalg.norm(full)
        if nrm == 0.0:
            raise RuntimeError("free ground state came out empty")
        return full / nrm

    # -- quantities used by the figures ------------------------------------
    def initial_state_overlap(self, n_electrons: int) -> float:
        """``eta = |<psi_free|psi_exact>|^2``."""
        _e, exact = self.ground_state(n_electrons)
        free = self.free_ground_state(n_electrons)
        return float(abs(np.vdot(exact, free)) ** 2)

    def energy_shift(self, n_electrons: int, *, delta_t: float = 0.0,
                     delta_U: float = 0.0) -> float:
        """``E_0(param + delta) - E_0(param)``."""
        e0, _ = self.ground_state(n_electrons)
        shifted = self.shifted(delta_t=delta_t, delta_U=delta_U)
        e1, _ = shifted.ground_state(n_electrons)
        return e1 - e0

    def shifted(self, *, delta_t: float = 0.0, delta_U: float = 0.0) -> "HubbardModel":
        mu = self.mu + (0.5 * delta_U if MU_FOLLOWS_U else 0.0)
        return HubbardModel(self.n_site, self.t + delta_t, self.U + delta_U,
                            mu, self.h, self.periodic)

    def spectral_bound(self) -> float:
        """``lambda_H = (2|t| + |U|/4) n_site``, the bound used for the SPE step."""
        return (2.0 * abs(self.t) + abs(self.U) / 4.0) * self.n_site
