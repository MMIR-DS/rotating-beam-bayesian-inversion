"""Independent Chebyshev-collocation reference for the rotating beam.

This module is deliberately independent of the Hermite finite-element assembly.
It discretizes the recovered *strong-form PDEs* using global Chebyshev
polynomials and enforces clamped/free boundary conditions by row replacement.

The method is a numerical cross-check, not a different physical beam theory:
it uses the same Euler-Bernoulli assumptions and recovered report equations.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import eig


@dataclass(frozen=True)
class BeamParameters:
    E: float = 200e9
    A: float = 1e-3
    I: float = 1e-6
    rho: float = 7850.0
    L: float = 1.0
    hub_radius: float = 0.0

    def validate(self):
        if min(self.E, self.A, self.I, self.rho, self.L) <= 0:
            raise ValueError("E, A, I, rho and L must be positive.")
        if self.hub_radius < 0:
            raise ValueError("hub_radius must be nonnegative.")


def chebyshev_differentiation(order: int, length: float):
    """Return ascending physical nodes and first through fourth derivatives."""
    if order < 8:
        raise ValueError("Chebyshev order must be at least 8.")
    if length <= 0:
        raise ValueError("length must be positive.")

    n = order
    j = np.arange(n + 1)
    x_desc = np.cos(np.pi * j / n)
    c = np.ones(n + 1)
    c[[0, -1]] = 2.0
    c *= (-1.0) ** j
    xx = np.tile(x_desc, (n + 1, 1)).T
    dx = xx - xx.T
    d = np.outer(c, 1.0 / c) / (dx + np.eye(n + 1))
    d -= np.diag(np.sum(d, axis=1))

    # Reverse to ascending coordinates, then map [-1,1] to [0,L].
    d1 = (2.0 / length) * d[::-1, ::-1]
    nodes = 0.5 * length * (x_desc[::-1] + 1.0)
    derivatives = [np.eye(n + 1), d1]
    for _ in range(2, 5):
        derivatives.append(derivatives[-1] @ d1)
    return nodes, derivatives[1], derivatives[2], derivatives[3], derivatives[4]


def centrifugal_tension_without_omega2(x, p: BeamParameters):
    """T0(x), where physical centrifugal tension is Omega**2 * T0(x)."""
    return p.rho * p.A * (
        p.hub_radius * (p.L - x) + 0.5 * (p.L**2 - x**2)
    )


def _replace_boundary_row(M, C, K, row, operator):
    """Impose one homogeneous boundary equation in the stiffness block."""
    M[row, :] = 0.0
    C[row, :] = 0.0
    K[row, :] = operator
    return M, C, K


def _finite_eigenvalues(values, scale=1.0):
    values = np.asarray(values)
    return values[np.isfinite(values) & (np.abs(values) < 1e14 * scale)]


class ChebyshevRotatingBeam:
    """Strong-form Chebyshev collocation for both recovered subsystems."""

    def __init__(self, omega: float, order: int = 24,
                 parameters: BeamParameters | None = None):
        self.omega = float(omega)
        self.order = int(order)
        self.p = parameters or BeamParameters()
        self.p.validate()
        if self.omega < 0:
            raise ValueError("omega must be nonnegative.")
        (self.x, self.D1, self.D2,
         self.D3, self.D4) = chebyshev_differentiation(self.order, self.p.L)
        self.n = self.order + 1
        self.T0 = centrifugal_tension_without_omega2(self.x, self.p)
        self.rhoA = self.p.rho * self.p.A

    def coupled_matrices(self):
        """Return M,C,K for the axial/in-plane strong-form quadratic pencil."""
        n, p, om = self.n, self.p, self.omega
        eye = np.eye(n)
        zero = np.zeros((n, n))
        M = self.rhoA * np.eye(2 * n)
        C = np.block([
            [zero, -2.0 * self.rhoA * om * eye],
            [2.0 * self.rhoA * om * eye, zero],
        ])
        K_u = -p.E * p.A * self.D2 - self.rhoA * om**2 * eye
        K_v = (
            p.E * p.I * self.D4
            - om**2 * self.D1 @ np.diag(self.T0) @ self.D1
            - self.rhoA * om**2 * eye
        )
        K = np.block([[K_u, zero], [zero, K_v]])

        # Ascending nodes: index 0 is the clamped root; index -1 is free tip.
        for row, op in (
            (0, eye[0]),
            (n - 1, self.D1[-1]),
            (n, eye[0]),
            (n + 1, self.D1[0]),
            (2 * n - 2, self.D2[-1]),
            (2 * n - 1, self.D3[-1]),
        ):
            M, C, K = _replace_boundary_row(M, C, K, row, op)
        return M, C, K

    def out_of_plane_matrices(self):
        """Return M,K for the out-of-plane strong-form generalized pencil."""
        p, om = self.p, self.omega
        M = self.rhoA * np.eye(self.n)
        K = (
            p.E * p.I * self.D4
            - om**2 * self.D1 @ np.diag(self.T0) @ self.D1
        )
        eye = np.eye(self.n)
        for row, op in (
            (0, eye[0]),
            (1, self.D1[0]),
            (self.n - 2, self.D2[-1]),
            (self.n - 1, self.D3[-1]),
        ):
            M[row, :] = 0.0
            K[row, :] = op
        return M, K

    @staticmethod
    def _state_pencil(M, C, K):
        n = M.shape[0]
        zero = np.zeros((n, n))
        eye = np.eye(n)
        left = np.block([[zero, eye], [-K, -C]])
        right = np.block([[eye, zero], [zero, M]])
        return left, right

    def coupled_frequencies(self, n_modes=8):
        M, C, K = self.coupled_matrices()
        left, right = self._state_pencil(M, C, K)
        values = _finite_eigenvalues(eig(left, right, right=False))
        values = values[np.imag(values) > 1e-7]
        if len(values) < n_modes:
            raise ValueError(
                f"Only {len(values)} positive-frequency finite modes found."
            )
        scaled_real = np.abs(values.real) / np.maximum(1.0, np.abs(values))
        if np.max(scaled_real) > 2e-6:
            raise ValueError("Chebyshev coupled spectrum has non-negligible real parts.")
        return np.sort(values.imag)[:n_modes]

    def out_of_plane_frequencies(self, n_modes=8):
        M, K = self.out_of_plane_matrices()
        values = _finite_eigenvalues(eig(K, M, right=False))
        values = values[np.isreal(values)].real
        scale = max(1.0, float(np.max(np.abs(values))))
        if np.min(values) < -2e-7 * scale:
            raise ValueError("Chebyshev out-of-plane pencil has negative eigenvalues.")
        frequencies = np.sqrt(np.maximum(values, 0.0))
        frequencies = np.sort(frequencies[frequencies > 1e-7])
        if len(frequencies) < n_modes:
            raise ValueError(
                f"Only {len(frequencies)} positive finite modes found."
            )
        return frequencies[:n_modes]

    def coupled_modes(self, n_modes=8):
        """Return positive-imaginary eigenvalues and displacement eigenvectors."""
        M, C, K = self.coupled_matrices()
        left, right = self._state_pencil(M, C, K)
        values, vectors = eig(left, right, right=True)
        finite = np.isfinite(values) & (np.abs(values) < 1e14)
        selected = np.flatnonzero(finite & (values.imag > 1e-7))
        selected = selected[np.argsort(values[selected].imag)]
        selected = selected[:n_modes]
        return values[selected], vectors[:2 * self.n, selected]

    def out_of_plane_modes(self, n_modes=8):
        M, K = self.out_of_plane_matrices()
        values, vectors = eig(K, M, right=True)
        finite = np.isfinite(values) & (np.abs(values) < 1e14)
        positive = np.flatnonzero(finite & (np.abs(values.imag) < 1e-6)
                                  & (values.real > 1e-7))
        positive = positive[np.argsort(values[positive].real)][:n_modes]
        return np.sqrt(values[positive].real), vectors[:, positive]
