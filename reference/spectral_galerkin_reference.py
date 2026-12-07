"""Independent Legendre spectral-Galerkin reference for the rotating beam.

Uses global polynomial trial functions and the recovered weak forms. Trial
functions satisfy the clamped-root essential conditions exactly; natural
free-tip conditions arise variationally. Gauss-Legendre quadrature is used.
This is an independent discretization, not a different beam theory.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.polynomial.legendre import leggauss, legval, legder
from scipy.linalg import eig, eigh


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


def _legendre_basis(order, xi, length, power):
    """Evaluate s**power * P_j(xi) and first/second x derivatives."""
    s = 0.5 * (xi + 1.0)
    values = np.empty((len(xi), order))
    first = np.empty_like(values)
    second = np.empty_like(values)
    for j in range(order):
        coeff = np.zeros(j + 1)
        coeff[-1] = 1.0
        p0 = legval(xi, coeff)
        p1 = legval(xi, legder(coeff))
        p2 = legval(xi, legder(coeff, 2))
        values[:, j] = s**power * p0
        if power == 1:
            first[:, j] = (p0 + 2.0 * s * p1) / length
            second[:, j] = 4.0 * p1 / length**2
        else:
            first[:, j] = (2.0 * s * p0 + 2.0 * s**2 * p1) / length
            second[:, j] = (
                2.0 * p0 + 8.0 * s * p1 + 4.0 * s**2 * p2
            ) / length**2
    return values, first, second


def _integrate(left, right, weights):
    return left.T @ (weights[:, None] * right)


def _mass_orthonormalize(values, first, second, weights):
    """Apply a common basis transform so integral(phi_i*phi_j)=delta_ij."""
    gram = _integrate(values, values, weights)
    chol = np.linalg.cholesky(gram)
    transform = np.linalg.solve(chol.T, np.eye(gram.shape[0]))
    return values @ transform, first @ transform, second @ transform


class SpectralGalerkinRotatingBeam:
    """Global Legendre spectral-Galerkin discretization of both subsystems."""

    def __init__(self, omega: float, order: int = 16,
                 parameters: BeamParameters | None = None,
                 quadrature_order: int | None = None):
        self.omega = float(omega)
        self.order = int(order)
        self.p = parameters or BeamParameters()
        self.p.validate()
        if self.omega < 0:
            raise ValueError("omega must be nonnegative.")
        if self.order < 4:
            raise ValueError("spectral order must be at least 4.")
        nq = quadrature_order or max(80, 4 * self.order + 24)
        xi, wi = leggauss(nq)
        self.x = 0.5 * self.p.L * (xi + 1.0)
        self.weights = 0.5 * self.p.L * wi
        self.rhoA = self.p.rho * self.p.A
        self.T0 = self.rhoA * (
            self.p.hub_radius * (self.p.L - self.x)
            + 0.5 * (self.p.L**2 - self.x**2)
        )
        self.u, self.u_x, self.u_xx = _legendre_basis(
            self.order, xi, self.p.L, power=1
        )
        self.b, self.b_x, self.b_xx = _legendre_basis(
            self.order, xi, self.p.L, power=2
        )
        self.u, self.u_x, self.u_xx = _mass_orthonormalize(
            self.u, self.u_x, self.u_xx, self.weights
        )
        self.b, self.b_x, self.b_xx = _mass_orthonormalize(
            self.b, self.b_x, self.b_xx, self.weights
        )

    def coupled_matrices(self):
        """Return M,C,K from the recovered axial/in-plane weak form."""
        p, om, w = self.p, self.omega, self.weights
        Mu = self.rhoA * _integrate(self.u, self.u, w)
        Mb = self.rhoA * _integrate(self.b, self.b, w)
        M = np.block([
            [Mu, np.zeros_like(Mu)],
            [np.zeros_like(Mb), Mb],
        ])
        Cuv = -2.0 * self.rhoA * om * _integrate(self.u, self.b, w)
        C = np.block([
            [np.zeros_like(Mu), Cuv],
            [-Cuv.T, np.zeros_like(Mb)],
        ])
        Ku = (
            p.E * p.A * _integrate(self.u_x, self.u_x, w)
            - om**2 * self.rhoA * _integrate(self.u, self.u, w)
        )
        Kv = (
            p.E * p.I * _integrate(self.b_xx, self.b_xx, w)
            + om**2 * _integrate(self.b_x, self.b_x, w * self.T0)
            - om**2 * self.rhoA * _integrate(self.b, self.b, w)
        )
        K = np.block([
            [Ku, np.zeros_like(Ku)],
            [np.zeros_like(Kv), Kv],
        ])
        return M, C, K

    def out_of_plane_matrices(self):
        """Return M,K from the separate out-of-plane weak form."""
        p, om, w = self.p, self.omega, self.weights
        M = self.rhoA * _integrate(self.b, self.b, w)
        K = (
            p.E * p.I * _integrate(self.b_xx, self.b_xx, w)
            + om**2 * _integrate(self.b_x, self.b_x, w * self.T0)
        )
        return M, K

    @staticmethod
    def _state_pencil(M, C, K):
        n = M.shape[0]
        zero = np.zeros((n, n))
        eye = np.eye(n)
        left = np.block([[zero, eye], [-K, -C]])
        right = np.block([[eye, zero], [zero, M]])
        return left, right

    def coupled_eigenpairs(self, n_modes=8):
        M, C, K = self.coupled_matrices()
        left, right = self._state_pencil(M, C, K)
        values, vectors = eig(left, right, right=True)
        positive = np.flatnonzero(np.isfinite(values) & (values.imag > 1e-7))
        positive = positive[np.argsort(values[positive].imag)][:n_modes]
        if len(positive) < n_modes:
            raise ValueError("Insufficient positive-frequency coupled modes.")
        selected = values[positive]
        scaled_real = np.abs(selected.real) / np.maximum(1.0, np.abs(selected))
        if np.max(scaled_real) > 2e-7:
            raise ValueError("Spectral-Galerkin coupled modes have nonzero real parts.")
        return selected, vectors[:M.shape[0], positive]

    def coupled_frequencies(self, n_modes=8):
        values, _ = self.coupled_eigenpairs(n_modes)
        return np.sort(values.imag)

    def out_of_plane_eigenpairs(self, n_modes=8):
        M, K = self.out_of_plane_matrices()
        values, vectors = eigh(K, M)
        if np.min(values) <= 0:
            raise ValueError("Spectral-Galerkin out-of-plane stiffness is not positive.")
        return np.sqrt(values[:n_modes]), vectors[:, :n_modes]

    def out_of_plane_frequencies(self, n_modes=8):
        frequencies, _ = self.out_of_plane_eigenpairs(n_modes)
        return frequencies
