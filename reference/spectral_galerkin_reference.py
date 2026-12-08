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
from scipy.linalg import cholesky, eig, eigh, solve_triangular
from scipy.special import eval_jacobi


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
            second[:, j] = 4.0 * (p1 + s * p2) / length**2
        else:
            first[:, j] = (2.0 * s * p0 + 2.0 * s**2 * p1) / length
            second[:, j] = (
                2.0 * p0 + 8.0 * s * p1 + 4.0 * s**2 * p2
            ) / length**2
    return values, first, second


def _jacobi_basis(order, xi, length, power):
    """Evaluate s**power * P_j^(0,2*power)(xi) and x derivatives.

    The Jacobi weight (1+xi)**(2*power) makes the mass inner product
    orthogonal within each field, while spanning the same polynomial trial
    space as s**power times Legendre polynomials of degrees 0..order-1.
    """
    s = 0.5 * (xi + 1.0)
    beta = 2 * power
    values = np.empty((len(xi), order))
    first = np.empty_like(values)
    second = np.empty_like(values)
    for j in range(order):
        p0 = eval_jacobi(j, 0.0, beta, xi)
        p1 = (
            0.5 * (j + beta + 1.0)
            * eval_jacobi(j - 1, 1.0, beta + 1.0, xi)
            if j >= 1 else np.zeros_like(xi)
        )
        p2 = (
            0.25 * (j + beta + 1.0) * (j + beta + 2.0)
            * eval_jacobi(j - 2, 2.0, beta + 2.0, xi)
            if j >= 2 else np.zeros_like(xi)
        )
        values[:, j] = s**power * p0
        first[:, j] = (
            power * s**(power - 1) * p0 + 2.0 * s**power * p1
        ) / length
        leading_second = (
            power * (power - 1) * s**(power - 2) * p0
            if power >= 2 else np.zeros_like(xi)
        )
        second[:, j] = (
            leading_second
            + 4.0 * power * s**(power - 1) * p1
            + 4.0 * s**power * p2
        ) / length**2
    return values, first, second


def _evaluate_basis(family, order, xi, length, power):
    if family == "legendre":
        return _legendre_basis(order, xi, length, power)
    if family == "jacobi":
        return _jacobi_basis(order, xi, length, power)
    raise ValueError(f"Unknown spectral basis family: {family}")


def _integrate(left, right, weights):
    return left.T @ (weights[:, None] * right)


class SpectralGalerkinRotatingBeam:
    """Global Legendre/Jacobi spectral-Galerkin discretization of both subsystems."""

    def __init__(self, omega: float, order: int = 16,
                 parameters: BeamParameters | None = None,
                 quadrature_order: int | None = None,
                 basis_family: str = "legendre"):
        self.omega = float(omega)
        self.order = int(order)
        self.basis_family = str(basis_family).lower()
        if self.basis_family not in {"legendre", "jacobi"}:
            raise ValueError("basis_family must be legendre or jacobi")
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
        self.u, self.u_x, self.u_xx = _evaluate_basis(
            self.basis_family, self.order, xi, self.p.L, power=1
        )
        self.b, self.b_x, self.b_xx = _evaluate_basis(
            self.basis_family, self.order, xi, self.p.L, power=2
        )

    def _basis_at(self, x, power):
        x = np.asarray(x, dtype=float)
        if x.ndim != 1 or np.any(x < 0.0) or np.any(x > self.p.L):
            raise ValueError("Evaluation coordinates must be a 1-D array in [0,L].")
        xi = 2.0 * x / self.p.L - 1.0
        return _evaluate_basis(
            self.basis_family, self.order, xi, self.p.L, power
        )[0]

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

    def coupled_eigenpairs(self, n_modes=8, mass_normalize=False):
        M, C, K = self.coupled_matrices()
        if mass_normalize:
            # q = L^{-T} z, M = L L^T. This congruence transformation gives
            # an identity mass matrix without changing the physical QEP roots.
            L = cholesky(M, lower=True)
            LinvT = solve_triangular(L.T, np.eye(M.shape[0]), lower=False)
            C_s = solve_triangular(L, C, lower=True) @ LinvT
            K_s = solve_triangular(L, K, lower=True) @ LinvT
            M_s = np.eye(M.shape[0])
            left, right = self._state_pencil(M_s, C_s, K_s)
        else:
            LinvT = None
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
        coefficients = vectors[:M.shape[0], positive]
        if mass_normalize:
            coefficients = LinvT @ coefficients
        return selected, coefficients

    def coupled_frequencies(self, n_modes=8, mass_normalize=False):
        values, _ = self.coupled_eigenpairs(n_modes, mass_normalize=mass_normalize)
        return np.sort(values.imag)

    def coupled_mode_shapes(self, x, n_modes=8, mass_normalize=False):
        """Return complex displacement fields [u,v] with shape (points,2,modes)."""
        _, coefficients = self.coupled_eigenpairs(
            n_modes, mass_normalize=mass_normalize
        )
        basis_u = self._basis_at(x, power=1)
        basis_v = self._basis_at(x, power=2)
        n = self.order
        u = basis_u @ coefficients[:n, :]
        v = basis_v @ coefficients[n:, :]
        return np.stack((u, v), axis=1)
    def evaluate_coupled_mode_coefficients(self, x, coefficients):
        """Evaluate supplied coupled [u,v] modal coefficient columns at x.

        Coefficients must use the same spectral basis and parameter realization
        as this model instance. This preserves column order and complex phase,
        so branch-tracked modes can be evaluated without re-solving/re-sorting.
        """
        values = np.asarray(coefficients, dtype=complex)
        if values.ndim != 2 or values.shape[0] != 2 * self.order:
            raise ValueError("coefficients must have shape (2*order, n_modes)")
        basis_u = self._basis_at(x, power=1)
        basis_v = self._basis_at(x, power=2)
        n = self.order
        u = basis_u @ values[:n, :]
        v = basis_v @ values[n:, :]
        return np.stack((u, v), axis=1)

    def out_of_plane_eigenpairs(self, n_modes=8):
        M, K = self.out_of_plane_matrices()
        values, vectors = eigh(K, M)
        if np.min(values) <= 0:
            raise ValueError("Spectral-Galerkin out-of-plane stiffness is not positive.")
        return np.sqrt(values[:n_modes]), vectors[:, :n_modes]

    def out_of_plane_frequencies(self, n_modes=8):
        frequencies, _ = self.out_of_plane_eigenpairs(n_modes)
        return frequencies

    def out_of_plane_mode_shapes(self, x, n_modes=8):
        """Return complex displacement fields [w] with shape (points,1,modes)."""
        _, coefficients = self.out_of_plane_eigenpairs(n_modes)
        basis_w = self._basis_at(x, power=2)
        return (basis_w @ coefficients)[:, None, :]
