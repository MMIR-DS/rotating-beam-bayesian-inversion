"""Timoshenko spectral-Galerkin model-form comparator for out-of-plane bending.

This is a deliberate model-form extension, not part of the recovered report
baseline. It includes transverse shear deformation and rotary inertia. For
rotating cases it includes the recovered centrifugal tension geometric term;
it does not claim to be a complete rotating Timoshenko rotor theory.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.linalg import eigh

from reference.spectral_galerkin_reference import _integrate, _legendre_basis


@dataclass(frozen=True)
class TimoshenkoParameters:
    E: float = 200e9
    A: float = 1e-3
    I: float = 1e-6
    rho: float = 7850.0
    L: float = 1.0
    hub_radius: float = 0.0
    poisson_ratio: float = 0.3
    shear_correction: float = 5.0 / 6.0

    def validate(self):
        if min(self.E, self.A, self.I, self.rho, self.L) <= 0:
            raise ValueError("E, A, I, rho and L must be positive.")
        if self.hub_radius < 0:
            raise ValueError("hub_radius must be nonnegative.")
        if not (-1.0 < self.poisson_ratio < 0.5):
            raise ValueError("poisson_ratio must lie between -1 and 0.5.")
        if not (0.0 < self.shear_correction <= 1.0):
            raise ValueError("shear_correction must lie in (0, 1].")


class TimoshenkoSpectralBeam:
    """Out-of-plane Timoshenko model using global Legendre trial functions."""

    def __init__(self, omega: float, order: int = 16,
                 parameters: TimoshenkoParameters | None = None,
                 quadrature_order: int | None = None):
        self.omega = float(omega)
        self.order = int(order)
        self.p = parameters or TimoshenkoParameters()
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
        self.rhoI = self.p.rho * self.p.I
        self.G = self.p.E / (2.0 * (1.0 + self.p.poisson_ratio))
        self.kGA = self.p.shear_correction * self.G * self.p.A
        self.T0 = self.rhoA * (
            self.p.hub_radius * (self.p.L - self.x)
            + 0.5 * (self.p.L**2 - self.x**2)
        )

        self.w, self.w_x, _ = _legendre_basis(
            self.order, xi, self.p.L, power=2
        )
        self.theta, self.theta_x, _ = _legendre_basis(
            self.order, xi, self.p.L, power=1
        )

    def matrices(self):
        """Return symmetric mass and stiffness matrices."""
        p, om, wt = self.p, self.omega, self.weights
        M_w = self.rhoA * _integrate(self.w, self.w, wt)
        M_theta = self.rhoI * _integrate(self.theta, self.theta, wt)
        M = np.block([
            [M_w, np.zeros_like(M_w)],
            [np.zeros_like(M_theta), M_theta],
        ])

        K_ww = (
            self.kGA * _integrate(self.w_x, self.w_x, wt)
            + om**2 * _integrate(self.w_x, self.w_x, wt * self.T0)
        )
        K_wt = -self.kGA * _integrate(self.w_x, self.theta, wt)
        K_tt = (
            p.E * p.I * _integrate(self.theta_x, self.theta_x, wt)
            + self.kGA * _integrate(self.theta, self.theta, wt)
        )
        K = np.block([
            [K_ww, K_wt],
            [K_wt.T, K_tt],
        ])
        return M, K

    def frequencies(self, n_modes=6):
        M, K = self.matrices()
        values = eigh(K, M, eigvals_only=True)
        if np.min(values) <= 0:
            raise ValueError("Timoshenko stiffness spectrum is not positive.")
        if len(values) < n_modes:
            raise ValueError("Insufficient Timoshenko modes.")
        return np.sqrt(values[:n_modes])
