"""Dimensionless spectral-Galerkin formulation for the recovered rotating beam.

The reference frequency is omega_b = sqrt(E I / (rho A L**4)).
Coordinates are xi=x/L and tau=omega_b*t. Displacements are scaled by L.
The dimensionless coupled QEP is Mbar*q'' + Cbar*q' + Kbar*q = 0.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.linalg import eig, eigh

from reference.spectral_galerkin_reference import (
    BeamParameters,
    _evaluate_basis,
    _integrate,
)


@dataclass(frozen=True)
class DimensionlessScales:
    omega_ref: float
    axial_to_bending: float
    hub_radius_ratio: float

    @classmethod
    def from_parameters(cls, parameters: BeamParameters):
        parameters.validate()
        omega_ref = np.sqrt(
            parameters.E * parameters.I
            / (parameters.rho * parameters.A * parameters.L**4)
        )
        return cls(
            omega_ref=float(omega_ref),
            axial_to_bending=float(parameters.A * parameters.L**2 / parameters.I),
            hub_radius_ratio=float(parameters.hub_radius / parameters.L),
        )


class DimensionlessRotatingBeam:
    """Dimensionless Legendre/Jacobi Galerkin model of the recovered EB equations."""

    def __init__(
        self,
        omega: float,
        order: int = 16,
        parameters: BeamParameters | None = None,
        quadrature_order: int | None = None,
        basis_family: str = "legendre",
    ):
        self.parameters = parameters or BeamParameters()
        self.scales = DimensionlessScales.from_parameters(self.parameters)
        self.order = int(order)
        self.omega_physical = float(omega)
        self.omega_bar = self.omega_physical / self.scales.omega_ref
        self.basis_family = str(basis_family).lower()
        if self.order < 4:
            raise ValueError("spectral order must be at least 4")
        if self.omega_physical < 0:
            raise ValueError("omega must be nonnegative")
        if self.basis_family not in {"legendre", "jacobi"}:
            raise ValueError("basis_family must be legendre or jacobi")

        nq = quadrature_order or max(80, 4 * self.order + 24)
        xi, wi = leggauss(nq)
        self.s = 0.5 * (xi + 1.0)
        self.weights = 0.5 * wi
        self.u, self.u_s, _ = _evaluate_basis(
            self.basis_family, self.order, xi, 1.0, power=1
        )
        self.b, self.b_s, self.b_ss = _evaluate_basis(
            self.basis_family, self.order, xi, 1.0, power=2
        )
        ah = self.scales.hub_radius_ratio
        self.tension_shape = ah * (1.0 - self.s) + 0.5 * (1.0 - self.s**2)

    def coupled_matrices(self):
        """Return dimensionless Mbar, Cbar, Kbar matrices."""
        om = self.omega_bar
        w = self.weights
        Mu = _integrate(self.u, self.u, w)
        Mb = _integrate(self.b, self.b, w)
        M = np.block([
            [Mu, np.zeros_like(Mu)],
            [np.zeros_like(Mb), Mb],
        ])
        Cuv = -2.0 * om * _integrate(self.u, self.b, w)
        C = np.block([
            [np.zeros_like(Mu), Cuv],
            [-Cuv.T, np.zeros_like(Mb)],
        ])
        axial_ratio = self.scales.axial_to_bending
        Ku = (
            axial_ratio * _integrate(self.u_s, self.u_s, w)
            - om**2 * _integrate(self.u, self.u, w)
        )
        Kv = (
            _integrate(self.b_ss, self.b_ss, w)
            + om**2 * _integrate(
                self.b_s, self.b_s, w * self.tension_shape
            )
            - om**2 * _integrate(self.b, self.b, w)
        )
        K = np.block([
            [Ku, np.zeros_like(Ku)],
            [np.zeros_like(Kv), Kv],
        ])
        return M, C, K

    def out_of_plane_matrices(self):
        """Return dimensionless out-of-plane mass and stiffness matrices."""
        om = self.omega_bar
        w = self.weights
        M = _integrate(self.b, self.b, w)
        K = (
            _integrate(self.b_ss, self.b_ss, w)
            + om**2 * _integrate(
                self.b_s, self.b_s, w * self.tension_shape
            )
        )
        return M, K

    @staticmethod
    def _state_pencil(M, C, K):
        n = M.shape[0]
        zero = np.zeros((n, n))
        eye = np.eye(n)
        return (
            np.block([[zero, eye], [-K, -C]]),
            np.block([[eye, zero], [zero, M]]),
        )

    def coupled_dimensionless_frequencies(self, n_modes=8):
        M, C, K = self.coupled_matrices()
        left, right = self._state_pencil(M, C, K)
        values = eig(left, right, right=False)
        selected = np.flatnonzero(np.isfinite(values) & (values.imag > 1e-10))
        selected = selected[np.argsort(values[selected].imag)][:n_modes]
        if len(selected) < n_modes:
            raise ValueError("Insufficient positive-frequency coupled modes")
        roots = values[selected]
        scaled_real = np.abs(roots.real) / np.maximum(1.0, np.abs(roots))
        if np.max(scaled_real) > 2e-7:
            raise ValueError("Dimensionless coupled modes have nonzero real parts")
        return np.sort(roots.imag)

    def coupled_frequencies(self, n_modes=8):
        return (
            self.scales.omega_ref
            * self.coupled_dimensionless_frequencies(n_modes)
        )

    def out_of_plane_dimensionless_frequencies(self, n_modes=8):
        M, K = self.out_of_plane_matrices()
        values = eigh(K, M, eigvals_only=True)
        if np.min(values) <= 0:
            raise ValueError("Dimensionless out-of-plane stiffness is not positive")
        return np.sqrt(values[:n_modes])

    def out_of_plane_frequencies(self, n_modes=8):
        return (
            self.scales.omega_ref
            * self.out_of_plane_dimensionless_frequencies(n_modes)
        )
