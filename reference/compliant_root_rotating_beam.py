"""Dimensionless rotating-beam model with a compliant, damped root.

This is a separate model-form extension. The recovered clamped, undamped
reference model is not modified. The coupled axial/in-plane and separate out-of-plane subsystems are both
implemented. The same transverse/rotational support stiffnesses are assumed
for both bending planes (isotropic root support). For a clamped-reference
order p, the unconstrained basis uses p+1 axial and p+2 bending polynomials;
a rigid-root penalty then spans the same finite-dimensional subspaces.

Root springs are represented by boundary energy terms. A common Kelvin-Voigt
support relaxation time multiplies the root-spring stiffness matrix to form
the associated root dashpot matrix. It is a controlled nuisance model, not a
claim that all physical damping is concentrated at the root.
"""
from __future__ import annotations

import numpy as np
from numpy.polynomial.legendre import leggauss, legval, legder
from scipy.linalg import eig

from reference.identifiability import DimensionlessParameterization


def _free_legendre_basis(order: int, xi: np.ndarray):
    """Legendre trial functions with no essential root constraints.

    Returns values and first/second derivatives with respect to s=(xi+1)/2 in [0,1].
    The unconstrained basis is necessary because finite root springs permit
    nonzero axial/transverse displacement and nonzero bending slope at xi=-1.
    """
    values = np.empty((xi.size, order))
    first = np.empty_like(values)
    second = np.empty_like(values)
    endpoint_values = np.empty(order)
    endpoint_first = np.empty(order)
    for j in range(order):
        coeff = np.zeros(j + 1)
        coeff[-1] = 1.0
        d1 = legder(coeff)
        d2 = legder(coeff, 2)
        values[:, j] = legval(xi, coeff)
        first[:, j] = 2.0 * legval(xi, d1)
        second[:, j] = 4.0 * legval(xi, d2)
        endpoint_values[j] = legval(-1.0, coeff)
        endpoint_first[j] = 2.0 * legval(-1.0, d1)
    return values, first, second, endpoint_values, endpoint_first


def _integrate(left, right, weights):
    return left.T @ (weights[:, None] * right)


class DimensionlessCompliantRootBeam:
    """Dimensionless EB model with compliant root for both bending subsystems.

    Parameters
    ----------
    theta : [log(omega_b), hub_radius_ratio, alpha]
        Same dimensionless parameterization as Stage 4A/4B.
    root_axial_ratio : k_u L/(E A)
        Dimensionless axial root spring stiffness relative to axial beam
        stiffness. Its contribution to the globally bending-scaled QEP is
        alpha**2 * root_axial_ratio.
    root_transverse_ratio : k_v L**3/(E I)
        Dimensionless transverse root translation stiffness, shared by both bending planes.
    root_rotation_ratio : k_theta L/(E I)
        Dimensionless root rotation stiffness, shared by both bending planes.
    root_relaxation_time : c_i/k_i [s]
        Common physical Kelvin-Voigt support relaxation time in seconds. Its
        dimensionless value is omega_b * root_relaxation_time, so the damping
        matrix is omega_b * root_relaxation_time * K_root.
    """

    def __init__(
        self,
        theta,
        omega_bar: float,
        order: int = 16,
        root_axial_ratio: float = 1.0e3,
        root_transverse_ratio: float = 1.0e3,
        root_rotation_ratio: float = 1.0e3,
        root_relaxation_time: float = 0.0,
    ):
        self.parameters = DimensionlessParameterization.from_vector(theta)
        self.parameters.validate()
        self.omega_bar = float(omega_bar)
        self.order = int(order)
        self.root_axial_ratio = float(root_axial_ratio)
        self.root_transverse_ratio = float(root_transverse_ratio)
        self.root_rotation_ratio = float(root_rotation_ratio)
        self.root_relaxation_time = float(root_relaxation_time)
        if not np.isfinite(self.omega_bar) or self.omega_bar < 0:
            raise ValueError("omega_bar must be finite and nonnegative")
        if self.order < 4:
            raise ValueError("order must be at least 4")
        stiffnesses = (
            self.root_axial_ratio,
            self.root_transverse_ratio,
            self.root_rotation_ratio,
        )
        if any(not np.isfinite(value) or value <= 0 for value in stiffnesses):
            raise ValueError("all root spring stiffness ratios must be positive")
        if not np.isfinite(self.root_relaxation_time) or self.root_relaxation_time < 0:
            raise ValueError("root_relaxation_time must be finite and nonnegative")

        xi, wi = leggauss(max(80, 4 * self.order + 24))
        self.s = 0.5 * (xi + 1.0)
        self.weights = 0.5 * wi
        # To make the infinite-spring subspace match the clamped reference
        # at the same polynomial order p, the free axial basis needs p+1
        # polynomials (one root constraint) and the free bending basis p+2
        # polynomials (two root constraints).
        self.order_u = self.order + 1
        self.order_v = self.order + 2
        (
            self.u, self.u_xi, _,
            self.u_root, _,
        ) = _free_legendre_basis(self.order_u, xi)
        (
            self.v, self.v_xi, self.v_xixi,
            self.v_root, self.v_slope_root,
        ) = _free_legendre_basis(self.order_v, xi)
        self.tension_shape = (
            self.parameters.hub_radius_ratio * (1.0 - self.s)
            + 0.5 * (1.0 - self.s**2)
        )

    def matrices(self):
        """Return M, C_gyro, C_root, K, K_elastic and K_root matrices."""
        alpha = self.parameters.alpha
        om = self.omega_bar
        w = self.weights
        nu, nv = self.order_u, self.order_v

        Mu = _integrate(self.u, self.u, w)
        Mv = _integrate(self.v, self.v, w)
        M = np.block([
            [Mu, np.zeros((nu, nv))],
            [np.zeros((nv, nu)), Mv],
        ])

        Cuv = -2.0 * om * _integrate(self.u, self.v, w)
        Cgyro = np.block([
            [np.zeros_like(Mu), Cuv],
            [-Cuv.T, np.zeros_like(Mv)],
        ])

        Ku_elastic = alpha**2 * _integrate(self.u_xi, self.u_xi, w)
        Kv_elastic = _integrate(self.v_xixi, self.v_xixi, w)
        Kbeam_elastic = np.block([
            [Ku_elastic, np.zeros((nu, nv))],
            [np.zeros((nv, nu)), Kv_elastic],
        ])

        Ku_geo = -om**2 * Mu
        Kv_geo = (
            om**2 * _integrate(
                self.v_xi, self.v_xi, w * self.tension_shape
            )
            - om**2 * Mv
        )
        Kgeo = np.block([
            [Ku_geo, np.zeros((nu, nv))],
            [np.zeros((nv, nu)), Kv_geo],
        ])

        Kroot_u = alpha**2 * self.root_axial_ratio * np.outer(
            self.u_root, self.u_root
        )
        Kroot_v = (
            self.root_transverse_ratio * np.outer(self.v_root, self.v_root)
            + self.root_rotation_ratio * np.outer(
                self.v_slope_root, self.v_slope_root
            )
        )
        Kroot = np.block([
            [Kroot_u, np.zeros((nu, nv))],
            [np.zeros((nv, nu)), Kroot_v],
        ])
        K_elastic = Kbeam_elastic + Kroot
        K = K_elastic + Kgeo
        Croot = self.parameters.omega_b * self.root_relaxation_time * Kroot
        return {
            "M": M,
            "C_gyro": Cgyro,
            "C_root": Croot,
            "C": Cgyro + Croot,
            "K": K,
            "K_elastic": K_elastic,
            "K_root": Kroot,
            "K_geometric": Kgeo,
        }


    def out_of_plane_matrices(self):
        """Return M, C_root, K, K_elastic and K_root for out-of-plane bending.

        The transverse and rotational root stiffness ratios are shared with
        the in-plane subsystem, representing an isotropic support assumption.
        """
        om = self.omega_bar
        w = self.weights
        M = _integrate(self.v, self.v, w)
        Kbeam = _integrate(self.v_xixi, self.v_xixi, w)
        Kgeo = om**2 * _integrate(
            self.v_xi, self.v_xi, w * self.tension_shape
        )
        Kroot = (
            self.root_transverse_ratio * np.outer(self.v_root, self.v_root)
            + self.root_rotation_ratio * np.outer(
                self.v_slope_root, self.v_slope_root
            )
        )
        K_elastic = Kbeam + Kroot
        K = K_elastic + Kgeo
        Croot = self.parameters.omega_b * self.root_relaxation_time * Kroot
        return {
            "M": M,
            "C_root": Croot,
            "C": Croot,
            "K": K,
            "K_elastic": K_elastic,
            "K_root": Kroot,
            "K_geometric": Kgeo,
        }

    def out_of_plane_eigenpairs(
        self, n_modes: int = 6, stability_tolerance: float = 2e-7
    ):
        """Solve the damped out-of-plane QEP and return positive-imaginary roots."""
        if n_modes < 1:
            raise ValueError("n_modes must be positive")
        matrices = self.out_of_plane_matrices()
        left, right = self._state_pencil(
            matrices["M"], matrices["C"], matrices["K"]
        )
        values, vectors = eig(left, right, right=True)
        positive = np.flatnonzero(
            np.isfinite(values) & (values.imag > 1e-9)
        )
        positive = positive[np.argsort(values[positive].imag)][:n_modes]
        if positive.size < n_modes:
            raise RuntimeError("out-of-plane damped QEP returned too few modes")
        roots = values[positive]
        finite_values = values[np.isfinite(values)]
        scaled_growth = finite_values.real / np.maximum(1.0, np.abs(finite_values))
        if float(np.max(scaled_growth)) > stability_tolerance:
            raise RuntimeError("out-of-plane QEP has an unstable growing mode")
        modes = vectors[:matrices["M"].shape[0], positive].copy()
        modal_mass = np.real(
            np.diag(modes.conj().T @ matrices["M"] @ modes)
        )
        if np.any(modal_mass <= 0):
            raise RuntimeError("out-of-plane QEP returned nonpositive modal mass")
        modes /= np.sqrt(modal_mass)[None, :]
        return {
            "eigenvalues": roots,
            "frequencies": roots.imag.copy(),
            "decay_rates": -roots.real,
            "damping_ratios": -roots.real / np.abs(roots),
            "modes": modes,
            "matrices": matrices,
        }


    def evaluate_coupled_mode_shapes(self, x, coefficients):
        """Evaluate supplied coupled [axial, in-plane] modal columns at x/L.

        Returns a complex array with shape (n_points, 2, n_modes), where the
        second axis is [u, v]. Column order and phase are preserved.
        """
        positions = np.atleast_1d(np.asarray(x, dtype=float))
        if positions.ndim != 1 or np.any(~np.isfinite(positions)):
            raise ValueError("x must be a finite one-dimensional position array")
        if np.any(positions < 0.0) or np.any(positions > 1.0):
            raise ValueError("dimensionless positions x/L must lie in [0,1]")
        modes = np.asarray(coefficients, dtype=complex)
        if modes.ndim == 1:
            modes = modes[:, None]
        expected = self.order_u + self.order_v
        if modes.ndim != 2 or modes.shape[0] != expected:
            raise ValueError("coupled coefficient rows must match the model DOF count")
        xi = 2.0 * positions - 1.0
        u_basis = _free_legendre_basis(self.order_u, xi)[0]
        v_basis = _free_legendre_basis(self.order_v, xi)[0]
        u = u_basis @ modes[:self.order_u, :]
        v = v_basis @ modes[self.order_u:, :]
        return np.stack((u, v), axis=1)

    def evaluate_out_of_plane_mode_shapes(self, x, coefficients):
        """Evaluate supplied out-of-plane modal columns at dimensionless x/L."""
        positions = np.atleast_1d(np.asarray(x, dtype=float))
        if positions.ndim != 1 or np.any(~np.isfinite(positions)):
            raise ValueError("x must be a finite one-dimensional position array")
        if np.any(positions < 0.0) or np.any(positions > 1.0):
            raise ValueError("dimensionless positions x/L must lie in [0,1]")
        modes = np.asarray(coefficients, dtype=complex)
        if modes.ndim == 1:
            modes = modes[:, None]
        if modes.ndim != 2 or modes.shape[0] != self.order_v:
            raise ValueError("out-of-plane coefficient rows must match bending DOFs")
        xi = 2.0 * positions - 1.0
        basis = _free_legendre_basis(self.order_v, xi)[0]
        return basis @ modes

    @staticmethod
    def _state_pencil(M, C, K):
        n = M.shape[0]
        zero = np.zeros((n, n))
        eye = np.eye(n)
        return (
            np.block([[zero, eye], [-K, -C]]),
            np.block([[eye, zero], [zero, M]]),
        )

    def eigenpairs(self, n_modes: int = 6, stability_tolerance: float = 2e-7):
        """Solve the damped gyroscopic QEP and return positive-imaginary roots."""
        if n_modes < 1:
            raise ValueError("n_modes must be positive")
        matrices = self.matrices()
        left, right = self._state_pencil(
            matrices["M"], matrices["C"], matrices["K"]
        )
        values, vectors = eig(left, right, right=True)
        positive = np.flatnonzero(
            np.isfinite(values) & (values.imag > 1e-9)
        )
        positive = positive[np.argsort(values[positive].imag)][:n_modes]
        if positive.size < n_modes:
            raise RuntimeError("damped QEP returned too few positive-frequency modes")
        roots = values[positive]
        finite_values = values[np.isfinite(values)]
        scaled_growth = finite_values.real / np.maximum(1.0, np.abs(finite_values))
        if float(np.max(scaled_growth)) > stability_tolerance:
            raise RuntimeError("compliant-root QEP has an unstable growing mode")
        modes = vectors[:matrices["M"].shape[0], positive].copy()
        modal_mass = np.real(
            np.diag(modes.conj().T @ matrices["M"] @ modes)
        )
        if np.any(modal_mass <= 0):
            raise RuntimeError("damped QEP returned nonpositive modal mass")
        modes /= np.sqrt(modal_mass)[None, :]
        return {
            "eigenvalues": roots,
            "frequencies": roots.imag.copy(),
            "decay_rates": -roots.real,
            "damping_ratios": -roots.real / np.abs(roots),
            "modes": modes,
            "matrices": matrices,
        }
