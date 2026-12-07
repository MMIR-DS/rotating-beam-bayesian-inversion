"""
Independent reference FEM for the rotating cantilever beam
with gyroscopic effects, following the recovered report formulation.

This module deliberately does **not** import or reuse the legacy
implementation. It is intended as a clean, auditable reconstruction
of the mathematical model described in report2.pdf.

Key features relative to the legacy code
----------------------------------------
1. Hub radius `a` is a first-class parameter.
2. The report's coupled axial/in-plane stiffness includes the
   `-Omega**2 * M_uv` contribution:
       K_rot = K_elastic + Omega**2 * (S - M)
3. Separate out-of-plane (flapwise) subsystem is implemented.
4. Only classical consistent mass and classical Galerkin gyroscopic
   matrices are provided (research variants belong in a later study).

Physical configuration
----------------------
Radially mounted cantilever of length L attached to a hub of radius a.
DOF layout per node (coupled system): [u, v, theta]
Out-of-plane system: [w, phi]  (transverse displacement + rotation)

Equations of motion (report form)
---------------------------------
Coupled axial / in-plane:
    M_uv * qdd + 2*Omega * G_uv * qd + [K_uv + Omega**2*(S_uv - M_uv)] * q = 0

Out-of-plane:
    M_w  * wdd + [K_w + Omega**2 * S_w] * w = 0
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.linalg import eig, eigh


# ---------------------------------------------------------------------------
# Exact non-rotating cantilever benchmarks
# ---------------------------------------------------------------------------

def exact_cantilever_frequency(mode: int, E: float, I: float, rho: float, A: float, L: float) -> float:
    """Exact natural frequency of a non-rotating Euler-Bernoulli cantilever."""
    beta_L = np.array([
        1.87510406871196,
        4.69409113297417,
        7.85475743823761,
        10.9955407348755,
        14.1371669411541,
        17.2787595320882,
    ])
    if mode > len(beta_L):
        beta_L = np.append(beta_L, (2 * mode - 1) * np.pi / 2)
    return (beta_L[mode - 1] ** 2) * np.sqrt(E * I / (rho * A)) / (L ** 2)


# ---------------------------------------------------------------------------
# Shape-function helpers (linear axial + cubic Hermite bending)
# ---------------------------------------------------------------------------

def hermite_shape(s: float, h: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Cubic Hermite shape functions and derivatives for a beam element.

    Returns
    -------
    N : (4,)  displacement shape functions
    dN : (4,) first derivatives w.r.t. local coordinate s
    d2N : (4,) second derivatives w.r.t. s
    """
    r = s / h
    N = np.array([
        1 - 3 * r**2 + 2 * r**3,
        h * (r - 2 * r**2 + r**3),
        3 * r**2 - 2 * r**3,
        h * (-r**2 + r**3),
    ])
    dN = np.array([
        (-6 * r + 6 * r**2) / h,
        1 - 4 * r + 3 * r**2,
        (6 * r - 6 * r**2) / h,
        -2 * r + 3 * r**2,
    ])
    d2N = np.array([
        (-6 + 12 * r) / h**2,
        (-4 + 6 * r) / h,
        (6 - 12 * r) / h**2,
        (-2 + 6 * r) / h,
    ])
    return N, dN, d2N


def axial_shape(s: float, h: float) -> Tuple[np.ndarray, np.ndarray]:
    """Linear axial shape functions and derivatives."""
    r = s / h
    N = np.array([1 - r, r])
    dN = np.array([-1 / h, 1 / h])
    return N, dN


# ---------------------------------------------------------------------------
# Coupled axial / in-plane element (6 DOF)
# ---------------------------------------------------------------------------

@dataclass
class CoupledElement:
    """
    Six-DOF element: [u1, v1, theta1, u2, v2, theta2]

    Implements the report's axial–in-plane subsystem with optional hub radius.
    """
    E: float
    A: float
    I: float
    rho: float
    Omega: float
    h: float
    x_left: float          # global coordinate of left node
    L: float
    hub_radius: float = 0.0
    n_quad: int = 6

    def __post_init__(self):
        self.EA = self.E * self.A
        self.EI = self.E * self.I
        self.rhoA = self.rho * self.A

    def _centrifugal_tension(self, x: float) -> float:
        """Report expression for centrifugal axial force (without Omega**2 factor)."""
        a = self.hub_radius
        return self.rhoA * (a * (self.L - x) + 0.5 * (self.L**2 - x**2))

    def mass_matrix(self) -> np.ndarray:
        """Consistent mass matrix (classical Galerkin)."""
        h = self.h
        rhoA = self.rhoA
        M = np.zeros((6, 6))

        # Axial partition
        M_ax = rhoA * h / 6 * np.array([[2.0, 1.0], [1.0, 2.0]])
        axial = [0, 3]
        for i in range(2):
            for j in range(2):
                M[axial[i], axial[j]] = M_ax[i, j]

        # Bending partition
        M_b = rhoA * h / 420 * np.array([
            [156,   22 * h,  54,   -13 * h],
            [22 * h, 4 * h**2, 13 * h, -3 * h**2],
            [54,    13 * h,  156,  -22 * h],
            [-13 * h, -3 * h**2, -22 * h, 4 * h**2],
        ])
        bend = [1, 2, 4, 5]
        for i in range(4):
            for j in range(4):
                M[bend[i], bend[j]] = M_b[i, j]
        return M

    def elastic_stiffness(self) -> np.ndarray:
        """Axial + Euler-Bernoulli bending stiffness (no centrifugal contribution)."""
        h = self.h
        K = np.zeros((6, 6))

        K_ax = self.EA / h * np.array([[1.0, -1.0], [-1.0, 1.0]])
        axial = [0, 3]
        for i in range(2):
            for j in range(2):
                K[axial[i], axial[j]] = K_ax[i, j]

        K_b = self.EI / h**3 * np.array([
            [12,   6 * h,  -12,  6 * h],
            [6 * h, 4 * h**2, -6 * h, 2 * h**2],
            [-12, -6 * h,   12, -6 * h],
            [6 * h, 2 * h**2, -6 * h, 4 * h**2],
        ])
        bend = [1, 2, 4, 5]
        for i in range(4):
            for j in range(4):
                K[bend[i], bend[j]] = K_b[i, j]
        return K

    def geometric_stiffness(self) -> np.ndarray:
        """
        Centrifugal geometric stiffness matrix S such that the contribution
        to the equations is Omega**2 * S.

        Integrates T(x) * (dNv/ds)^T (dNv/ds) where T(x) is the tension
        expression *without* the Omega**2 factor.
        """
        h = self.h
        xi, w = leggauss(self.n_quad)
        s_pts = 0.5 * h * (xi + 1)
        w_pts = 0.5 * h * w

        S_b = np.zeros((4, 4))  # bending partition only
        for s, ws in zip(s_pts, w_pts):
            x = self.x_left + s
            T = self._centrifugal_tension(x)
            _, dN, _ = hermite_shape(s, h)
            S_b += T * np.outer(dN, dN) * ws

        S = np.zeros((6, 6))
        bend = [1, 2, 4, 5]
        for i in range(4):
            for j in range(4):
                S[bend[i], bend[j]] = S_b[i, j]
        return S

    def gyroscopic_matrix(self) -> np.ndarray:
        """
        Classical Galerkin gyroscopic matrix already scaled by 2*Omega.
        The assembled equations therefore use G directly (no extra factor).
        """
        h = self.h
        rhoA = self.rhoA
        Om = self.Omega
        G = np.zeros((6, 6))

        # Coefficients from exact integration of linear axial * cubic Hermite
        G_uv = -2 * rhoA * Om * h * np.array([
            [7 / 20,  h / 20,  3 / 20, -h / 30],
            [3 / 20,  h / 30,  7 / 20, -h / 20],
        ])
        axial, bend = [0, 3], [1, 2, 4, 5]
        for i in range(2):
            for j in range(4):
                G[axial[i], bend[j]] = G_uv[i, j]
                G[bend[j], axial[i]] = -G_uv[i, j]
        return G

    def rotating_stiffness(self) -> np.ndarray:
        """
        Full report rotating stiffness for the coupled system:
            K_rot = K_elastic + Omega**2 * (S - M)
        """
        K_el = self.elastic_stiffness()
        S = self.geometric_stiffness()
        M = self.mass_matrix()
        return K_el + self.Omega**2 * (S - M)


# ---------------------------------------------------------------------------
# Out-of-plane (flapwise) element (4 DOF)
# ---------------------------------------------------------------------------

@dataclass
class OutOfPlaneElement:
    """
    Four-DOF element: [w1, phi1, w2, phi2]

    Implements the report's separate out-of-plane subsystem.
    """
    E: float
    A: float
    I: float
    rho: float
    Omega: float
    h: float
    x_left: float
    L: float
    hub_radius: float = 0.0
    n_quad: int = 6

    def __post_init__(self):
        self.EI = self.E * self.I
        self.rhoA = self.rho * self.A

    def _centrifugal_tension(self, x: float) -> float:
        a = self.hub_radius
        return self.rhoA * (a * (self.L - x) + 0.5 * (self.L**2 - x**2))

    def mass_matrix(self) -> np.ndarray:
        """Consistent mass matrix for Hermite beam element."""
        h = self.h
        rhoA = self.rhoA
        return rhoA * h / 420 * np.array([
            [156,   22 * h,  54,   -13 * h],
            [22 * h, 4 * h**2, 13 * h, -3 * h**2],
            [54,    13 * h,  156,  -22 * h],
            [-13 * h, -3 * h**2, -22 * h, 4 * h**2],
        ])

    def elastic_stiffness(self) -> np.ndarray:
        h = self.h
        return self.EI / h**3 * np.array([
            [12,   6 * h,  -12,  6 * h],
            [6 * h, 4 * h**2, -6 * h, 2 * h**2],
            [-12, -6 * h,   12, -6 * h],
            [6 * h, 2 * h**2, -6 * h, 4 * h**2],
        ])

    def geometric_stiffness(self) -> np.ndarray:
        h = self.h
        xi, w = leggauss(self.n_quad)
        s_pts = 0.5 * h * (xi + 1)
        w_pts = 0.5 * h * w

        S = np.zeros((4, 4))
        for s, ws in zip(s_pts, w_pts):
            x = self.x_left + s
            T = self._centrifugal_tension(x)
            _, dN, _ = hermite_shape(s, h)
            S += T * np.outer(dN, dN) * ws
        return S

    def rotating_stiffness(self) -> np.ndarray:
        """K_w + Omega**2 * S_w  (no mass subtraction for out-of-plane)."""
        return self.elastic_stiffness() + self.Omega**2 * self.geometric_stiffness()


# ---------------------------------------------------------------------------
# Global assemblies
# ---------------------------------------------------------------------------

@dataclass
class CoupledSystem:
    """Global axial / in-plane FEM assembly with report formulation."""
    E: float
    A: float
    I: float
    rho: float
    Omega: float
    L: float
    n_elements: int
    hub_radius: float = 0.0

    def __post_init__(self):
        self.h = self.L / self.n_elements
        self.n_nodes = self.n_elements + 1
        self.n_dofs = 3 * self.n_nodes

    def assemble(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return full (pre-BC) M, G, K_rot matrices."""
        ndof = self.n_dofs
        M = np.zeros((ndof, ndof))
        G = np.zeros((ndof, ndof))
        K = np.zeros((ndof, ndof))

        for e in range(self.n_elements):
            x_left = e * self.h
            elem = CoupledElement(
                self.E, self.A, self.I, self.rho, self.Omega,
                self.h, x_left, self.L, hub_radius=self.hub_radius
            )
            Me = elem.mass_matrix()
            Ge = elem.gyroscopic_matrix()
            Ke = elem.rotating_stiffness()

            gdofs = [3 * e, 3 * e + 1, 3 * e + 2,
                     3 * (e + 1), 3 * (e + 1) + 1, 3 * (e + 1) + 2]
            for i in range(6):
                for j in range(6):
                    M[gdofs[i], gdofs[j]] += Me[i, j]
                    G[gdofs[i], gdofs[j]] += Ge[i, j]
                    K[gdofs[i], gdofs[j]] += Ke[i, j]
        return M, G, K

    def apply_bc(self, M, G, K):
        """Clamp root node (remove DOFs 0,1,2)."""
        free = list(range(3, self.n_dofs))
        return M[np.ix_(free, free)], G[np.ix_(free, free)], K[np.ix_(free, free)]

    def eigenvalues(self) -> np.ndarray:
        """
        Return the full state-space spectrum after numerical quality checks.

        The model is conservative. Materially nonzero real parts, non-oscillatory
        eigenvalues, poor quadratic eigenpair residuals, or missing conjugate
        partners are rejected rather than silently reported as frequencies.
        """
        M, G, K = self.assemble()
        M, G, K = self.apply_bc(M, G, K)
        n = M.shape[0]
        Z = np.zeros((n, n))
        identity = np.eye(n)
        state = np.block([
            [Z, identity],
            [-np.linalg.solve(M, K), -np.linalg.solve(M, G)]
        ])
        values, vectors = eig(state, right=True)

        tolerance = 1e-8
        scaled_real_parts = np.abs(values.real) / np.maximum(1.0, np.abs(values))
        if np.max(scaled_real_parts) > tolerance:
            raise ValueError(
                "Spectrum contains materially nonzero real parts; "
                "do not interpret this case as stable natural frequencies."
            )

        scaled_imag_parts = np.abs(values.imag) / np.maximum(1.0, np.abs(values))
        if np.any(scaled_imag_parts <= tolerance):
            raise ValueError(
                "Spectrum contains non-oscillatory or near-zero eigenvalues."
            )

        residuals = []
        for j, lam in enumerate(values):
            q = vectors[:n, j]
            residual = (lam**2 * M + lam * G + K) @ q
            denominator = (
                abs(lam)**2 * np.linalg.norm(M)
                + abs(lam) * np.linalg.norm(G)
                + np.linalg.norm(K)
            ) * np.linalg.norm(q)
            residuals.append(
                np.linalg.norm(residual) / max(denominator, np.finfo(float).tiny)
            )
        if np.max(residuals) > tolerance:
            raise ValueError("State-space eigenpair residual exceeds tolerance.")

        pair_errors = [
            np.min(np.abs(values - np.conjugate(lam))) / max(1.0, abs(lam))
            for lam in values
        ]
        if np.max(pair_errors) > tolerance:
            raise ValueError("Spectrum does not satisfy conjugate-pair symmetry.")

        positive = np.count_nonzero(values.imag > 0)
        negative = np.count_nonzero(values.imag < 0)
        if positive != negative:
            raise ValueError("Positive/negative imaginary eigenvalue counts differ.")

        return values

    def frequencies(self, n_modes: int = 6) -> np.ndarray:
        """Return positive natural frequencies only after spectral checks pass."""
        values = self.eigenvalues()
        positive = np.sort(values.imag[values.imag > 0])
        if len(positive) < n_modes:
            raise ValueError(
                f"Requested {n_modes} modes, but only {len(positive)} "
                "positive-frequency modes were found."
            )
        return positive[:n_modes]


@dataclass
class OutOfPlaneSystem:
    """Global out-of-plane FEM assembly."""
    E: float
    A: float
    I: float
    rho: float
    Omega: float
    L: float
    n_elements: int
    hub_radius: float = 0.0

    def __post_init__(self):
        self.h = self.L / self.n_elements
        self.n_nodes = self.n_elements + 1
        self.n_dofs = 2 * self.n_nodes

    def assemble(self) -> Tuple[np.ndarray, np.ndarray]:
        ndof = self.n_dofs
        M = np.zeros((ndof, ndof))
        K = np.zeros((ndof, ndof))

        for e in range(self.n_elements):
            x_left = e * self.h
            elem = OutOfPlaneElement(
                self.E, self.A, self.I, self.rho, self.Omega,
                self.h, x_left, self.L, hub_radius=self.hub_radius
            )
            Me = elem.mass_matrix()
            Ke = elem.rotating_stiffness()

            gdofs = [2 * e, 2 * e + 1, 2 * (e + 1), 2 * (e + 1) + 1]
            for i in range(4):
                for j in range(4):
                    M[gdofs[i], gdofs[j]] += Me[i, j]
                    K[gdofs[i], gdofs[j]] += Ke[i, j]
        return M, K

    def apply_bc(self, M, K):
        free = list(range(2, self.n_dofs))
        return M[np.ix_(free, free)], K[np.ix_(free, free)]

    def frequencies(self, n_modes: int = 6) -> np.ndarray:
        """
        Return out-of-plane natural frequencies after checking stiffness spectrum.

        Tiny negative eigenvalues attributable to round-off are clipped to zero;
        materially negative eigenvalues are reported as a stability/model issue.
        """
        M, K = self.assemble()
        M, K = self.apply_bc(M, K)
        # Standard generalized eigenproblem (no gyroscopic term)
        values = eigh(K, M, eigvals_only=True)
        tolerance = 1e-10
        scale = max(1.0, float(np.max(np.abs(values))))
        if np.min(values) < -tolerance * scale:
            raise ValueError(
                "Out-of-plane stiffness has materially negative eigenvalues."
            )
        frequencies = np.sqrt(np.maximum(values, 0.0))
        if len(frequencies) < n_modes:
            raise ValueError(
                f"Requested {n_modes} modes, but only {len(frequencies)} "
                "out-of-plane modes were found."
            )
        return frequencies[:n_modes]


# ---------------------------------------------------------------------------
# Convenience factory with standard material properties used in the project
# ---------------------------------------------------------------------------

DEFAULT_PROPS = dict(E=200e9, A=1e-3, I=1e-6, rho=7850.0, L=1.0)


def make_coupled(Omega: float, n_elements: int, hub_radius: float = 0.0, **kwargs) -> CoupledSystem:
    props = {**DEFAULT_PROPS, **kwargs}
    return CoupledSystem(
        E=props["E"], A=props["A"], I=props["I"], rho=props["rho"],
        Omega=Omega, L=props["L"], n_elements=n_elements, hub_radius=hub_radius
    )


def make_oop(Omega: float, n_elements: int, hub_radius: float = 0.0, **kwargs) -> OutOfPlaneSystem:
    props = {**DEFAULT_PROPS, **kwargs}
    return OutOfPlaneSystem(
        E=props["E"], A=props["A"], I=props["I"], rho=props["rho"],
        Omega=Omega, L=props["L"], n_elements=n_elements, hub_radius=hub_radius
    )
