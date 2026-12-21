"""Taylor-series characteristic determinant for the coupled axial/in-plane EB subsystem.

The continuum equations are derived from the repository's coupled weak form:
alpha^2 U'' + p U + 2 i Omega nu V = 0,
V'''' - Omega^2 (T V')' - p V + 2 i Omega nu U = 0.
The implementation evaluates the exact 3x3 clamped-root/free-tip determinant
through convergent Taylor series. It is an analytic-series evaluation, not a
finite elementary closed form. Banerjee & Kennedy (2014), JSV 333, 7299-7312,
is close prior work; no novelty claim is made here.
"""
from __future__ import annotations

import math

import numpy as np


def _falling_factorial(value: int, order: int) -> int:
    """Return value!/(value-order)!, or zero when the derivative vanishes."""
    if value < order:
        return 0
    return math.factorial(value) // math.factorial(value - order)


def _fundamental_series(
    alpha: float,
    omega_bar: float,
    nu: float,
    hub_radius_ratio: float,
    n_terms: int,
    solution_index: int,
) -> np.ndarray:
    """Taylor coefficients for one of the three root-admissible solutions."""
    p = nu**2 + omega_bar**2
    t0 = hub_radius_ratio + 0.5
    t1 = -hub_radius_ratio
    t2 = -0.5
    coefficients = np.zeros(n_terms, dtype=float)

    # Initial derivatives at xi=0:
    # phi_1: (0,1,0,-p/alpha^2,0,0)
    # phi_2: (0,0,0,0,1,0)
    # phi_3: (0,0,0,0,0,1).
    if solution_index == 0:
        coefficients[1] = 1.0
        coefficients[3] = -p / (6.0 * alpha**2)
    elif solution_index == 1:
        coefficients[4] = 1.0 / math.factorial(4)
    elif solution_index == 2:
        coefficients[5] = 1.0 / math.factorial(5)
    else:
        raise ValueError("solution_index must be 0, 1, or 2")

    constant = (nu**2 - omega_bar**2) ** 2
    for k in range(n_terms - 6):
        # Coefficient of xi^k in the sixth-order scalar ODE:
        # alpha^2 U^(6) + (p-alpha^2 O^2 T)U^(4)
        # -alpha^2 O^2 T' U''' - p(alpha^2+O^2 T)U''
        # -p O^2 T' U' -(nu^2-O^2)^2 U = 0,
        # T=t0+t1*xi+t2*xi^2.
        remainder = p * _falling_factorial(k + 4, 4) * coefficients[k + 4]
        remainder -= alpha**2 * omega_bar**2 * (
            t0 * _falling_factorial(k + 4, 4) * coefficients[k + 4]
            + t1 * _falling_factorial(k + 3, 4) * coefficients[k + 3]
            + t2 * _falling_factorial(k + 2, 4) * coefficients[k + 2]
        )
        remainder -= alpha**2 * omega_bar**2 * (
            t1 * _falling_factorial(k + 3, 3) * coefficients[k + 3]
            + 2.0 * t2 * _falling_factorial(k + 2, 3) * coefficients[k + 2]
        )
        remainder -= p * alpha**2 * _falling_factorial(k + 2, 2) * coefficients[k + 2]
        remainder -= p * omega_bar**2 * (
            t0 * _falling_factorial(k + 2, 2) * coefficients[k + 2]
            + t1 * _falling_factorial(k + 1, 2) * coefficients[k + 1]
            + t2 * _falling_factorial(k, 2) * coefficients[k]
        )
        remainder -= p * omega_bar**2 * (
            t1 * _falling_factorial(k + 1, 1) * coefficients[k + 1]
            + 2.0 * t2 * _falling_factorial(k, 1) * coefficients[k]
        )
        remainder -= constant * coefficients[k]
        leading = alpha**2 * _falling_factorial(k + 6, 6)
        coefficients[k + 6] = -remainder / leading

    if np.any(~np.isfinite(coefficients)):
        raise FloatingPointError("Taylor recurrence produced non-finite coefficients")
    return coefficients


def _series_derivative_at_one(coefficients: np.ndarray, order: int) -> float:
    return float(sum(
        _falling_factorial(n, order) * coefficients[n]
        for n in range(order, coefficients.size)
    ))


def characteristic_matrix(
    nu: float,
    omega_bar: float,
    alpha: float,
    hub_radius_ratio: float,
    n_terms: int = 60,
) -> np.ndarray:
    """Return the 3x3 free-tip boundary matrix for the three root solutions.

    Valid for alpha>0, omega_bar>0 and nu>0. The columns correspond to the
    three independent solutions satisfying U(0)=V(0)=V'(0)=0. Rows enforce
    U'(1)=0, W''(1)=0 and W'''(1)=0, where W=alpha^2 U''+p U.
    """
    values = (nu, omega_bar, alpha, hub_radius_ratio)
    if any(not np.isfinite(value) for value in values):
        raise ValueError("all parameters must be finite")
    if alpha <= 0 or omega_bar <= 0 or nu <= 0 or hub_radius_ratio < 0:
        raise ValueError("require alpha>0, omega_bar>0, nu>0, and hub ratio>=0")
    if not isinstance(n_terms, int) or n_terms < 12:
        raise ValueError("n_terms must be an integer >=12")

    p = nu**2 + omega_bar**2
    boundary_columns = []
    for solution_index in range(3):
        coefficients = _fundamental_series(
            alpha, omega_bar, nu, hub_radius_ratio, n_terms, solution_index
        )
        u1 = _series_derivative_at_one(coefficients, 1)
        u2 = _series_derivative_at_one(coefficients, 2)
        u3 = _series_derivative_at_one(coefficients, 3)
        u4 = _series_derivative_at_one(coefficients, 4)
        u5 = _series_derivative_at_one(coefficients, 5)
        w2 = alpha**2 * u4 + p * u2
        w3 = alpha**2 * u5 + p * u3
        boundary_columns.append((u1, w2, w3))
    return np.asarray(boundary_columns, dtype=float).T


def characteristic_determinant(
    nu: float,
    omega_bar: float,
    alpha: float,
    hub_radius_ratio: float,
    n_terms: int = 60,
) -> float:
    """Return a column-scaled determinant with the same zeros as det(B)."""
    matrix = characteristic_matrix(
        nu, omega_bar, alpha, hub_radius_ratio, n_terms=n_terms
    )
    column_norms = np.linalg.norm(matrix, axis=0)
    if np.any(~np.isfinite(column_norms)) or np.any(column_norms <= np.finfo(float).tiny):
        raise FloatingPointError("characteristic boundary matrix is singularly scaled")
    return float(np.linalg.det(matrix / column_norms[None, :]))
