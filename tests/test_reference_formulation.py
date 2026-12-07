"""
Verification tests for the independent reference formulation.

These tests confirm that the clean reconstruction matches the
mathematical model recovered from report2.pdf, including:

- hub-radius contribution
- -Omega**2 * M term in the coupled rotating stiffness
- separate out-of-plane subsystem
- classical consistent mass and Galerkin gyroscopic matrices
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "reference"))

from rotating_beam_reference import (
    CoupledElement,
    OutOfPlaneElement,
    CoupledSystem,
    OutOfPlaneSystem,
    exact_cantilever_frequency,
    hermite_shape,
    axial_shape,
    make_coupled,
    make_oop,
    DEFAULT_PROPS,
)

E, A, I, RHO, L = (
    DEFAULT_PROPS["E"],
    DEFAULT_PROPS["A"],
    DEFAULT_PROPS["I"],
    DEFAULT_PROPS["rho"],
    DEFAULT_PROPS["L"],
)


# ---------------------------------------------------------------------------
# Independent high-order integration (ground truth for element tests)
# ---------------------------------------------------------------------------

def independent_coupled_integrals(h, x_left, Omega, hub_radius=0.0, nquad=10):
    """High-order Gauss integration of all report element integrals."""
    z, wz = leggauss(nquad)
    M = np.zeros((6, 6))
    K_el = np.zeros((6, 6))
    G_raw = np.zeros((6, 6))   # without the 2*Omega factor
    S = np.zeros((6, 6))

    for zz, ww in zip(z, wz):
        s = 0.5 * h * (zz + 1)
        weight = 0.5 * h * ww
        x = x_left + s

        Nu, dNu = axial_shape(s, h)
        Nv, dNv, d2Nv = hermite_shape(s, h)

        # Embed into 6-DOF vectors
        Nu6 = np.zeros(6); Nu6[[0, 3]] = Nu
        Nv6 = np.zeros(6); Nv6[[1, 2, 4, 5]] = Nv
        dNu6 = np.zeros(6); dNu6[[0, 3]] = dNu
        dNv6 = np.zeros(6); dNv6[[1, 2, 4, 5]] = dNv
        d2Nv6 = np.zeros(6); d2Nv6[[1, 2, 4, 5]] = d2Nv

        M += RHO * A * (np.outer(Nu6, Nu6) + np.outer(Nv6, Nv6)) * weight
        K_el += (E * A * np.outer(dNu6, dNu6) + E * I * np.outer(d2Nv6, d2Nv6)) * weight
        G_raw += RHO * A * (np.outer(Nv6, Nu6) - np.outer(Nu6, Nv6)) * weight

        T = RHO * A * (hub_radius * (L - x) + 0.5 * (L**2 - x**2))
        S += T * np.outer(dNv6, dNv6) * weight

    return M, K_el, G_raw, S


def independent_oop_integrals(h, x_left, hub_radius=0.0, nquad=10):
    z, wz = leggauss(nquad)
    M = np.zeros((4, 4))
    K_el = np.zeros((4, 4))
    S = np.zeros((4, 4))

    for zz, ww in zip(z, wz):
        s = 0.5 * h * (zz + 1)
        weight = 0.5 * h * ww
        x = x_left + s
        N, dN, d2N = hermite_shape(s, h)

        M += RHO * A * np.outer(N, N) * weight
        K_el += E * I * np.outer(d2N, d2N) * weight
        T = RHO * A * (hub_radius * (L - x) + 0.5 * (L**2 - x**2))
        S += T * np.outer(dN, dN) * weight

    return M, K_el, S


# ---------------------------------------------------------------------------
# Coupled element tests
# ---------------------------------------------------------------------------

def test_coupled_mass_matches_independent_integral():
    h, x_left = 0.25, 0.3
    elem = CoupledElement(E, A, I, RHO, 0.0, h, x_left, L, hub_radius=0.0)
    M_ref, _, _, _ = independent_coupled_integrals(h, x_left, 0.0)
    np.testing.assert_allclose(elem.mass_matrix(), M_ref, rtol=1e-12, atol=1e-14)


def test_coupled_elastic_stiffness_matches_independent():
    h, x_left = 0.25, 0.3
    elem = CoupledElement(E, A, I, RHO, 0.0, h, x_left, L)
    _, K_ref, _, _ = independent_coupled_integrals(h, x_left, 0.0)
    np.testing.assert_allclose(elem.elastic_stiffness(), K_ref, rtol=1e-11, atol=1e-8)


def test_coupled_gyroscopic_matches_report_factor():
    h, x_left, Omega = 0.2, 0.4, 55.0
    elem = CoupledElement(E, A, I, RHO, Omega, h, x_left, L)
    _, _, G_raw, _ = independent_coupled_integrals(h, x_left, Omega)
    # Implementation returns already-scaled matrix (2*Omega * G_raw)
    np.testing.assert_allclose(elem.gyroscopic_matrix(), 2 * Omega * G_raw,
                               rtol=1e-12, atol=1e-14)


def test_coupled_geometric_stiffness_with_hub_radius():
    h, x_left, Omega, a = 0.2, 0.1, 80.0, 0.15
    elem = CoupledElement(E, A, I, RHO, Omega, h, x_left, L, hub_radius=a)
    _, _, _, S_ref = independent_coupled_integrals(h, x_left, Omega, hub_radius=a)
    np.testing.assert_allclose(elem.geometric_stiffness(), S_ref, rtol=1e-11, atol=1e-10)


def test_rotating_stiffness_includes_minus_omega2_mass():
    """The report term -Omega**2 * M must be present."""
    h, x_left, Omega = 0.25, 0.0, 100.0
    elem = CoupledElement(E, A, I, RHO, Omega, h, x_left, L, hub_radius=0.0)
    K_rot = elem.rotating_stiffness()
    K_el = elem.elastic_stiffness()
    S = elem.geometric_stiffness()
    M = elem.mass_matrix()
    expected = K_el + Omega**2 * (S - M)
    np.testing.assert_allclose(K_rot, expected, rtol=1e-14, atol=1e-12)


def test_coupled_element_structural_properties():
    elem = CoupledElement(E, A, I, RHO, 120.0, 0.2, 0.3, L, hub_radius=0.05)
    M = elem.mass_matrix()
    K_el = elem.elastic_stiffness()
    G = elem.gyroscopic_matrix()
    np.testing.assert_allclose(M, M.T, atol=1e-13)
    np.testing.assert_allclose(K_el, K_el.T, atol=1e-8)
    np.testing.assert_allclose(G, -G.T, atol=1e-13)
    assert np.min(np.linalg.eigvalsh(M)) > 0


# ---------------------------------------------------------------------------
# Out-of-plane element tests
# ---------------------------------------------------------------------------

def test_oop_mass_matches_independent():
    h, x_left = 0.3, 0.2
    elem = OutOfPlaneElement(E, A, I, RHO, 0.0, h, x_left, L)
    M_ref, _, _ = independent_oop_integrals(h, x_left)
    np.testing.assert_allclose(elem.mass_matrix(), M_ref, rtol=1e-12, atol=1e-14)


def test_oop_elastic_stiffness_matches_independent():
    h, x_left = 0.3, 0.2
    elem = OutOfPlaneElement(E, A, I, RHO, 0.0, h, x_left, L)
    _, K_ref, _ = independent_oop_integrals(h, x_left)
    np.testing.assert_allclose(elem.elastic_stiffness(), K_ref, rtol=1e-11, atol=1e-8)


def test_oop_geometric_stiffness_with_hub_radius():
    h, x_left, a = 0.25, 0.0, 0.12
    elem = OutOfPlaneElement(E, A, I, RHO, 50.0, h, x_left, L, hub_radius=a)
    _, _, S_ref = independent_oop_integrals(h, x_left, hub_radius=a)
    np.testing.assert_allclose(elem.geometric_stiffness(), S_ref, rtol=1e-11, atol=1e-10)


def test_oop_rotating_stiffness_has_no_mass_subtraction():
    """Out-of-plane equation is K + Omega**2*S; no -M term."""
    Omega = 90.0
    elem = OutOfPlaneElement(E, A, I, RHO, Omega, 0.2, 0.4, L, hub_radius=0.05)
    expected = elem.elastic_stiffness() + Omega**2 * elem.geometric_stiffness()
    np.testing.assert_allclose(elem.rotating_stiffness(), expected, rtol=1e-14)


# ---------------------------------------------------------------------------
# Global system / spectral tests
# ---------------------------------------------------------------------------

def test_stationary_coupled_first_frequency_converges():
    exact = exact_cantilever_frequency(1, E, I, RHO, A, L)
    errors = []
    for ne in (2, 4, 8, 16):
        sys_ = make_coupled(0.0, ne)
        f = sys_.frequencies(n_modes=1)[0]
        errors.append(abs(f - exact) / exact)
    assert errors[-1] < errors[0]
    assert errors[-1] < 2e-7


def test_stationary_oop_first_frequency_converges():
    exact = exact_cantilever_frequency(1, E, I, RHO, A, L)
    errors = []
    for ne in (2, 4, 8, 16):
        sys_ = make_oop(0.0, ne)
        f = sys_.frequencies(n_modes=1)[0]
        errors.append(abs(f - exact) / exact)
    assert errors[-1] < errors[0]
    assert errors[-1] < 2e-7


def test_hub_radius_increases_stiffness():
    """Larger hub radius raises centrifugal tension and therefore frequencies."""
    Omega = 150.0
    f0 = make_coupled(Omega, 8, hub_radius=0.0).frequencies(1)[0]
    f1 = make_coupled(Omega, 8, hub_radius=0.2).frequencies(1)[0]
    assert f1 > f0


def test_minus_omega2_mass_term_lowers_rotating_frequencies():
    """
    Relative to a pure K + Omega**2*S model, the report's -Omega**2*M term
    reduces the effective stiffness and therefore the frequencies.
    """
    Omega = 200.0
    # Reference implementation includes the term
    f_report = make_coupled(Omega, 12, hub_radius=0.0).frequencies(1)[0]

    # Manually assemble without the -M contribution for comparison
    sys_ = CoupledSystem(E, A, I, RHO, Omega, L, 12, hub_radius=0.0)
    M_full, G_full, _ = sys_.assemble()
    # Rebuild K without -Omega**2*M
    K_no_m = np.zeros_like(M_full)
    for e in range(sys_.n_elements):
        x_left = e * sys_.h
        elem = CoupledElement(E, A, I, RHO, Omega, sys_.h, x_left, L, hub_radius=0.0)
        Ke = elem.elastic_stiffness() + Omega**2 * elem.geometric_stiffness()
        gdofs = [3*e, 3*e+1, 3*e+2, 3*(e+1), 3*(e+1)+1, 3*(e+1)+2]
        for i in range(6):
            for j in range(6):
                K_no_m[gdofs[i], gdofs[j]] += Ke[i, j]
    M_bc, G_bc, K_bc = sys_.apply_bc(M_full, G_full, K_no_m)
    n = M_bc.shape[0]
    Z = np.zeros((n, n))
    Imat = np.eye(n)
    state = np.block([
        [Z, Imat],
        [-np.linalg.solve(M_bc, K_bc), -np.linalg.solve(M_bc, G_bc)]
    ])
    vals = np.linalg.eigvals(state)
    f_no_m = np.sort(np.imag(vals)[np.imag(vals) > 1e-8])[0]

    assert f_report < f_no_m


def test_root_clamp_coupled_removes_three_dofs():
    sys_ = make_coupled(0.0, 5)
    M, G, K = sys_.assemble()
    Mr, Gr, Kr = sys_.apply_bc(M, G, K)
    assert Mr.shape == (3 * 5, 3 * 5)  # 6 nodes * 3 - 3 = 15


def test_root_clamp_oop_removes_two_dofs():
    sys_ = make_oop(0.0, 5)
    M, K = sys_.assemble()
    Mr, Kr = sys_.apply_bc(M, K)
    assert Mr.shape == (2 * 5, 2 * 5)  # 6 nodes * 2 - 2 = 10
