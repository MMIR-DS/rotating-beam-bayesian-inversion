"""Independent verification tests for rotating_blade_fem_updated.py.

These tests do not modify the source implementation. They independently
integrate the report's element expressions and check the existing a=0,
axial/in-plane implementation. Known formulation gaps are documented as
explicit expected discrepancies rather than silently treated as passes.
Run: python -m pytest -q tests/test_rotating_beam_verification.py
"""
import sys
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "original"))

from rotating_blade_fem_updated import (
    RotatingBladeElement,
    RotatingBladeFEM,
    exact_cantilever_frequency,
)

E, A, RHO, I, L = 200e9, 1e-3, 7850.0, 1e-6, 1.0


def shape_vectors(s, h):
    """Independent linear axial and cubic-Hermite bending shape vectors."""
    r = s / h
    Nu = np.zeros(6)
    Nu[[0, 3]] = [1-r, r]
    Nv = np.zeros(6)
    Nv[[1, 2, 4, 5]] = [
        1-3*r**2+2*r**3, h*(r-2*r**2+r**3),
        3*r**2-2*r**3, h*(-r**2+r**3),
    ]
    dNv = np.zeros(6)
    dNv[[1, 2, 4, 5]] = [
        (-6*r+6*r**2)/h, 1-4*r+3*r**2,
        (6*r-6*r**2)/h, -2*r+3*r**2,
    ]
    d2Nv = np.zeros(6)
    d2Nv[[1, 2, 4, 5]] = [
        (-6+12*r)/h**2, (-4+6*r)/h,
        (6-12*r)/h**2, (-2+6*r)/h,
    ]
    dNu = np.zeros(6)
    dNu[[0, 3]] = [-1/h, 1/h]
    return Nu, Nv, dNu, dNv, d2Nv


def integrate_element(h, x_left, omega, hub_radius=0.0, nquad=8):
    """Independent high-order Gauss integration of report element integrals."""
    z, wz = leggauss(nquad)
    M, K, G_report, S = (np.zeros((6, 6)) for _ in range(4))
    for zz, ww in zip(z, wz):
        s = 0.5*h*(zz+1)
        weight = 0.5*h*ww
        x = x_left+s
        Nu, Nv, dNu, dNv, d2Nv = shape_vectors(s, h)
        M += RHO*A*(np.outer(Nu, Nu)+np.outer(Nv, Nv))*weight
        K += (E*A*np.outer(dNu, dNu)+E*I*np.outer(d2Nv, d2Nv))*weight
        G_report += RHO*A*(np.outer(Nv, Nu)-np.outer(Nu, Nv))*weight
        Tshape = hub_radius*(L-x)+(L**2-x**2)/2
        S += RHO*A*Tshape*np.outer(dNv, dNv)*weight
    return M, K, G_report, S


def test_consistent_mass_matches_independent_integral():
    h = 0.2
    elem = RotatingBladeElement(E, A, I, RHO, 0.0, h, 0.4, L)
    M_ref, _, _, _ = integrate_element(h, 0.3, 0.0)
    np.testing.assert_allclose(elem.classical_mass_matrix(), M_ref, rtol=2e-12, atol=1e-14)


def test_elastic_stiffness_matches_independent_integral():
    h = 0.2
    elem = RotatingBladeElement(E, A, I, RHO, 0.0, h, 0.4, L)
    _, K_ref, _, _ = integrate_element(h, 0.3, 0.0)
    np.testing.assert_allclose(elem.stiffness_matrix(), K_ref, rtol=2e-11, atol=1e-7)


def test_classical_gyroscopic_matrix_matches_report_sign_and_factor():
    h, omega = 0.2, 37.0
    elem = RotatingBladeElement(E, A, I, RHO, omega, h, 0.4, L)
    _, _, G_report, _ = integrate_element(h, 0.3, omega)
    np.testing.assert_allclose(elem.classical_gyroscopic_matrix(), 2*omega*G_report,
                               rtol=2e-12, atol=1e-14)


def test_centrifugal_stiffness_matches_report_integral_for_a_zero():
    h, omega, x_left = 0.2, 37.0, 0.3
    elem = RotatingBladeElement(E, A, I, RHO, omega, h, x_left+h/2, L)
    _, _, _, S_ref = integrate_element(h, x_left, omega, hub_radius=0.0)
    actual = elem.centrifugal_stiffness_exact()
    np.testing.assert_allclose(actual, omega**2*S_ref[np.ix_([1,2,4,5],[1,2,4,5])],
                               rtol=2e-12, atol=1e-10)


def test_element_matrix_structural_properties():
    elem = RotatingBladeElement(E, A, I, RHO, 100.0, 0.25, 0.375, L)
    M, K, G = elem.classical_mass_matrix(), elem.stiffness_matrix(), elem.classical_gyroscopic_matrix()
    np.testing.assert_allclose(M, M.T, atol=1e-13)
    np.testing.assert_allclose(K, K.T, atol=1e-7)
    np.testing.assert_allclose(G, -G.T, atol=1e-13)
    assert np.min(np.linalg.eigvalsh(M)) > 0


def test_root_clamp_reduction_removes_three_root_dofs():
    fem = RotatingBladeFEM(E, A, I, RHO, 0.0, L, 3)
    M, G, K = fem.assemble_global_matrices()
    Mr, Gr, Kr = fem.apply_boundary_conditions(M, G, K)
    assert Mr.shape == Gr.shape == Kr.shape == (9, 9)
    np.testing.assert_allclose(Mr, Mr.T, atol=1e-12)
    np.testing.assert_allclose(Kr, Kr.T, atol=1e-7)
    np.testing.assert_allclose(Gr, -Gr.T, atol=1e-12)


def test_stationary_first_bending_frequency_converges_to_analytical():
    exact = exact_cantilever_frequency(1, E, I, RHO, A, L)
    errors = []
    for ne in (2, 4, 8, 16):
        f = RotatingBladeFEM(E, A, I, RHO, 0.0, L, ne).solve(n_modes=1)[0]
        errors.append(abs(f-exact)/exact)
    assert errors[-1] < errors[0]
    assert errors[-1] < 2e-7


def test_report_minus_omega_squared_mass_term_is_currently_missing():
    omega = 100.0
    fem = RotatingBladeFEM(E, A, I, RHO, omega, L, 4)
    M, G, K = fem.assemble_global_matrices()
    assert not np.allclose(K, K - omega**2*M)


def test_hub_radius_is_not_an_exposed_model_parameter():
    import inspect
    params = inspect.signature(RotatingBladeFEM.__init__).parameters
    assert "hub_radius" not in params


def test_primary_fem_has_no_out_of_plane_dofs():
    fem = RotatingBladeFEM(E, A, I, RHO, 0.0, L, 4)
    assert fem.n_dofs == 3*(fem.n_elements+1)
    assert fem.n_dofs != 5*(fem.n_elements+1)
