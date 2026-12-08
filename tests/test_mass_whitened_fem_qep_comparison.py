"""Tests for the mass-whitened FEM QEP formulation."""
import numpy as np

from analysis.run_dimensionless_fem_mesh_sensitivity import dimensionless_fem_matrices
from analysis.run_dimensionless_fem_qep_perturbations import _solve_pencil
from analysis.run_mass_whitened_fem_qep_comparison import (
    _solve_mass_whitened,
    mass_whitened_matrices,
)
from reference.rotating_beam_reference import make_coupled
from reference.spectral_galerkin_reference import BeamParameters


def test_mass_whitening_preserves_matrix_structure():
    rng = np.random.default_rng(20261208)
    raw = rng.standard_normal((8, 8))
    M = raw @ raw.T + np.eye(8)
    raw_c = rng.standard_normal((8, 8))
    C = raw_c - raw_c.T
    raw_k = rng.standard_normal((8, 8))
    K = raw_k @ raw_k.T + np.eye(8)

    L, C_bar, K_bar = mass_whitened_matrices(M, C, K)
    M_bar = np.linalg.solve(L, M)
    M_bar = np.linalg.solve(L, M_bar.T).T

    assert np.allclose(M_bar, np.eye(8), rtol=1e-12, atol=1e-12)
    assert np.allclose(C_bar, -C_bar.T, rtol=1e-12, atol=1e-12)
    assert np.allclose(K_bar, K_bar.T, rtol=1e-12, atol=1e-12)
    assert np.linalg.eigvalsh(K_bar).min() > 0


def test_mass_whitened_and_generalized_qep_agree_on_small_fem_case():
    p = BeamParameters()
    system = make_coupled(
        100.0, 8, hub_radius=p.hub_radius,
        E=p.E, A=p.A, I=p.I, rho=p.rho, L=p.L,
    )
    _, matrices, _ = dimensionless_fem_matrices(system, p)
    M, C, K = matrices

    generalized = _solve_pencil(M, C, K, n_modes=4)
    whitened = _solve_mass_whitened(M, C, K, n_modes=4)

    assert generalized["diagnostics"]["accepted"]
    assert whitened["diagnostics"]["accepted"]
    g = generalized["values"]
    w = whitened["values"]
    rel = np.max(np.abs(g.imag - w.imag) / np.maximum(np.abs(g.imag), 1.0))
    assert rel < 1e-9
    assert whitened["diagnostics"]["max_selected_qep_residual"] < 1e-9
    assert whitened["diagnostics"]["max_plus_minus_symmetry_error"] < 1e-8
