"""Tests for structure-preserving FEM QEP perturbations."""
import numpy as np

from analysis.run_dimensionless_fem_qep_perturbations import (
    run_case,
    structured_directions,
)
from reference.rotating_beam_reference import make_coupled
from reference.spectral_galerkin_reference import BeamParameters
from analysis.run_dimensionless_fem_mesh_sensitivity import dimensionless_fem_matrices


def test_structured_directions_preserve_matrix_symmetry_classes():
    p = BeamParameters()
    system = make_coupled(
        100.0, 6, hub_radius=p.hub_radius,
        E=p.E, A=p.A, I=p.I, rho=p.rho, L=p.L,
    )
    _, matrices, _ = dimensionless_fem_matrices(system, p)
    M, C, K = matrices
    dM, dC, dK = structured_directions(M, C, K, seed=12345)
    assert np.allclose(dM, dM.T, atol=1e-13)
    assert np.allclose(dK, dK.T, atol=1e-13)
    assert np.allclose(dC, -dC.T, atol=1e-13)
    assert np.isclose(np.linalg.norm(dM, "fro"), np.linalg.norm(M, "fro"))
    assert np.isclose(np.linalg.norm(dK, "fro"), np.linalg.norm(K, "fro"))


def test_small_fem_perturbation_has_accepted_roots_and_mode_matching():
    p = BeamParameters()
    rows, baseline = run_case(
        omega=100.0,
        n_elements=8,
        epsilons=[1e-8],
        parameters=p,
        n_modes=3,
        n_grid=101,
        seed=12345,
    )
    assert len(rows) == 3
    assert baseline["max_scaled_real_part"] < 1e-8
    assert all(r["status"] == "accepted" for r in rows)
    assert all(r["common_grid_transition_mac"] > 0.99 for r in rows)
    assert all(np.isfinite(r["relative_first_order_prediction_error"]) for r in rows)
