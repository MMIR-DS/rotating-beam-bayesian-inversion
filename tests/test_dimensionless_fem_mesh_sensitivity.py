"""Tests for FEM conditioning and cross-mesh mode tracking."""
import numpy as np

from analysis.run_dimensionless_fem_mesh_sensitivity import (
    _common_grid_mode_shapes,
    _modal_assurance_matrix,
    solve_mesh_case,
)
from reference.spectral_galerkin_reference import BeamParameters


def test_common_grid_mac_is_unity_for_identical_modes():
    p = BeamParameters()
    q = np.zeros(3 * (6 + 1) - 3, dtype=complex)
    # A smooth nonzero trial vector in the free nodal coordinates.
    q[0::3] = np.linspace(0.01, 0.1, 6)
    q[1::3] = np.sin(np.linspace(0.1, 1.0, 6))
    q[2::3] = np.cos(np.linspace(0.1, 1.0, 6))
    shape, grid = _common_grid_mode_shapes(q, n_elements=6, n_grid=101)
    modes = np.stack([shape, shape])
    mac = _modal_assurance_matrix(modes, modes, grid)
    assert np.allclose(np.diag(mac), 1.0, rtol=1e-12, atol=1e-12)


def test_dimensionless_fem_mesh_case_passes_gates_and_reports_conditioning():
    diagnostics, frequencies, shapes, grid = solve_mesh_case(
        omega=100.0,
        n_elements=8,
        parameters=BeamParameters(),
        n_modes=3,
        n_grid=101,
    )
    assert diagnostics["status"] == "accepted"
    assert len(frequencies) == 3
    assert shapes.shape == (3, 2, 101)
    assert len(grid) == 101
    assert diagnostics["max_scaled_real_part"] < 1e-8
    assert diagnostics["max_selected_qep_residual"] < 1e-8
    assert diagnostics["max_conjugate_pair_error"] < 1e-8
    assert diagnostics["dimensionless_mass_condition_2norm"] > 1.0
    assert diagnostics["dimensionless_stiffness_condition_2norm"] > 1.0
    assert all(np.isfinite(diagnostics[k]) for k in diagnostics
               if k.endswith("_condition_2norm"))
    assert len(diagnostics["mode_eigenvalue_condition_indicators"]) == 3
