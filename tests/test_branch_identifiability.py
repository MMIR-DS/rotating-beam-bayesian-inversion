"""Tests for branch-aware coupled modal sensitivities."""
import numpy as np

from reference.branch_identifiability import (
    branch_aware_jacobian,
    track_coupled_branches,
)
from reference.identifiability import finite_difference_jacobian


def _theta(alpha=31.6, hub=0.1, omega_b=1.0):
    return np.array([np.log(omega_b), hub, alpha], dtype=float)


def test_branch_tracker_preserves_tracks_and_reports_modal_correspondence():
    grid = np.linspace(0.0, 0.5, 5)
    result = track_coupled_branches(
        _theta(alpha=70.0), grid, order=10, n_modes=4
    )
    assert result["frequencies"].shape == (5, 4)
    assert result["modes"].shape[0] == 5
    assert result["raw_order_indices"].shape == (5, 4)
    for assignment in result["raw_order_indices"]:
        assert len(set(assignment.tolist())) == 4
    assert np.min(result["transition_mac"][1:]) > 0.5
    assert result["transition_assignment_margin"].shape == (5, 4)
    assert np.all(np.isfinite(result["transition_assignment_margin"][1:]))


def test_branch_aware_jacobian_matches_sorted_jacobian_away_from_reordering():
    speeds = np.array([0.0, 0.125, 0.25, 0.375, 0.5])
    grid = np.linspace(0.0, 0.5, 5)
    theta = _theta(alpha=31.6, hub=0.1)
    f_branch, j_branch, diagnostics = branch_aware_jacobian(
        theta,
        speeds,
        tracking_grid=grid,
        order=10,
        n_modes=4,
        steps={1: (1e-5,), 2: (1e-3,)},
    )
    f_sorted, j_sorted = finite_difference_jacobian(
        theta, speeds, subsystem="coupled", order=10, n_modes=4,
        steps=np.array([1e-5, 1e-5, 1e-3]),
    )
    np.testing.assert_allclose(f_branch, f_sorted, rtol=2e-10, atol=2e-10)
    np.testing.assert_allclose(j_branch, j_sorted, rtol=2e-4, atol=2e-5)
    assert diagnostics["minimum_baseline_transition_mac"] > 0.5
    assert diagnostics["minimum_parameter_match_mac"] > 0.5
    assert np.isfinite(diagnostics["minimum_baseline_assignment_margin"])
    assert np.isfinite(diagnostics["minimum_parameter_assignment_margin"])
    assert np.isfinite(diagnostics["minimum_perturbed_assignment_margin"])
    axial = np.asarray(diagnostics["target_axial_mass_fraction"])
    bending = np.asarray(diagnostics["target_bending_mass_fraction"])
    assert axial.shape == (len(speeds), 4)
    assert bending.shape == (len(speeds), 4)
    np.testing.assert_allclose(axial + bending, 1.0, rtol=1e-10, atol=1e-10)
    assert np.asarray(diagnostics["target_transition_mac"]).shape == (len(speeds), 4)
    assert np.all(np.isfinite(axial))
    assert np.all(np.isfinite(bending))


def test_branch_aware_jacobian_records_step_size_sensitivity():
    speeds = np.array([0.0, 0.125, 0.25])
    grid = np.linspace(0.0, 0.5, 5)
    _, _, diagnostics = branch_aware_jacobian(
        _theta(alpha=70.0, hub=0.1),
        speeds,
        tracking_grid=grid,
        order=10,
        n_modes=4,
        steps={1: (1e-5, 1e-4), 2: (7e-3, 7e-2)},
    )
    assert len(diagnostics["step_results"]) == 4
    assert diagnostics["minimum_parameter_match_mac"] > 0.5
    assert len(diagnostics["jacobian_by_step"]) == 4
