"""Tests for theoretical point-displacement mode-shape observation operators."""
import numpy as np
from scipy.integrate import trapezoid

from reference.measurement_operators import (
    align_parameter_tracks,
    evaluate_branch_shape_observations,
    shape_feature_vector,
)
from reference.branch_identifiability import track_coupled_branches


def test_branch_shape_measurements_are_normalized_and_preserve_branch_order():
    theta = np.array([0.0, 0.1, 31.6])
    grid = np.array([0.0, 0.25, 0.5])
    targets = np.array([0.0, 0.5])
    sensors = np.array([0.25, 0.75])
    result = evaluate_branch_shape_observations(
        theta, targets, grid, sensors, order=4, n_modes=4
    )
    values = result["sensor_values"]
    dense = result["dense_values"]
    assert values.shape == (2, 2, 2, 4)
    assert dense.shape == (2, 401, 2, 4)
    assert np.all(np.isfinite(values))
    assert np.all(np.isfinite(dense))
    norms = np.sqrt(trapezoid(np.abs(dense)**2, np.linspace(0.0, 1.0, 401), axis=1))
    # A component that is identically zero remains zero; every active component
    # is normalized to unit spatial L2 norm.
    active = np.max(np.abs(dense), axis=1) > 1e-12
    np.testing.assert_allclose(norms[active], 1.0, rtol=1e-9, atol=1e-9)
    assert np.all(norms[~active] == 0.0)


def test_parameter_perturbed_shape_tracks_can_be_aligned_to_baseline():
    theta = np.array([0.0, 0.1, 31.6])
    perturbed = theta.copy()
    perturbed[2] += 1e-3
    grid = np.array([0.0, 0.25, 0.5])
    baseline_tracks = track_coupled_branches(theta, grid, order=4, n_modes=4)
    candidate_tracks = track_coupled_branches(perturbed, grid, order=4, n_modes=4)
    aligned = align_parameter_tracks(baseline_tracks, candidate_tracks)
    assert aligned["modes"].shape == baseline_tracks["modes"].shape
    for mode in range(4):
        inner = np.vdot(
            baseline_tracks["modes"][0, :, mode],
            baseline_tracks["mass_matrix"] @ aligned["modes"][0, :, mode],
        )
        assert inner.real > 0.0
        assert abs(inner.imag) < 1e-10


def test_shape_feature_vector_uses_selected_branch_and_component():
    values = np.ones((2, 3, 2, 4), dtype=complex)
    values[:, :, 1, 2] = 2.0 + 3.0j
    features = shape_feature_vector(values, [2], {2: 1})
    assert features.shape == (12,)
    np.testing.assert_allclose(features[:6], 2.0)
    np.testing.assert_allclose(features[6:], 3.0)