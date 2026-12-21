import numpy as np

from reference.compliant_root_inverse import (
    _align_candidate_tracks,
    _normalize_sampled_sensor_values,
    compliant_root_fixed_physical_jacobians,
    unpack_parameters,
    _tracking_grid,
)


def test_unpack_compliant_root_parameter_coordinates():
    psi = np.array([
        np.log(2.0), 0.1, 31.6,
        np.log(100.0), np.log(200.0), np.log(300.0), np.log(1e-3),
    ])
    theta, root, relaxation = unpack_parameters(psi)
    np.testing.assert_allclose(theta, psi[:3])
    np.testing.assert_allclose(root, [100.0, 200.0, 300.0])
    np.testing.assert_allclose(relaxation, 1e-3)


def test_candidate_track_alignment_recovers_branch_order_and_phase():
    n_dof, n_modes, n_speed = 6, 3, 2
    mass = np.eye(n_dof)
    baseline_modes_0 = np.eye(n_dof, n_modes, dtype=complex)
    baseline_modes = np.stack([baseline_modes_0, baseline_modes_0], axis=0)
    permutation = np.array([2, 0, 1])
    phases = np.exp(1j * np.array([0.4, -0.8, 1.2]))
    candidate_modes_0 = baseline_modes_0[:, permutation] * phases[None, :]
    candidate_modes = np.stack([candidate_modes_0, candidate_modes_0], axis=0)
    baseline = {
        "modes": baseline_modes,
        "mass_matrix": mass,
    }
    candidate = {
        "modes": candidate_modes,
        "frequencies": np.tile([1.0, 2.0, 3.0], (n_speed, 1)),
        "damping_ratios": np.tile([0.01, 0.02, 0.03], (n_speed, 1)),
        "decay_rates": np.tile([0.01, 0.02, 0.03], (n_speed, 1)),
        "raw_frequency_order_indices": np.tile(np.arange(n_modes), (n_speed, 1)),
        "transition_mac": np.ones((n_speed, n_modes)),
    }
    aligned, min_mac, min_margin = _align_candidate_tracks(
        baseline, candidate, minimum_mac=0.5
    )
    np.testing.assert_allclose(aligned["modes"], baseline_modes, atol=1e-12)
    assert min_mac > 0.999999
    assert min_margin > 0.999999


def test_compliant_root_fixed_physical_frequency_and_damping_jacobians():
    psi = np.array([
        0.0, 0.1, 31.6,
        np.log(100.0), np.log(100.0), np.log(100.0), np.log(1e-3),
    ])
    result = compliant_root_fixed_physical_jacobians(
        psi,
        baseline_dimensionless_speeds=(0.0, 0.5),
        order=6,
        n_modes=3,
        tracking_step=0.25,
        minimum_mac=0.5,
    )
    assert result["jacobians"]["coupled_frequency"].shape == (6, 7)
    assert result["jacobians"]["out_of_plane_frequency"].shape == (6, 7)
    assert result["jacobians"]["combined_frequency_damping"].shape == (24, 7)
    assert result["jacobians"]["combined_frequency_damping_sorted"].shape == (24, 7)
    assert result["baseline_observations"]["combined_shape"].size > 0
    assert result["jacobians"]["combined_frequency_damping_shape"].shape[1] == 7
    assert result["fim_metrics"]["combined_shape"]["rank"] <= 7
    assert result["fim_metrics"]["combined_frequency_damping"]["rank"] <= 7
    assert result["diagnostics"]["minimum_parameter_match_mac"] >= 0.5
    assert result["diagnostics"]["minimum_perturbed_transition_mac"] >= 0.5
    assert result["diagnostics"]["combined_jacobian_stack_relative_error"] < 1e-12
    assert result["diagnostics"]["combined_fim_stack_relative_error"] < 1e-12
    assert result["diagnostics"]["sorted_combined_jacobian_stack_relative_error"] < 1e-12
    assert result["diagnostics"]["sorted_combined_fim_stack_relative_error"] < 1e-12
    assert result["diagnostics"]["frequency_shape_fim_stack_relative_error"] < 1e-12
    assert result["diagnostics"]["damping_shape_fim_stack_relative_error"] < 1e-12
    assert result["diagnostics"]["frequency_damping_shape_fim_stack_relative_error"] < 1e-12


def test_fixed_physical_tracking_grid_deduplicates_floating_point_targets():
    targets = np.array([0.0, 0.5, 1.0, 2.0, 3.0]) / np.exp(1e-4)
    grid = _tracking_grid(targets, 0.05)
    for target in targets:
        assert np.count_nonzero(np.isclose(grid, target, rtol=0.0, atol=1e-10)) == 1
    assert np.all(np.diff(grid) > 1e-10)



def test_sampled_sensor_vector_normalization_is_unit_norm_and_scale_invariant():
    values = np.array([
        [[1.0 + 1.0j, 2.0 - 1.0j], [0.5 + 0.2j, 1.0 + 0.5j]],
        [[2.0 - 0.5j, 1.0 + 2.0j], [1.5 - 0.3j, 0.5 + 1.0j]],
        [[-1.0 + 0.2j, 0.5 + 0.1j], [0.2 + 0.8j, -1.0 + 0.4j]],
        [[0.3 - 0.7j, -0.5 + 0.8j], [-0.4 + 0.6j, 0.7 - 0.2j]],
    ])
    normalized = _normalize_sampled_sensor_values(values, axis=0)
    np.testing.assert_allclose(
        np.linalg.norm(normalized, axis=0), np.ones((2, 2)), rtol=1e-13, atol=1e-13
    )
    scaled = _normalize_sampled_sensor_values(values * (3.2 * np.exp(0.37j)), axis=0)
    np.testing.assert_allclose(
        np.abs(scaled), np.abs(normalized), rtol=1e-13, atol=1e-13
    )


def test_sampled_sensor_vector_normalization_handles_zero_and_near_unobservable_columns():
    values = np.zeros((4, 2, 3), dtype=complex)
    values[:, 0, 0] = [1.0, 2.0, 3.0, 4.0]
    values[:, 0, 2] = 1e-16
    normalized = _normalize_sampled_sensor_values(values, axis=0)
    np.testing.assert_allclose(np.linalg.norm(normalized[:, 0, 0]), 1.0)
    np.testing.assert_array_equal(normalized[:, 0, 1:], 0.0)
    np.testing.assert_array_equal(normalized[:, 1, :], 0.0)
    assert np.all(np.isfinite(normalized))
