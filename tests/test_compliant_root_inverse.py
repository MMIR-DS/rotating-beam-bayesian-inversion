import numpy as np
import pytest

from reference.compliant_root_inverse import (
    _align_candidate_tracks,
    _reference_normalize_sensor_values,
    _normalization_jacobian,
    _propagated_shape_covariance,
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



def test_reference_sensor_normalization_removes_arbitrary_complex_scale_and_phase():
    values = np.array([
        [[1.0 + 1.0j, 2.0 - 1.0j], [0.5 + 0.2j, 1.0 + 0.5j]],
        [[2.0 - 0.5j, 1.0 + 2.0j], [1.5 - 0.3j, 0.5 + 1.0j]],
        [[-1.0 + 0.2j, 0.5 + 0.1j], [0.2 + 0.8j, -1.0 + 0.4j]],
        [[0.3 - 0.7j, -0.5 + 0.8j], [-0.4 + 0.6j, 0.7 - 0.2j]],
    ])
    reference_indices = np.array([[1, 0], [2, 3]])
    normalized = _reference_normalize_sensor_values(values, reference_indices)
    mode_multipliers = np.array([
        [3.2 * np.exp(0.37j), -0.4j],
        [-2.7 + 1.3j, 0.6 * np.exp(-1.1j)],
    ])
    scaled = _reference_normalize_sensor_values(
        values * mode_multipliers[None, :, :], reference_indices
    )
    np.testing.assert_allclose(
        scaled.real, normalized.real, rtol=1e-13, atol=1e-13
    )
    np.testing.assert_allclose(
        scaled.imag, normalized.imag, rtol=1e-13, atol=1e-13
    )
    for channel in range(values.shape[1]):
        for mode in range(values.shape[2]):
            reference = reference_indices[channel, mode]
            np.testing.assert_allclose(
                normalized[reference, channel, mode], 1.0 + 0.0j,
                rtol=1e-13, atol=1e-13,
            )
    # Keep the baseline reference indices even if a perturbation changes
    # which sensor has the largest amplitude.
    perturbed = values.copy()
    perturbed[3] *= 100.0
    fixed_reference_features = _reference_normalize_sensor_values(
        perturbed, reference_indices
    )
    for channel in range(values.shape[1]):
        for mode in range(values.shape[2]):
            reference = reference_indices[channel, mode]
            np.testing.assert_allclose(
                fixed_reference_features[reference, channel, mode],
                1.0 + 0.0j, rtol=1e-13, atol=1e-13,
            )


def test_reference_sensor_normalization_rejects_near_zero_fixed_reference():
    values = np.ones((4, 1, 2), dtype=complex)
    values[2, 0, 1] = 1e-16
    references = np.array([[0, 2]])
    with pytest.raises(ValueError, match="zero or near zero"):
        _reference_normalize_sensor_values(values, references)



def test_shape_fisher_is_invariant_to_l2_and_reference_normalization():
    rng = np.random.default_rng(20261222)
    z = np.array([1.2 + 0.3j, -0.4 + 0.8j, 0.7 - 0.5j, 0.2 + 0.9j])
    raw_jacobian = rng.normal(size=(2 * z.size, 5))
    sigma = 0.002 * np.max(np.abs(z))

    def profiled_fim(kind, reference_index=None):
        H = _normalization_jacobian(z, kind, reference_index)
        covariance = sigma ** 2 * (H @ H.T)
        normalized_jacobian = H @ raw_jacobian
        precision = np.linalg.pinv(covariance, rcond=1e-10)
        if kind == "reference":
            return normalized_jacobian.T @ precision @ normalized_jacobian
        phase_tangent_raw = np.concatenate(((1j * z).real, (1j * z).imag))
        phase_tangent = H @ phase_tangent_raw
        augmented = np.column_stack((normalized_jacobian, phase_tangent))
        information = augmented.T @ precision @ augmented
        return (information[:-1, :-1]
                - np.outer(information[:-1, -1], information[-1, :-1])
                / information[-1, -1])

    reference_fim = profiled_fim("reference", reference_index=0)
    l2_fim = profiled_fim("l2")
    np.testing.assert_allclose(reference_fim, l2_fim, rtol=2e-6, atol=2e-7)


def test_reference_shape_covariance_retains_shared_denominator_correlations():
    z = np.array([1.0 + 0.2j, 0.5 - 0.4j, -0.2 + 0.7j])
    covariance = _propagated_shape_covariance(z, 0, 1e-3)
    assert covariance.shape == (2 * z.size, 2 * z.size)
    assert np.linalg.matrix_rank(covariance, tol=1e-12) == 2 * z.size - 2
    assert np.max(np.abs(covariance - np.diag(np.diag(covariance)))) > 0.0

