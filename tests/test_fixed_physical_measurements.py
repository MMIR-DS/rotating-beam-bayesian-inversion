import numpy as np

from reference.fixed_physical_measurements import (
    _dimensionless_targets,
    fixed_physical_measurement_jacobians,
    track_dimensionless_coupled_branches,
)


def test_fixed_physical_speed_recomputes_dimensionless_targets():
    theta = np.array([0.0, 0.1, 31.6])
    physical = np.array([0.0, 0.2, 0.4])
    perturbed = theta.copy()
    perturbed[0] += 0.01
    base = _dimensionless_targets(theta, physical)
    changed = _dimensionless_targets(perturbed, physical)
    np.testing.assert_allclose(changed, base * np.exp(-0.01), rtol=1e-13, atol=1e-14)


def test_fixed_physical_shape_jacobian_chain_rule_and_branch_correspondence():
    theta = np.array([0.0, 0.1, 31.6])
    result = fixed_physical_measurement_jacobians(
        theta,
        baseline_dimensionless_speeds=[0.0, 0.2],
        sensor_positions=[0.25, 0.75],
        tracking_step=0.1,
        order=4,
        n_modes=4,
        steps={0: (1e-4, 3e-4), 1: (1e-5, 1e-4), 2: (1e-4*31.6, 1e-3*31.6)},
    )
    assert result["frequency_jacobian"].shape == (8, 3)
    assert result["shape_jacobian"].shape[1] == 3
    assert result["diagnostics"]["minimum_selected_branch_mac"] > 0.5
    assert result["diagnostics"]["log_omega_shape_chain_rule_relative_error"] < 1e-4
    assert np.all(np.isfinite(result["frequency_jacobian"]))
    assert np.all(np.isfinite(result["shape_jacobian"]))



def test_dimensionless_modal_shapes_are_invariant_to_frequency_scale():
    grid = np.array([0.0, 0.1, 0.2])
    base = track_dimensionless_coupled_branches(
        np.array([0.0, 0.1, 31.6]), grid, order=6, n_modes=4
    )
    scaled = track_dimensionless_coupled_branches(
        np.array([0.2, 0.1, 31.6]), grid, order=6, n_modes=4
    )
    np.testing.assert_allclose(
        scaled["frequencies"],
        base["frequencies"] * np.exp(0.2),
        rtol=2e-8,
        atol=2e-8,
    )
    from reference.mode_tracking import modal_assurance_matrix
    mac = modal_assurance_matrix(
        base["modes"][0], scaled["modes"][0], weight=base["mass_matrix"]
    )
    np.testing.assert_allclose(np.diag(mac), 1.0, rtol=1e-9, atol=1e-9)
