import numpy as np
import pytest

from reference.mesh_bias import (
    linearized_parameter_bias,
    richardson_extrapolate,
)


def test_richardson_extrapolation_recovers_known_h2_limit():
    limit = np.array([10.0, 25.0])
    coefficient = np.array([3.0, -0.5])
    n_coarse, n_fine = 64, 128
    coarse = limit + coefficient / n_coarse**2
    fine = limit + coefficient / n_fine**2

    estimated, fine_error = richardson_extrapolate(
        coarse, fine, n_coarse, n_fine, order=2
    )

    np.testing.assert_allclose(estimated, limit, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(fine_error, coefficient / n_fine**2, rtol=1e-12)


def test_richardson_rejects_invalid_mesh_order():
    with pytest.raises(ValueError):
        richardson_extrapolate([1.0], [0.9], 64, 64)


def test_linearized_bias_recovers_exact_scaled_parameter_shift():
    J = np.array([
        [2.0, 0.5, 0.2],
        [1.0, 1.5, 0.4],
        [0.5, 0.3, 2.0],
        [1.2, 0.7, 1.0],
    ])
    scales = np.array([0.01, 0.02, 0.7])
    delta_z = np.array([0.2, -0.1, 0.05])
    delta_theta = scales * delta_z
    residual = J @ delta_theta
    frequencies = np.array([10.0, 20.0, 30.0, 40.0])

    result = linearized_parameter_bias(
        frequencies, J, residual, scales
    )

    np.testing.assert_allclose(
        result["unweighted_delta_z"], delta_z, rtol=1e-11, atol=1e-12
    )
    np.testing.assert_allclose(
        result["weighted_delta_z"], delta_z, rtol=1e-11, atol=1e-12
    )
    assert result["relative_jacobian_rank"] == 3


def test_sequence_richardson_recovers_h2_limit_and_order():
    from reference.mesh_bias import richardson_sequence

    meshes = np.array([8, 16, 32, 64])
    limit = np.array([12.0, 25.0])
    coefficient = np.array([4.0, 0.75])
    values = np.array([limit + coefficient / n**2 for n in meshes])

    result = richardson_sequence(meshes, values)

    np.testing.assert_allclose(result["limit"], limit, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(result["observed_order"], 2.0, rtol=1e-12)
    np.testing.assert_allclose(result["fit_r_squared"], 1.0, atol=1e-12)
    assert np.all(result["valid"])
    assert np.all(result["monotone_increments"])


def test_sequence_richardson_flags_nonmonotone_convergence():
    from reference.mesh_bias import richardson_sequence

    meshes = np.array([8, 16, 32, 64])
    values = np.array([10.0, 9.0, 9.2, 9.1])
    result = richardson_sequence(meshes, values)

    assert not bool(result["monotone_increments"])
    assert not bool(result["valid"])
