import numpy as np

from reference.identifiability import (
    finite_difference_jacobian,
    fisher_information,
    frequency_observations,
)


def _theta(alpha=31.6, hub=0.1, omega_b=1.0):
    return np.array([np.log(omega_b), hub, alpha], dtype=float)


def test_flapwise_observations_are_independent_of_alpha():
    speeds = [0.0, 0.5, 1.0, 3.0]
    f31 = frequency_observations(
        _theta(alpha=31.6), speeds, subsystem="flapwise", order=10, n_modes=4
    )
    f70 = frequency_observations(
        _theta(alpha=70.0), speeds, subsystem="flapwise", order=10, n_modes=4
    )
    np.testing.assert_allclose(f31, f70, rtol=2e-12, atol=2e-12)


def test_flapwise_jacobian_alpha_column_is_numerically_zero():
    f, jac = finite_difference_jacobian(
        _theta(alpha=31.6),
        [0.0, 0.5, 1.0, 3.0],
        subsystem="flapwise",
        order=10,
        n_modes=4,
    )
    scale = max(np.linalg.norm(jac[:, 0]), np.linalg.norm(f), 1.0)
    assert np.linalg.norm(jac[:, 2]) / scale < 1e-8


def test_coupled_observations_depend_on_alpha():
    speeds = [0.0, 0.5, 1.0]
    f31 = frequency_observations(
        _theta(alpha=31.6), speeds, subsystem="coupled", order=12, n_modes=8
    )
    f70 = frequency_observations(
        _theta(alpha=70.0), speeds, subsystem="coupled", order=12, n_modes=8
    )
    assert np.linalg.norm((f70 - f31) / f31) > 1e-3


def test_log_omega_b_jacobian_column_matches_frequency_scale():
    frequencies, jac = finite_difference_jacobian(
        _theta(alpha=31.6),
        [0.0, 0.5, 1.0],
        subsystem="flapwise",
        order=10,
        n_modes=4,
    )
    np.testing.assert_allclose(jac[:, 0], frequencies, rtol=2e-7, atol=2e-8)


def test_flapwise_fisher_information_has_no_alpha_information():
    frequencies, jac = finite_difference_jacobian(
        _theta(alpha=70.0),
        [0.0, 0.5, 1.0, 2.0],
        subsystem="flapwise",
        order=10,
        n_modes=4,
    )
    fim, whitened = fisher_information(frequencies, jac, relative_noise=1e-3)
    assert whitened.shape == (frequencies.size, 3)
    assert np.linalg.norm(fim[2, :]) < 1e-10 * max(np.linalg.norm(fim), 1.0)
    assert np.linalg.norm(fim[:, 2]) < 1e-10 * max(np.linalg.norm(fim), 1.0)


def test_combined_observation_order_is_reproducible():
    theta = _theta(alpha=31.6)
    speeds = [0.0, 1.0]
    flap = frequency_observations(
        theta, speeds, subsystem="flapwise", order=10, n_modes=3
    )
    coupled = frequency_observations(
        theta, speeds, subsystem="coupled", order=10, n_modes=3
    )
    combined = frequency_observations(
        theta, speeds, subsystem="combined", order=10, n_modes=3
    )
    expected = np.concatenate(
        [np.concatenate([flap[i * 3:(i + 1) * 3],
                         coupled[i * 3:(i + 1) * 3]]) for i in range(2)]
    )
    np.testing.assert_allclose(combined, expected, rtol=2e-12, atol=2e-12)
