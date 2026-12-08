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



def test_equal_count_speed_designs_include_zero_and_each_maximum():
    from reference.identifiability import equal_count_speed_designs

    designs = equal_count_speed_designs()
    assert list(designs) == [0.5, 1.0, 2.0, 3.0, 5.0]
    for maximum, speeds in designs.items():
        assert speeds.size == 5
        assert speeds[0] == 0.0
        assert speeds[-1] == maximum


def test_standardized_fisher_metrics_report_rank_and_noise_scaling():
    from reference.identifiability import standardized_fisher_metrics

    frequencies = np.array([10.0, 20.0, 30.0, 40.0])
    jacobian = np.array([
        [10.0, 1.0, 0.2],
        [20.0, 0.5, 0.3],
        [30.0, 2.0, 0.1],
        [40.0, 1.5, 0.4],
    ])
    scales = np.array([0.01, 0.01, 0.3])
    low_noise = standardized_fisher_metrics(
        frequencies, jacobian, 1e-3, scales
    )
    high_noise = standardized_fisher_metrics(
        frequencies, jacobian, 1e-2, scales
    )
    assert low_noise["rank"] == 3
    assert low_noise["correlation_matrix"].shape == (3, 3)
    np.testing.assert_allclose(
        low_noise["standardized_fim"],
        100.0 * high_noise["standardized_fim"],
        rtol=2e-12,
        atol=2e-12,
    )
    np.testing.assert_allclose(
        low_noise["singular_values"],
        10.0 * high_noise["singular_values"],
        rtol=2e-12,
        atol=2e-12,
    )

def test_fixed_physical_speed_scale_column_matches_direct_difference():
    from reference.identifiability import fixed_physical_speed_jacobian

    theta = _theta(alpha=31.6, hub=0.1, omega_b=1.0)
    speeds = np.array([0.0, 0.3, 0.7])
    frequencies, jacobian = fixed_physical_speed_jacobian(
        theta, speeds, subsystem="combined", order=8, n_modes=2,
        speed_step=3e-4,
    )

    # Change omega_b while preserving each baseline physical Omega:
    # Omega_bar(+/- h) = Omega_bar * exp(-/+ h).
    h = 1e-4
    plus = theta.copy()
    minus = theta.copy()
    plus[0] += h
    minus[0] -= h
    f_plus = frequency_observations(
        plus, speeds * np.exp(-h), subsystem="combined", order=8, n_modes=2
    )
    f_minus = frequency_observations(
        minus, speeds * np.exp(h), subsystem="combined", order=8, n_modes=2
    )
    direct = (f_plus - f_minus) / (2.0 * h)
    np.testing.assert_allclose(
        jacobian[:, 0], direct, rtol=4e-4, atol=2e-7
    )
    assert frequencies.shape == direct.shape


def test_fixed_physical_speed_and_dimensionless_speed_jacobians_agree_at_zero():
    from reference.identifiability import fixed_physical_speed_jacobian

    theta = _theta(alpha=70.0)
    f_dimless, j_dimless = finite_difference_jacobian(
        theta, [0.0], subsystem="coupled", order=8, n_modes=3
    )
    f_physical, j_physical = fixed_physical_speed_jacobian(
        theta, [0.0], subsystem="coupled", order=8, n_modes=3
    )
    np.testing.assert_allclose(f_physical, f_dimless, rtol=2e-12, atol=2e-12)
    np.testing.assert_allclose(j_physical, j_dimless, rtol=2e-8, atol=2e-8)


def test_dimensionless_speed_derivative_is_zero_at_rest():
    from reference.identifiability import dimensionless_speed_derivative

    derivative = dimensionless_speed_derivative(
        _theta(), [0.0], subsystem="combined", order=8, n_modes=2
    )
    np.testing.assert_array_equal(derivative, np.zeros(4))
