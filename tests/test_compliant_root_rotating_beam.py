import pytest
import numpy as np
from scipy.linalg import eigvalsh

from reference.compliant_root_rotating_beam import DimensionlessCompliantRootBeam


def _model(**kwargs):
    return DimensionlessCompliantRootBeam(
        theta=np.array([0.0, 0.1, 31.6]),
        omega_bar=0.25,
        order=10,
        root_axial_ratio=100.0,
        root_transverse_ratio=100.0,
        root_rotation_ratio=100.0,
        **kwargs,
    )


def test_compliant_root_matrix_structure_and_positive_support_energy():
    model = _model(root_relaxation_time=0.01)
    matrices = model.matrices()
    M = matrices["M"]
    Cgyro = matrices["C_gyro"]
    Croot = matrices["C_root"]
    Kroot = matrices["K_root"]

    assert M.shape == (23, 23)
    np.testing.assert_allclose(M, M.T, rtol=0.0, atol=1e-13)
    np.testing.assert_allclose(Cgyro, -Cgyro.T, rtol=0.0, atol=1e-13)
    np.testing.assert_allclose(Kroot, Kroot.T, rtol=0.0, atol=1e-13)
    np.testing.assert_allclose(Croot, 0.01 * model.parameters.omega_b * Kroot, rtol=1e-13, atol=1e-13)
    assert np.min(eigvalsh(M)) > 0.0
    root_scale = max(1.0, float(np.max(np.abs(eigvalsh(Kroot)))))
    psd_tolerance = 1e-12 * root_scale
    assert np.min(eigvalsh(Kroot)) >= -psd_tolerance
    assert np.min(eigvalsh(Croot)) >= -0.01 * psd_tolerance


def test_zero_root_loss_recovers_conservative_spectrum():
    result = _model(root_relaxation_time=0.0).eigenpairs(n_modes=6)
    assert np.max(np.abs(result["eigenvalues"].real)) < 2e-7
    assert np.all(result["frequencies"] > 0.0)
    assert np.max(result["damping_ratios"]) < 2e-7


def test_kelvin_voigt_root_loss_produces_decaying_modes():
    result = _model(root_relaxation_time=1e-3).eigenpairs(n_modes=6)
    assert np.all(result["decay_rates"] > 0.0)
    assert np.all(result["damping_ratios"] > 0.0)
    assert np.all(result["damping_ratios"] < 1.0)


def test_increasing_root_spring_stiffness_increases_rest_frequencies():
    common = dict(
        theta=np.array([0.0, 0.1, 31.6]),
        omega_bar=0.0,
        order=10,
        root_relaxation_time=0.0,
    )
    soft = DimensionlessCompliantRootBeam(
        **common,
        root_axial_ratio=10.0,
        root_transverse_ratio=10.0,
        root_rotation_ratio=10.0,
    ).eigenpairs(n_modes=6)["frequencies"]
    stiff = DimensionlessCompliantRootBeam(
        **common,
        root_axial_ratio=100.0,
        root_transverse_ratio=100.0,
        root_rotation_ratio=100.0,
    ).eigenpairs(n_modes=6)["frequencies"]
    assert np.all(stiff >= soft - 1e-9)
    assert np.any(stiff > soft + 1e-5)


def test_root_relaxation_time_tends_to_zero_continuously():
    undamped = _model(root_relaxation_time=0.0).eigenpairs(n_modes=6)["frequencies"]
    lightly_damped = _model(root_relaxation_time=1e-8).eigenpairs(n_modes=6)["frequencies"]
    np.testing.assert_allclose(lightly_damped, undamped, rtol=2e-7, atol=2e-8)


def test_physical_root_relaxation_time_scales_dimensionless_damping_with_omega_b():
    theta_base = np.array([0.0, 0.1, 31.6])
    theta_scaled = np.array([0.2, 0.1, 31.6])
    kwargs = dict(
        omega_bar=0.25,
        order=8,
        root_axial_ratio=100.0,
        root_transverse_ratio=100.0,
        root_rotation_ratio=100.0,
        root_relaxation_time=0.01,
    )
    base = DimensionlessCompliantRootBeam(theta=theta_base, **kwargs).matrices()
    scaled = DimensionlessCompliantRootBeam(theta=theta_scaled, **kwargs).matrices()
    np.testing.assert_allclose(
        scaled["C_root"], base["C_root"] * np.exp(0.2), rtol=2e-12, atol=1e-12
    )


def test_out_of_plane_root_matrices_and_damping_are_well_formed():
    model = _model(root_relaxation_time=1e-3)
    matrices = model.out_of_plane_matrices()
    M, Croot, Kroot = matrices["M"], matrices["C_root"], matrices["K_root"]
    assert M.shape == (12, 12)
    np.testing.assert_allclose(M, M.T, rtol=0.0, atol=1e-13)
    np.testing.assert_allclose(Kroot, Kroot.T, rtol=0.0, atol=1e-13)
    np.testing.assert_allclose(
        Croot, model.parameters.omega_b * 1e-3 * Kroot,
        rtol=1e-13, atol=1e-13,
    )
    root_scale = max(1.0, float(np.max(np.abs(eigvalsh(Kroot)))))
    assert np.min(eigvalsh(Kroot)) >= -1e-12 * root_scale


def test_out_of_plane_stiff_root_limit_recovers_clamped_reference():
    from reference.dimensionless_rotating_beam import DimensionlessRotatingBeam
    from reference.identifiability import DimensionlessParameterization

    theta = np.array([0.0, 0.1, 31.6])
    parameters = DimensionlessParameterization.from_vector(theta).beam_parameters()
    model = DimensionlessCompliantRootBeam(
        theta, omega_bar=0.0, order=10,
        root_axial_ratio=1e7,
        root_transverse_ratio=1e7,
        root_rotation_ratio=1e7,
        root_relaxation_time=0.0,
    )
    actual = model.out_of_plane_eigenpairs(n_modes=4)["frequencies"]
    expected = DimensionlessRotatingBeam(
        omega=0.0, order=10, parameters=parameters
    ).out_of_plane_dimensionless_frequencies(n_modes=4)
    np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-7)


def test_out_of_plane_kelvin_voigt_support_damping_produces_decay():
    result = _model(root_relaxation_time=1e-3).out_of_plane_eigenpairs(n_modes=6)
    assert np.all(result["decay_rates"] > 0.0)
    assert np.all(result["damping_ratios"] > 0.0)
    assert np.all(result["damping_ratios"] < 1.0)


def test_coupled_stiff_root_limit_recovers_clamped_reference():
    from reference.dimensionless_rotating_beam import DimensionlessRotatingBeam
    from reference.identifiability import DimensionlessParameterization

    theta = np.array([0.0, 0.1, 31.6])
    parameters = DimensionlessParameterization.from_vector(theta).beam_parameters()
    model = DimensionlessCompliantRootBeam(
        theta, omega_bar=0.0, order=10,
        root_axial_ratio=1e7,
        root_transverse_ratio=1e7,
        root_rotation_ratio=1e7,
        root_relaxation_time=0.0,
    )
    actual = model.eigenpairs(n_modes=6)["frequencies"]
    expected = DimensionlessRotatingBeam(
        omega=0.0, order=10, parameters=parameters
    ).coupled_dimensionless_frequencies(n_modes=6)
    np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-7)


def test_compliant_root_mode_shape_evaluation_preserves_columns_and_phase():
    model = _model(root_relaxation_time=1e-3)
    coupled = model.eigenpairs(n_modes=4)
    out_plane = model.out_of_plane_eigenpairs(n_modes=4)
    positions = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
    coupled_shapes = model.evaluate_coupled_mode_shapes(positions, coupled["modes"])
    out_shapes = model.evaluate_out_of_plane_mode_shapes(positions, out_plane["modes"])
    assert coupled_shapes.shape == (5, 2, 4)
    assert out_shapes.shape == (5, 4)
    assert np.all(np.isfinite(coupled_shapes))
    assert np.all(np.isfinite(out_shapes))
    phase = np.exp(0.37j)
    np.testing.assert_allclose(
        model.evaluate_coupled_mode_shapes(positions, coupled["modes"] * phase),
        coupled_shapes * phase,
        rtol=1e-12, atol=1e-12,
    )
    np.testing.assert_allclose(
        model.evaluate_out_of_plane_mode_shapes(positions, out_plane["modes"] * phase),
        out_shapes * phase,
        rtol=1e-12, atol=1e-12,
    )


def test_compliant_root_shape_evaluation_rejects_out_of_span_positions():
    model = _model()
    modes = model.eigenpairs(n_modes=2)["modes"]
    with pytest.raises(ValueError):
        model.evaluate_coupled_mode_shapes([-0.01, 0.5], modes)
    with pytest.raises(ValueError):
        model.evaluate_out_of_plane_mode_shapes([0.5, 1.01], modes[model.order_u:, :])
