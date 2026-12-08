"""Tests for coupled spectral conditioning diagnostics."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
from run_spectral_conditioning import diagnose_case  # noqa: E402
from spectral_galerkin_reference import BeamParameters  # noqa: E402


def test_conditioning_diagnostic_reports_gate_and_residual_metrics():
    import numpy as np
    row = diagnose_case(
        omega=100.0,
        order=8,
        n_modes=3,
        parameters=BeamParameters(),
    )
    assert row["max_scaled_real_part"] >= 0.0
    assert row["max_normalized_qep_residual"] >= 0.0
    assert row["mass_condition_raw"] >= 1.0
    assert row["mass_condition_diagonally_scaled"] >= 1.0
    assert row["max_relative_frequency_change_on_quadrature_doubling"] >= 0.0
    assert row["max_generalized_eigenvalue_condition"] >= 1.0
    assert np.isfinite(row["max_generalized_eigenvalue_condition"])


def test_jacobi_basis_spans_same_trial_space_with_better_mass_conditioning():
    import numpy as np
    from spectral_galerkin_reference import SpectralGalerkinRotatingBeam

    params = BeamParameters()
    legendre = SpectralGalerkinRotatingBeam(100.0, 10, params, basis_family="legendre")
    jacobi = SpectralGalerkinRotatingBeam(100.0, 10, params, basis_family="jacobi")
    m_legendre, _, _ = legendre.coupled_matrices()
    m_jacobi, _, _ = jacobi.coupled_matrices()
    cond_legendre = np.linalg.cond(m_legendre)
    cond_jacobi = np.linalg.cond(m_jacobi)
    assert cond_jacobi < cond_legendre
    np.testing.assert_allclose(
        legendre.coupled_frequencies(4),
        jacobi.coupled_frequencies(4),
        rtol=5e-6,
        atol=1e-8,
    )


def test_mass_normalized_qep_returns_original_coordinate_residuals():
    import numpy as np
    from spectral_galerkin_reference import SpectralGalerkinRotatingBeam

    model = SpectralGalerkinRotatingBeam(
        100.0, 16, BeamParameters(), basis_family="jacobi"
    )
    M, C, K = model.coupled_matrices()
    values, modes = model.coupled_eigenpairs(5, mass_normalize=True)
    residuals = []
    for j, value in enumerate(values):
        q = modes[:, j]
        residual = (value**2 * M + value * C + K) @ q
        scale = (
            np.linalg.norm(M, 2) * abs(value)**2
            + np.linalg.norm(C, 2) * abs(value)
            + np.linalg.norm(K, 2)
        ) * np.linalg.norm(q)
        residuals.append(np.linalg.norm(residual) / scale)
    assert max(residuals) < 1e-7

    x = np.linspace(0.0, 1.0, 101)
    shapes = model.coupled_mode_shapes(x, 4, mass_normalize=True)
    assert shapes.shape == (len(x), 2, 4)
    assert np.all(np.isfinite(shapes))


def test_mass_normalized_high_order_coupled_modes_pass_existing_gate():
    from spectral_galerkin_reference import SpectralGalerkinRotatingBeam

    model = SpectralGalerkinRotatingBeam(
        500.0, 32, BeamParameters(), basis_family="jacobi"
    )
    frequencies = model.coupled_frequencies(6, mass_normalize=True)
    assert len(frequencies) == 6
    assert all(frequency > 0.0 for frequency in frequencies)
