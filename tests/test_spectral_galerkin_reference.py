"""Independent spectral-Galerkin tests against analytical and FEM benchmarks."""
import numpy as np
import pytest

from reference.spectral_galerkin_reference import (
    BeamParameters,
    SpectralGalerkinRotatingBeam,
)
from reference.rotating_beam_reference import (
    exact_cantilever_frequency,
    make_coupled,
    make_oop,
)


@pytest.mark.parametrize("omega", [0.0, 100.0, 300.0])
def test_spectral_galerkin_frequencies_agree_with_refined_fem(omega):
    spec = SpectralGalerkinRotatingBeam(omega, order=18)
    f_c = spec.coupled_frequencies(4)
    f_w = spec.out_of_plane_frequencies(4)
    fem_c = make_coupled(omega, 64).frequencies(4)
    fem_w = make_oop(omega, 64).frequencies(4)
    # The 64-element FEM is a same-theory comparator, not exact truth.
    # Axial-dominated branch is the slowest-converging mode.
    np.testing.assert_allclose(f_c, fem_c, rtol=7e-5, atol=2e-5)
    np.testing.assert_allclose(f_w, fem_w, rtol=5e-5, atol=2e-5)


def test_spectral_galerkin_stationary_first_modes_match_exact_eb():
    p = BeamParameters()
    exact = exact_cantilever_frequency(1, p.E, p.I, p.rho, p.A, p.L)
    spec = SpectralGalerkinRotatingBeam(0.0, order=12, parameters=p)
    np.testing.assert_allclose(spec.coupled_frequencies(1)[0], exact, rtol=2e-8)
    np.testing.assert_allclose(spec.out_of_plane_frequencies(1)[0], exact, rtol=2e-8)


def test_spectral_galerkin_p_refinement_is_stable_at_high_rotation():
    coarse = SpectralGalerkinRotatingBeam(300.0, order=14).coupled_frequencies(4)
    fine = SpectralGalerkinRotatingBeam(300.0, order=18).coupled_frequencies(4)
    # Cross-platform maximum observed relative change is 6.8e-5,
    # driven by the axial-dominated third coupled branch.
    np.testing.assert_allclose(fine, coarse, rtol=8e-5, atol=2e-5)


def test_spectral_galerkin_positive_hub_radius_matches_fem():
    p = BeamParameters(hub_radius=0.1)
    spec = SpectralGalerkinRotatingBeam(200.0, order=18, parameters=p)
    fem_c = make_coupled(200.0, 64, hub_radius=0.1).frequencies(4)
    fem_w = make_oop(200.0, 64, hub_radius=0.1).frequencies(4)
    np.testing.assert_allclose(spec.coupled_frequencies(4), fem_c, rtol=2e-4)
    np.testing.assert_allclose(spec.out_of_plane_frequencies(4), fem_w, rtol=5e-5)


def test_spectral_galerkin_gyro_matrix_is_skew_symmetric():
    spec = SpectralGalerkinRotatingBeam(125.0, order=10)
    _, C, _ = spec.coupled_matrices()
    np.testing.assert_allclose(C, -C.T, atol=1e-10)


def test_spectral_galerkin_rejects_invalid_physical_parameters():
    with pytest.raises(ValueError, match="hub_radius"):
        SpectralGalerkinRotatingBeam(
            0.0, parameters=BeamParameters(hub_radius=-0.1)
        )
