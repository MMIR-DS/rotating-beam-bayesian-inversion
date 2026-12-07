"""Model-form comparison tests: Euler-Bernoulli versus Timoshenko."""
import numpy as np
import pytest

from reference.spectral_galerkin_reference import (
    BeamParameters,
    SpectralGalerkinRotatingBeam,
)
from reference.timoshenko_spectral_reference import (
    TimoshenkoParameters,
    TimoshenkoSpectralBeam,
)


def test_timoshenko_first_frequency_is_lower_than_eb_for_same_beam():
    p = TimoshenkoParameters()
    timo = TimoshenkoSpectralBeam(0.0, order=18, parameters=p).frequencies(1)[0]
    eb = SpectralGalerkinRotatingBeam(
        0.0,
        order=18,
        parameters=BeamParameters(
            E=p.E, A=p.A, I=p.I, rho=p.rho, L=p.L,
            hub_radius=p.hub_radius,
        ),
    ).out_of_plane_frequencies(1)[0]
    assert timo < eb


def test_timoshenko_model_form_gap_decreases_for_more_slender_beam():
    short = TimoshenkoParameters(L=1.0)
    long = TimoshenkoParameters(L=2.0)
    f_t_short = TimoshenkoSpectralBeam(0.0, order=18, parameters=short).frequencies(1)[0]
    f_e_short = SpectralGalerkinRotatingBeam(
        0.0, 18, BeamParameters(E=short.E, A=short.A, I=short.I,
                                rho=short.rho, L=short.L)
    ).out_of_plane_frequencies(1)[0]
    f_t_long = TimoshenkoSpectralBeam(0.0, order=18, parameters=long).frequencies(1)[0]
    f_e_long = SpectralGalerkinRotatingBeam(
        0.0, 18, BeamParameters(E=long.E, A=long.A, I=long.I,
                                rho=long.rho, L=long.L)
    ).out_of_plane_frequencies(1)[0]
    gap_short = (f_e_short - f_t_short) / f_t_short
    gap_long = (f_e_long - f_t_long) / f_t_long
    assert gap_short > 0
    assert gap_long < gap_short


def test_rotating_timoshenko_frequency_increases_with_hub_radius_and_speed():
    p0 = TimoshenkoParameters(hub_radius=0.0)
    p1 = TimoshenkoParameters(hub_radius=0.1)
    f_stationary = TimoshenkoSpectralBeam(0.0, 18, p0).frequencies(1)[0]
    f_rotating = TimoshenkoSpectralBeam(100.0, 18, p0).frequencies(1)[0]
    f_hub = TimoshenkoSpectralBeam(100.0, 18, p1).frequencies(1)[0]
    assert f_rotating > f_stationary
    assert f_hub > f_rotating


def test_timoshenko_mass_and_stiffness_are_symmetric_positive():
    system = TimoshenkoSpectralBeam(150.0, order=12)
    M, K = system.matrices()
    np.testing.assert_allclose(M, M.T, atol=1e-12)
    np.testing.assert_allclose(K, K.T, atol=1e-8)
    assert np.min(np.linalg.eigvalsh(M)) > 0
    assert np.min(np.linalg.eigvalsh(K)) > 0


def test_timoshenko_rejects_invalid_shear_parameters():
    with pytest.raises(ValueError, match="poisson_ratio"):
        TimoshenkoSpectralBeam(
            0.0, parameters=TimoshenkoParameters(poisson_ratio=0.8)
        )
