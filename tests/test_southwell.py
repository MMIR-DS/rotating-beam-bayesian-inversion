"""Regression checks for low-speed Southwell coefficients."""
import pytest

from reference.spectral_galerkin_reference import BeamParameters
from reference.southwell import run_southwell_study


def _fit(study, branch, window=0.05):
    return next(
        row["southwell_coefficient"] for row in study["fits"]
        if row["branch"] == branch and row["fit_max_dimensionless_speed"] == window
    )


def test_flapwise_and_uncoupled_chordwise_southwell_coefficients():
    study = run_southwell_study(
        order=16, basis_family="legendre",
        speed_ratios=[0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.1],
        parameters=BeamParameters(),
        fit_windows=(0.05, 0.1),
    )
    flap = _fit(study, "out_of_plane_flap_first")
    chordwise = _fit(study, "inplane_bending_without_gyro")
    assert flap == pytest.approx(1.193, abs=0.003)
    assert chordwise == pytest.approx(flap - 1.0, abs=0.003)


def test_removing_minus_omega_squared_mass_adds_one_to_low_speed_slope():
    study = run_southwell_study(
        order=16, basis_family="legendre",
        speed_ratios=[0.0, 0.005, 0.01, 0.015, 0.02, 0.025, 0.05],
        parameters=BeamParameters(),
        fit_windows=(0.025, 0.05),
    )
    with_term = _fit(study, "coupled_inplane_with_minus_omega2M", 0.025)
    without_term = _fit(study, "coupled_inplane_without_minus_omega2M", 0.025)
    assert without_term - with_term == pytest.approx(1.0, abs=0.01)
