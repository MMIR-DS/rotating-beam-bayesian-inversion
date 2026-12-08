"""Tests for dimensionless coupled mode tracking and polarization."""
import numpy as np

from reference.coupled_mode_sweep import run_dimensionless_coupled_sweep


def test_low_speed_coupled_modes_retain_bending_and_axial_polarization():
    rows, summary = run_dimensionless_coupled_sweep(
        alpha=70.0,
        hub_radius_ratio=0.1,
        max_speed_ratio=0.1,
        speed_step=0.05,
        order=12,
        basis_family="legendre",
        n_modes=6,
    )
    assert summary["accepted_speed_points"] == 3
    zero = [row for row in rows if row["dimensionless_speed"] == 0.0]
    assert len(zero) == 6
    assert all(row["bending_mass_fraction"] > 0.99 for row in zero[:3])
    assert zero[3]["axial_mass_fraction"] > 0.99
    assert min(row["transition_mac"] for row in rows if row["dimensionless_speed"] > 0) > 0.99
    assert np.isfinite(summary["minimum_relative_gap_tracks_3_4"])
