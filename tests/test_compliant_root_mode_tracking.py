import numpy as np
import pytest

from reference.compliant_root_rotating_beam import DimensionlessCompliantRootBeam
from reference.compliant_root_mode_tracking import (
    match_compliant_root_mode_family,
    track_compliant_root_coupled_branches,
    track_compliant_root_out_of_plane_branches,
)


def test_coupled_compliant_root_branches_track_across_speed():
    result = track_compliant_root_coupled_branches(
        theta=np.array([0.0, 0.1, 31.6]),
        speed_grid=np.linspace(0.0, 1.0, 5),
        order=8,
        n_modes=4,
        root_axial_ratio=1e3,
        root_transverse_ratio=1e3,
        root_rotation_ratio=1e3,
        root_relaxation_time=1e-3,
    )
    assert result["frequencies"].shape == (5, 4)
    assert result["modes"].shape == (5, 21, 4)
    assert result["transition_mac"].shape == (5, 4)
    assert np.min(result["transition_mac"][1:]) >= 0.5
    assert np.all(result["frequencies"] > 0.0)
    assert np.all(result["damping_ratios"] > 0.0)


def test_out_of_plane_compliant_root_branches_track_across_speed():
    result = track_compliant_root_out_of_plane_branches(
        theta=np.array([0.0, 0.1, 31.6]),
        speed_grid=np.linspace(0.0, 1.0, 5),
        order=8,
        n_modes=4,
        root_axial_ratio=1e3,
        root_transverse_ratio=1e3,
        root_rotation_ratio=1e3,
        root_relaxation_time=1e-3,
    )
    assert result["frequencies"].shape == (5, 4)
    assert result["modes"].shape == (5, 10, 4)
    assert np.min(result["transition_mac"][1:]) >= 0.5
    assert np.all(result["damping_ratios"] > 0.0)


def test_parameter_family_matching_uses_mass_weighted_mac():
    theta = np.array([0.0, 0.1, 31.6])
    candidate_theta = np.array([0.0, 0.1001, 31.6])
    kwargs = dict(
        omega_bar=0.0,
        order=8,
        root_axial_ratio=1e3,
        root_transverse_ratio=1e3,
        root_rotation_ratio=1e3,
        root_relaxation_time=1e-3,
    )
    baseline = DimensionlessCompliantRootBeam(theta, **kwargs).eigenpairs(n_modes=4)
    candidate = DimensionlessCompliantRootBeam(candidate_theta, **kwargs).eigenpairs(n_modes=4)
    matched = match_compliant_root_mode_family(
        baseline["modes"], candidate["modes"], baseline["matrices"]["M"],
        minimum_mac=0.5,
    )
    assert matched["assignment"].shape == (4,)
    assert np.min(matched["scores"]) >= 0.5
    assert matched["aligned_modes"].shape == (baseline["modes"].shape[0], 4)


def test_compliant_root_branch_tracker_rejects_bad_speed_grid():
    with pytest.raises(ValueError):
        track_compliant_root_coupled_branches(
            theta=np.array([0.0, 0.1, 31.6]),
            speed_grid=[0.1, 0.2],
            order=8,
            n_modes=4,
        )
