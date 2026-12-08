"""Branch tracking for compliant-root damped rotating-beam modes.

The tracker uses mass-weighted complex MAC and a global Hungarian assignment.
It is separate from the frequency-ordered forward diagnostic: branch identity
is now explicit for subsequent nuisance-parameter Jacobians.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment

from reference.compliant_root_rotating_beam import DimensionlessCompliantRootBeam
from reference.mode_tracking import align_mode_phase, modal_assurance_matrix


def match_compliant_root_mode_family(
    reference_modes,
    candidate_modes,
    mass_matrix,
    minimum_mac: float = 0.5,
):
    """Match candidate modes to reference branch labels and align their phase."""
    reference = np.asarray(reference_modes, dtype=complex)
    candidate = np.asarray(candidate_modes, dtype=complex)
    mass = np.asarray(mass_matrix)
    if reference.ndim != 2 or candidate.ndim != 2:
        raise ValueError("mode arrays must be two-dimensional")
    if reference.shape[0] != candidate.shape[0]:
        raise ValueError("reference and candidate modes must share the same DOF basis")
    if reference.shape[1] != candidate.shape[1]:
        raise ValueError("reference and candidate mode counts must match")
    if mass.shape != (reference.shape[0], reference.shape[0]):
        raise ValueError("mass matrix dimension must match modal DOFs")
    if not 0.0 <= minimum_mac <= 1.0:
        raise ValueError("minimum_mac must lie in [0,1]")

    mac = modal_assurance_matrix(reference, candidate, weight=mass)
    rows, columns = linear_sum_assignment(1.0 - mac)
    assignment = np.empty(reference.shape[1], dtype=int)
    assignment[rows] = columns
    scores = mac[np.arange(reference.shape[1]), assignment]
    alternatives = mac.copy()
    alternatives[np.arange(reference.shape[1]), assignment] = -np.inf
    margins = scores - np.max(alternatives, axis=1)
    if float(np.min(scores)) < minimum_mac:
        raise RuntimeError(
            f"parameter-family mode correspondence fell below MAC gate {minimum_mac}"
        )

    aligned = candidate[:, assignment].copy()
    for i in range(aligned.shape[1]):
        aligned[:, i] = align_mode_phase(reference[:, i], aligned[:, i], weight=mass)
    return {
        "assignment": assignment,
        "scores": scores,
        "margins": margins,
        "mac_matrix": mac,
        "aligned_modes": aligned,
    }


def _track_sequence(
    theta,
    speed_grid,
    order,
    n_modes,
    root_axial_ratio,
    root_transverse_ratio,
    root_rotation_ratio,
    root_relaxation_time,
    minimum_mac,
    out_of_plane,
):
    speeds = np.asarray(speed_grid, dtype=float)
    if (
        speeds.ndim != 1
        or speeds.size < 2
        or np.any(~np.isfinite(speeds))
        or np.any(speeds < 0.0)
        or np.any(np.diff(speeds) <= 0.0)
        or abs(float(speeds[0])) > 1e-12
    ):
        raise ValueError("speed_grid must increase strictly and start at zero")
    if order < 4 or n_modes < 1:
        raise ValueError("order must be >=4 and n_modes must be positive")
    if not 0.0 <= minimum_mac <= 1.0:
        raise ValueError("minimum_mac must lie in [0,1]")

    frequency_rows = []
    damping_rows = []
    decay_rows = []
    mode_rows = []
    assignment_rows = []
    mac_rows = []
    margin_rows = []
    previous_modes = None
    mass = None

    for speed in speeds:
        model = DimensionlessCompliantRootBeam(
            theta,
            omega_bar=float(speed),
            order=order,
            root_axial_ratio=root_axial_ratio,
            root_transverse_ratio=root_transverse_ratio,
            root_rotation_ratio=root_rotation_ratio,
            root_relaxation_time=root_relaxation_time,
        )
        result = (
            model.out_of_plane_eigenpairs(n_modes=n_modes)
            if out_of_plane
            else model.eigenpairs(n_modes=n_modes)
        )
        current_modes = result["modes"]
        current_mass = result["matrices"]["M"]
        raw_frequencies = result["frequencies"]
        raw_damping = result["damping_ratios"]
        raw_decay = result["decay_rates"]

        if previous_modes is None:
            assignment = np.arange(n_modes, dtype=int)
            tracked_modes = current_modes.copy()
            scores = np.ones(n_modes, dtype=float)
            margins = np.full(n_modes, np.inf, dtype=float)
        else:
            mac = modal_assurance_matrix(
                previous_modes, current_modes, weight=mass
            )
            rows, columns = linear_sum_assignment(1.0 - mac)
            assignment = np.empty(n_modes, dtype=int)
            assignment[rows] = columns
            scores = mac[np.arange(n_modes), assignment]
            alternatives = mac.copy()
            alternatives[np.arange(n_modes), assignment] = -np.inf
            margins = scores - np.max(alternatives, axis=1)
            if float(np.min(scores)) < minimum_mac:
                raise RuntimeError(
                    f"speed continuation fell below MAC gate {minimum_mac} "
                    f"at dimensionless speed {speed}"
                )
            tracked_modes = current_modes[:, assignment].copy()
            for i in range(n_modes):
                tracked_modes[:, i] = align_mode_phase(
                    previous_modes[:, i], tracked_modes[:, i], weight=mass
                )

        frequency_rows.append(raw_frequencies[assignment])
        damping_rows.append(raw_damping[assignment])
        decay_rows.append(raw_decay[assignment])
        mode_rows.append(tracked_modes)
        assignment_rows.append(assignment)
        mac_rows.append(scores)
        margin_rows.append(margins)
        previous_modes = tracked_modes
        mass = current_mass

    return {
        "speeds": speeds.copy(),
        "frequencies": np.vstack(frequency_rows),
        "damping_ratios": np.vstack(damping_rows),
        "decay_rates": np.vstack(decay_rows),
        "modes": np.stack(mode_rows, axis=0),
        "raw_frequency_order_indices": np.vstack(assignment_rows),
        "transition_mac": np.vstack(mac_rows),
        "transition_assignment_margin": np.vstack(margin_rows),
        "mass_matrix": mass,
        "out_of_plane": bool(out_of_plane),
    }


def track_compliant_root_coupled_branches(
    theta,
    speed_grid,
    order=16,
    n_modes=6,
    root_axial_ratio=1e3,
    root_transverse_ratio=1e3,
    root_rotation_ratio=1e3,
    root_relaxation_time=0.0,
    minimum_mac=0.5,
):
    """Track coupled axial/in-plane branches over an ordered dimensionless-speed grid."""
    return _track_sequence(
        theta, speed_grid, order, n_modes,
        root_axial_ratio, root_transverse_ratio, root_rotation_ratio,
        root_relaxation_time, minimum_mac, out_of_plane=False,
    )


def track_compliant_root_out_of_plane_branches(
    theta,
    speed_grid,
    order=16,
    n_modes=6,
    root_axial_ratio=1e3,
    root_transverse_ratio=1e3,
    root_rotation_ratio=1e3,
    root_relaxation_time=0.0,
    minimum_mac=0.5,
):
    """Track out-of-plane bending branches over an ordered dimensionless-speed grid."""
    return _track_sequence(
        theta, speed_grid, order, n_modes,
        root_axial_ratio, root_transverse_ratio, root_rotation_ratio,
        root_relaxation_time, minimum_mac, out_of_plane=True,
    )
