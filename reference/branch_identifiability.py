"""Branch-aware modal observations and finite-difference Jacobians.

The baseline modal labels are established at zero speed, continued across an
ordered dimensionless-speed grid with mass-weighted complex MAC, and then
matched to perturbed-parameter modal families at zero speed. Perturbed
frequencies are differentiated on those persistent branches, but returned in
the baseline's frequency-sorted observation order at each target speed so
they can be compared directly with the Stage 4A Jacobian.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment

from reference.identifiability import (
    DimensionlessParameterization,
    frequency_observations,
)
from reference.spectral_galerkin_reference import SpectralGalerkinRotatingBeam
from reference.mode_tracking import (
    align_mode_phase,
    modal_assurance_matrix,
)


def _coupled_eigenpairs(theta, omega_bar, order, n_modes, basis_family):
    parameters = DimensionlessParameterization.from_vector(theta)
    parameters.validate()
    beam = parameters.beam_parameters()
    model = SpectralGalerkinRotatingBeam(
        omega=float(omega_bar * parameters.omega_b),
        order=order,
        parameters=beam,
        basis_family=basis_family,
    )
    roots, modes = model.coupled_eigenpairs(
        n_modes=n_modes, mass_normalize=True
    )
    mass, _, _ = model.coupled_matrices()
    order_indices = np.argsort(roots.imag)
    roots = roots[order_indices]
    modes = modes[:, order_indices]
    scaled_real = np.abs(roots.real) / np.maximum(1.0, np.abs(roots))
    maximum_real = float(np.max(scaled_real))
    frequencies = roots.imag.astype(float)
    return frequencies, modes, mass, maximum_real


def track_coupled_branches(
    theta,
    speed_grid,
    order=16,
    n_modes=6,
    basis_family="legendre",
):
    """Track coupled modal branches from zero speed on a shared spectral basis.

    Returns frequencies in persistent branch order, coefficient-space modes,
    the raw frequency-order index for each branch, transition MAC scores, and
    row-wise assignment margins. A margin is the assigned MAC minus the best
    alternative in that row; it can be negative when the global Hungarian
    optimum sacrifices a row-local maximum to preserve one-to-one assignment.
    """
    speeds = np.asarray(speed_grid, dtype=float)
    if (
        speeds.ndim != 1
        or speeds.size < 2
        or np.any(~np.isfinite(speeds))
        or np.any(speeds < 0)
        or np.any(np.diff(speeds) <= 0)
        or abs(float(speeds[0])) > 1e-12
    ):
        raise ValueError("speed_grid must be strictly increasing and start at zero")
    if order < 4 or n_modes < 1:
        raise ValueError("order must be >=4 and n_modes must be positive")

    frequency_rows = []
    mode_rows = []
    assignment_rows = []
    mac_rows = []
    margin_rows = []
    previous_modes = None
    previous_mass = None

    for speed in speeds:
        frequencies, raw_modes, mass, _ = _coupled_eigenpairs(
            theta, float(speed), order, n_modes, basis_family
        )
        if previous_modes is None:
            assignment = np.arange(n_modes, dtype=int)
            tracked_modes = raw_modes.copy()
            tracked_frequencies = frequencies.copy()
            scores = np.ones(n_modes, dtype=float)
            margins = np.full(n_modes, np.inf, dtype=float)
        else:
            mac = modal_assurance_matrix(
                previous_modes, raw_modes, weight=previous_mass
            )
            rows, columns = linear_sum_assignment(1.0 - mac)
            assignment = np.empty(n_modes, dtype=int)
            assignment[rows] = columns
            scores = mac[np.arange(n_modes), assignment]
            alternatives = mac.copy()
            alternatives[np.arange(n_modes), assignment] = -np.inf
            margins = scores - np.max(alternatives, axis=1)
            tracked_modes = raw_modes[:, assignment].copy()
            for mode_index in range(n_modes):
                tracked_modes[:, mode_index] = align_mode_phase(
                    previous_modes[:, mode_index],
                    tracked_modes[:, mode_index],
                    weight=previous_mass,
                )
            tracked_frequencies = frequencies[assignment]

        frequency_rows.append(tracked_frequencies)
        mode_rows.append(tracked_modes)
        assignment_rows.append(assignment)
        mac_rows.append(scores)
        margin_rows.append(margins)
        previous_modes = tracked_modes
        previous_mass = mass

    return {
        "speeds": speeds.copy(),
        "frequencies": np.vstack(frequency_rows),
        "modes": np.stack(mode_rows, axis=0),
        "raw_order_indices": np.vstack(assignment_rows),
        "transition_mac": np.vstack(mac_rows),
        "transition_assignment_margin": np.vstack(margin_rows),
        "mass_matrix": previous_mass,
    }


def _match_parameter_family(reference, candidate):
    """Map candidate's zero-speed tracks onto the reference's branch labels."""
    mac = modal_assurance_matrix(
        reference["modes"][0],
        candidate["modes"][0],
        weight=reference["mass_matrix"],
    )
    rows, columns = linear_sum_assignment(1.0 - mac)
    assignment = np.empty(mac.shape[0], dtype=int)
    assignment[rows] = columns
    scores = mac[np.arange(mac.shape[0]), assignment]
    alternatives = mac.copy()
    alternatives[np.arange(mac.shape[0]), assignment] = -np.inf
    margins = scores - np.max(alternatives, axis=1)
    return assignment, scores, margins


def _mass_polarization(modes, mass):
    """Return axial and in-plane bending mass fractions for modal vectors."""
    vectors = np.asarray(modes)
    n = vectors.shape[1] // 2
    axial_mass = mass[:n, :n]
    bending_mass = mass[n:, n:]
    axial_rows, bending_rows = [], []
    for row in vectors:
        axial = np.real(np.diag(row[:n].conj().T @ axial_mass @ row[:n]))
        bending = np.real(np.diag(row[n:].conj().T @ bending_mass @ row[n:]))
        total = np.maximum(axial + bending, np.finfo(float).tiny)
        axial_rows.append(axial / total)
        bending_rows.append(bending / total)
    return np.asarray(axial_rows), np.asarray(bending_rows)

def branch_aware_jacobian(
    theta,
    target_speeds,
    tracking_grid=None,
    order=16,
    n_modes=6,
    basis_family="legendre",
    steps=None,
    minimum_mac=0.5,
):
    """Return baseline sorted frequencies and a branch-aware local Jacobian.

    The returned rows use baseline frequency ordering separately at each
    target speed, preserving compatibility with Stage 4A's observation vector.
    The finite-difference perturbations, however, are aligned by modal shape
    to the persistent baseline branches, not re-sorted independently.
    """
    x = np.asarray(theta, dtype=float)
    if x.shape != (3,):
        raise ValueError("theta must be [log_omega_b, hub_radius_ratio, alpha]")
    DimensionlessParameterization.from_vector(x).validate()
    targets = np.asarray(target_speeds, dtype=float)
    if (
        targets.ndim != 1
        or targets.size == 0
        or np.any(~np.isfinite(targets))
        or np.any(targets < 0)
        or np.any(np.diff(targets) < 0)
    ):
        raise ValueError("target_speeds must be a sorted nonnegative vector")

    if tracking_grid is None:
        maximum = float(np.max(targets))
        count = max(2, int(np.ceil(maximum / 0.125)) + 1)
        grid = np.linspace(0.0, maximum, count)
    else:
        grid = np.asarray(tracking_grid, dtype=float)
    if (
        grid.ndim != 1
        or grid.size < 2
        or abs(float(grid[0])) > 1e-12
        or np.any(np.diff(grid) <= 0)
    ):
        raise ValueError("tracking_grid must increase strictly from zero")
    target_indices = []
    for speed in targets:
        matches = np.flatnonzero(np.isclose(grid, speed, rtol=0.0, atol=1e-10))
        if matches.size != 1:
            raise ValueError(
                f"target speed {speed} must occur exactly once in tracking_grid"
            )
        target_indices.append(int(matches[0]))

    if steps is None:
        step_sizes = {
            1: (1e-5, 1e-4, 1e-3),
            2: tuple(float(x[2] * value) for value in (1e-4, 1e-3, 1e-2)),
        }
    else:
        if not isinstance(steps, dict) or set(steps) != {1, 2}:
            raise ValueError("steps must map parameter indices 1 and 2 to sequences")
        step_sizes = {key: tuple(float(v) for v in values) for key, values in steps.items()}
        if any(not values or any(not np.isfinite(v) or v <= 0 for v in values)
               for values in step_sizes.values()):
            raise ValueError("all finite-difference steps must be finite and positive")

    baseline_tracks = track_coupled_branches(
        x, grid, order, n_modes, basis_family
    )
    if np.min(baseline_tracks["transition_mac"][1:]) < minimum_mac:
        raise RuntimeError("baseline speed continuation fell below the MAC gate")

    baseline_frequency_sorted = []
    sorted_to_branch = []
    for index in target_indices:
        inverse = np.argsort(baseline_tracks["raw_order_indices"][index])
        sorted_to_branch.append(inverse)
        baseline_frequency_sorted.append(
            baseline_tracks["frequencies"][index, inverse]
        )
    baseline = np.vstack(baseline_frequency_sorted).reshape(-1)

    target_modes = baseline_tracks["modes"][target_indices]
    axial_fraction, bending_fraction = _mass_polarization(
        target_modes, baseline_tracks["mass_matrix"]
    )
    diagnostics = {
        "target_axial_mass_fraction": axial_fraction.tolist(),
        "target_bending_mass_fraction": bending_fraction.tolist(),
        "target_transition_mac": baseline_tracks["transition_mac"][target_indices].tolist(),
        "zero_speed_axial_mass_fraction": axial_fraction[0].tolist(),
        "zero_speed_bending_mass_fraction": bending_fraction[0].tolist(),
        "minimum_baseline_transition_mac": float(
            np.min(baseline_tracks["transition_mac"][1:])
        ),
        "minimum_baseline_assignment_margin": float(
            np.min(baseline_tracks["transition_assignment_margin"][1:])
        ),
        "minimum_parameter_match_mac": 1.0,
        "minimum_parameter_assignment_margin": float("inf"),
        "minimum_perturbed_transition_mac": 1.0,
        "minimum_perturbed_assignment_margin": float("inf"),
        "step_results": [],
    }
    jacobians = {}
    for parameter_index in (1, 2):
        for step in step_sizes[parameter_index]:
            plus_theta = x.copy()
            minus_theta = x.copy()
            plus_theta[parameter_index] += step
            minus_theta[parameter_index] -= step
            if parameter_index == 1 and minus_theta[1] <= 0:
                raise ValueError("hub-ratio step must remain strictly positive")

            plus = track_coupled_branches(
                plus_theta, grid, order, n_modes, basis_family
            )
            minus = track_coupled_branches(
                minus_theta, grid, order, n_modes, basis_family
            )
            plus_map, plus_match, plus_margin = _match_parameter_family(baseline_tracks, plus)
            minus_map, minus_match, minus_margin = _match_parameter_family(baseline_tracks, minus)
            diagnostics["minimum_parameter_match_mac"] = min(
                diagnostics["minimum_parameter_match_mac"],
                float(np.min(plus_match)),
                float(np.min(minus_match)),
            )
            diagnostics["minimum_parameter_assignment_margin"] = min(
                diagnostics["minimum_parameter_assignment_margin"],
                float(np.min(plus_margin)),
                float(np.min(minus_margin)),
            )
            diagnostics["minimum_perturbed_transition_mac"] = min(
                diagnostics["minimum_perturbed_transition_mac"],
                float(np.min(plus["transition_mac"][1:])),
                float(np.min(minus["transition_mac"][1:])),
            )
            diagnostics["minimum_perturbed_assignment_margin"] = min(
                diagnostics["minimum_perturbed_assignment_margin"],
                float(np.min(plus["transition_assignment_margin"][1:])),
                float(np.min(minus["transition_assignment_margin"][1:])),
            )
            if min(np.min(plus_match), np.min(minus_match),
                   np.min(plus["transition_mac"][1:]),
                   np.min(minus["transition_mac"][1:])) < minimum_mac:
                raise RuntimeError(
                    f"branch correspondence fell below MAC gate {minimum_mac}"
                )

            derivative_rows = []
            for target_position, grid_index in enumerate(target_indices):
                order_at_baseline = sorted_to_branch[target_position]
                plus_sorted = plus["frequencies"][grid_index, plus_map][order_at_baseline]
                minus_sorted = minus["frequencies"][grid_index, minus_map][order_at_baseline]
                derivative_rows.append((plus_sorted - minus_sorted) / (2.0 * step))
            derivative = np.vstack(derivative_rows).reshape(-1)
            jacobians[(parameter_index, step)] = derivative
            diagnostics["step_results"].append({
                "parameter_index": parameter_index,
                "parameter_name": ("hub_radius_ratio" if parameter_index == 1 else "alpha"),
                "step": float(step),
                "minimum_plus_parameter_match_mac": float(np.min(plus_match)),
                "minimum_minus_parameter_match_mac": float(np.min(minus_match)),
                "minimum_plus_parameter_assignment_margin": float(np.min(plus_margin)),
                "minimum_minus_parameter_assignment_margin": float(np.min(minus_margin)),
                "minimum_plus_transition_mac": float(np.min(plus["transition_mac"][1:])),
                "minimum_minus_transition_mac": float(np.min(minus["transition_mac"][1:])),
                "minimum_plus_transition_assignment_margin": float(np.min(plus["transition_assignment_margin"][1:])),
                "minimum_minus_transition_assignment_margin": float(np.min(minus["transition_assignment_margin"][1:])),
            })

    jacobian = np.empty((baseline.size, 3), dtype=float)
    jacobian[:, 0] = baseline
    selected_steps = {}
    for parameter_index in (1, 2):
        steps_for_parameter = step_sizes[parameter_index]
        selected_step = steps_for_parameter[0]
        selected_steps[parameter_index] = selected_step
        jacobian[:, parameter_index] = jacobians[(parameter_index, selected_step)]

    diagnostics["selected_steps"] = {
        "hub_ratio": selected_steps[1],
        "alpha": selected_steps[2],
    }
    diagnostics["branch_frequencies"] = baseline_tracks["frequencies"][
        target_indices
    ].tolist()
    diagnostics["raw_frequency_order_indices"] = baseline_tracks[
        "raw_order_indices"
    ][target_indices].tolist()
    diagnostics["branch_aware_jacobian"] = jacobian.tolist()
    diagnostics["sorted_frequency_baseline"] = baseline.reshape(
        len(targets), n_modes
    ).tolist()
    diagnostics["jacobian_by_step"] = {
        f"{index}:{step:.12g}": value.tolist()
        for (index, step), value in jacobians.items()
    }
    return baseline, jacobian, diagnostics
