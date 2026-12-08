"""Fixed-physical-speed modal frequency and shape observation operators.

The baseline physical speeds are held fixed while parameter perturbations
change omega_b and therefore Omega_bar = Omega_physical / omega_b(theta).
This is a theoretical modal observation model, not a calibrated sensor model.
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import eig
from scipy.optimize import linear_sum_assignment

from reference.branch_identifiability import _match_parameter_family
from reference.dimensionless_rotating_beam import DimensionlessRotatingBeam
from reference.identifiability import DimensionlessParameterization
from reference.mode_tracking import align_mode_phase, modal_assurance_matrix
from reference.measurement_operators import (
    align_parameter_tracks,
    evaluate_branch_shape_observations,
    shape_feature_vector,
)


def track_dimensionless_coupled_branches(
    theta, speed_grid, order=16, n_modes=6, basis_family="legendre"
):
    """Track coupled modes from the dimensionless QEP to avoid scale conditioning.

    Frequencies are returned in physical rad/s for compatibility with the
    measurement operators. Modal coefficient vectors and mass matrix remain
    dimensionless; the mass metric is consistent across omega_b perturbations.
    """
    parameters = DimensionlessParameterization.from_vector(theta)
    parameters.validate()
    speeds = np.asarray(speed_grid, dtype=float)
    if (speeds.ndim != 1 or speeds.size < 2 or np.any(~np.isfinite(speeds))
            or np.any(speeds < 0) or np.any(np.diff(speeds) <= 0)
            or abs(float(speeds[0])) > 1e-12):
        raise ValueError("speed_grid must increase strictly from zero")
    frequency_rows, mode_rows, assignment_rows, mac_rows = [], [], [], []
    previous_modes = previous_mass = None
    for speed in speeds:
        model = DimensionlessRotatingBeam(
            omega=float(speed * parameters.omega_b),
            order=order,
            parameters=parameters.beam_parameters(),
            basis_family=basis_family,
        )
        mass, damping, stiffness = model.coupled_matrices()
        left, right = model._state_pencil(mass, damping, stiffness)
        values, vectors = eig(left, right, right=True)
        positive = np.flatnonzero(np.isfinite(values) & (values.imag > 1e-10))
        positive = positive[np.argsort(values[positive].imag)][:n_modes]
        if positive.size < n_modes:
            raise RuntimeError("dimensionless QEP returned too few positive modes")
        roots = values[positive]
        scaled_real = np.abs(roots.real) / np.maximum(1.0, np.abs(roots))
        if float(np.max(scaled_real)) > 2e-7:
            raise RuntimeError("dimensionless QEP real-part gate failed")
        raw_modes = vectors[:mass.shape[0], positive]
        modal_mass = np.real(np.diag(raw_modes.conj().T @ mass @ raw_modes))
        if np.any(modal_mass <= 0):
            raise RuntimeError("dimensionless QEP returned nonpositive modal mass")
        raw_modes = raw_modes / np.sqrt(modal_mass)[None, :]
        raw_frequencies = roots.imag * parameters.omega_b
        if previous_modes is None:
            assignment = np.arange(n_modes, dtype=int)
            tracked_modes = raw_modes.copy()
            tracked_frequencies = raw_frequencies.copy()
            scores = np.ones(n_modes)
        else:
            mac = modal_assurance_matrix(previous_modes, raw_modes, weight=previous_mass)
            rows, columns = linear_sum_assignment(1.0 - mac)
            assignment = np.empty(n_modes, dtype=int)
            assignment[rows] = columns
            scores = mac[np.arange(n_modes), assignment]
            tracked_modes = raw_modes[:, assignment].copy()
            for j in range(n_modes):
                tracked_modes[:, j] = align_mode_phase(
                    previous_modes[:, j], tracked_modes[:, j], weight=previous_mass
                )
            tracked_frequencies = raw_frequencies[assignment]
        frequency_rows.append(tracked_frequencies)
        mode_rows.append(tracked_modes)
        assignment_rows.append(assignment)
        mac_rows.append(scores)
        previous_modes, previous_mass = tracked_modes, mass
    return {
        "speeds": speeds.copy(),
        "frequencies": np.vstack(frequency_rows),
        "modes": np.stack(mode_rows),
        "raw_order_indices": np.vstack(assignment_rows),
        "transition_mac": np.vstack(mac_rows),
        "mass_matrix": previous_mass,
    }


def _tracking_grid(target_speeds, step):
    targets = np.asarray(target_speeds, dtype=float)
    if targets.ndim != 1 or targets.size == 0 or np.any(targets < 0):
        raise ValueError("target_speeds must be a nonempty nonnegative vector")
    if np.any(~np.isfinite(targets)) or step <= 0 or not np.isfinite(step):
        raise ValueError("target speeds and tracking step must be finite")
    maximum = float(np.max(targets))
    count = max(2, int(np.ceil(maximum / step)) + 1)
    dense = np.linspace(0.0, maximum, count)
    extras = []
    for target in targets:
        nearest = int(np.argmin(np.abs(dense - target)))
        if abs(float(dense[nearest] - target)) <= 1e-10:
            # Preserve the exact target value so the observation lookup finds
            # one, and only one, grid entry within its matching tolerance.
            dense[nearest] = target
        else:
            extras.append(float(target))
    return np.unique(np.concatenate((dense, np.asarray(extras, dtype=float))))


def _dimensionless_targets(theta, physical_speeds):
    parameters = DimensionlessParameterization.from_vector(theta)
    parameters.validate()
    physical = np.asarray(physical_speeds, dtype=float)
    if physical.ndim != 1 or physical.size == 0:
        raise ValueError("physical_speeds must be a nonempty vector")
    if np.any(~np.isfinite(physical)) or np.any(physical < 0):
        raise ValueError("physical_speeds must be finite and nonnegative")
    return physical / parameters.omega_b


def evaluate_fixed_physical_shapes(
    theta,
    physical_speeds,
    sensor_positions,
    tracking_step=0.125,
    order=16,
    n_modes=6,
    tracks=None,
):
    """Evaluate branch-aligned normalized shapes at fixed physical speeds."""
    targets = _dimensionless_targets(theta, physical_speeds)
    grid = _tracking_grid(targets, tracking_step)
    return evaluate_branch_shape_observations(
        theta, targets, grid, sensor_positions,
        order=order, n_modes=n_modes, tracks=tracks,
    )


def _branch_shape_features(result, branch_classes, sensor_count):
    branches = [
        i for i, label in enumerate(branch_classes)
        if label in {"axial", "bending"}
    ]
    components = {
        i: (0 if label == "axial" else 1)
        for i, label in enumerate(branch_classes)
        if label in {"axial", "bending"}
    }
    values = shape_feature_vector(result["sensor_values"], branches, components)
    return values, branches


def fixed_physical_measurement_jacobians(
    theta,
    baseline_dimensionless_speeds,
    sensor_positions=(0.25, 0.5, 0.75, 0.9),
    tracking_step=0.125,
    order=16,
    n_modes=6,
    minimum_mac=0.5,
    steps=None,
):
    """Return frequency and normalized-shape Jacobians at fixed physical Ω.

    Baseline physical speeds are formed from the supplied dimensionless speeds
    and baseline omega_b. Each perturbed evaluation recomputes its own
    dimensionless target and tracking speeds. The output frequency rows are
    speed-major and sorted by the baseline frequency ordering.
    """
    x = np.asarray(theta, dtype=float)
    if x.shape != (3,):
        raise ValueError("theta must be [log_omega_b, hub_ratio, alpha]")
    parameters = DimensionlessParameterization.from_vector(x)
    parameters.validate()
    ratios = np.asarray(baseline_dimensionless_speeds, dtype=float)
    if ratios.ndim != 1 or ratios.size == 0 or np.any(~np.isfinite(ratios)) or np.any(ratios < 0):
        raise ValueError("baseline_dimensionless_speeds must be finite and nonnegative")
    if np.any(np.diff(ratios) < 0):
        raise ValueError("baseline speeds must be sorted")
    physical_speeds = ratios * parameters.omega_b
    sensors = np.asarray(sensor_positions, dtype=float)

    baseline_targets = _dimensionless_targets(x, physical_speeds)
    baseline_grid = _tracking_grid(baseline_targets, tracking_step)
    baseline_tracks = track_dimensionless_coupled_branches(
        x, baseline_grid, order=order, n_modes=n_modes, basis_family="legendre"
    )
    if np.min(baseline_tracks["transition_mac"][1:]) < minimum_mac:
        raise RuntimeError("baseline branch continuation fell below the MAC gate")
    baseline_eval = evaluate_branch_shape_observations(
        x, baseline_targets, baseline_grid, sensors, order=order,
        n_modes=n_modes, tracks=baseline_tracks,
    )
    axial_fraction = baseline_eval["axial_mass_fraction"][0]
    branch_classes = [
        "axial" if value >= 0.8 else
        "bending" if value <= 0.2 else "mixed"
        for value in axial_fraction
    ]
    baseline_shape, selected_branches = _branch_shape_features(
        baseline_eval, branch_classes, len(sensors)
    )

    # Baseline frequency order is recorded separately at every observation speed.
    target_indices = [
        int(np.flatnonzero(np.isclose(baseline_grid, speed, atol=1e-10, rtol=0.0))[0])
        for speed in baseline_targets
    ]
    sorted_to_branch = [
        np.argsort(baseline_tracks["raw_order_indices"][idx])
        for idx in target_indices
    ]
    baseline_frequency = np.vstack([
        baseline_tracks["frequencies"][idx, order_map]
        for idx, order_map in zip(target_indices, sorted_to_branch)
    ]).reshape(-1)

    if steps is None:
        step_map = {0: (1e-5, 3e-5), 1: (1e-5, 1e-4), 2: (1e-4*x[2], 1e-3*x[2])}
    else:
        step_map = {int(k): tuple(float(v) for v in values) for k, values in steps.items()}
    for index in (0, 1, 2):
        if index not in step_map or not step_map[index]:
            raise ValueError("steps must provide nonempty sequences for parameters 0, 1, 2")
        if any(not np.isfinite(h) or h <= 0 for h in step_map[index]):
            raise ValueError("all finite-difference steps must be positive and finite")
    if min(step_map[1]) >= x[1]:
        raise ValueError("hub-ratio steps must remain strictly positive")

    frequency_derivatives = {}
    shape_derivatives = {}
    diagnostics = {
        "physical_speeds": physical_speeds.tolist(),
        "baseline_dimensionless_speeds": baseline_targets.tolist(),
        "branch_classes": branch_classes,
        "selected_shape_branches": selected_branches,
        "minimum_baseline_transition_mac": float(np.min(baseline_tracks["transition_mac"][1:])),
        "minimum_parameter_match_mac": 1.0,
        "minimum_perturbed_transition_mac": 1.0,
        "step_results": [],
    }

    for parameter_index in (0, 1, 2):
        for step in step_map[parameter_index]:
            plus_theta, minus_theta = x.copy(), x.copy()
            plus_theta[parameter_index] += step
            minus_theta[parameter_index] -= step
            if parameter_index == 1 and minus_theta[1] <= 0:
                raise ValueError("hub-ratio perturbation crossed zero")

            evaluations = []
            for candidate_theta in (plus_theta, minus_theta):
                candidate_targets = _dimensionless_targets(candidate_theta, physical_speeds)
                candidate_grid = _tracking_grid(candidate_targets, tracking_step)
                candidate_tracks = track_dimensionless_coupled_branches(
                    candidate_theta, candidate_grid, order, n_modes, "legendre"
                )
                mapping, scores, _ = _match_parameter_family(
                    baseline_tracks, candidate_tracks
                )
                aligned_tracks = align_parameter_tracks(baseline_tracks, candidate_tracks)
                min_transition = float(np.min(candidate_tracks["transition_mac"][1:]))
                diagnostics["minimum_parameter_match_mac"] = min(
                    diagnostics["minimum_parameter_match_mac"], float(np.min(scores))
                )
                diagnostics["minimum_perturbed_transition_mac"] = min(
                    diagnostics["minimum_perturbed_transition_mac"], min_transition
                )
                if min(np.min(scores), min_transition) < minimum_mac:
                    raise RuntimeError("perturbed branch correspondence fell below MAC gate")
                shape_eval = evaluate_branch_shape_observations(
                    candidate_theta, candidate_targets, candidate_grid, sensors,
                    order=order, n_modes=n_modes, tracks=aligned_tracks,
                )
                candidate_target_indices = [
                    int(np.flatnonzero(np.isclose(candidate_grid, speed, atol=1e-10, rtol=0.0))[0])
                    for speed in candidate_targets
                ]
                candidate_frequency = np.vstack([
                    candidate_tracks["frequencies"][idx, mapping][order_map]
                    for idx, order_map in zip(candidate_target_indices, sorted_to_branch)
                ]).reshape(-1)
                candidate_shape, _ = _branch_shape_features(
                    shape_eval, branch_classes, len(sensors)
                )
                evaluations.append((candidate_frequency, candidate_shape))
                diagnostics["step_results"].append({
                    "parameter_index": parameter_index,
                    "step": float(step),
                    "minimum_parameter_match_mac": float(np.min(scores)),
                    "minimum_perturbed_transition_mac": min_transition,
                    "maximum_dimensionless_target_speed": float(np.max(candidate_targets)),
                })

            plus_frequency, plus_shape = evaluations[0]
            minus_frequency, minus_shape = evaluations[1]
            frequency_derivatives[(parameter_index, step)] = (
                plus_frequency - minus_frequency
            ) / (2.0 * step)
            shape_derivatives[(parameter_index, step)] = (
                plus_shape - minus_shape
            ) / (2.0 * step)

    selected_frequency_steps = {0: min(step_map[0]), 1: min(step_map[1]), 2: min(step_map[2])}
    selected_shape_steps = dict(selected_frequency_steps)
    frequency_jacobian = np.column_stack([
        frequency_derivatives[(index, selected_frequency_steps[index])]
        for index in range(3)
    ])
    shape_jacobian = np.column_stack([
        shape_derivatives[(index, selected_shape_steps[index])]
        for index in range(3)
    ])

    # For normalized shapes, the log(omega_b) effect at fixed physical Ω is
    # entirely the induced change in dimensionless speed. Verify this identity
    # with a second finite-difference route holding theta's geometry fixed.
    h0 = selected_shape_steps[0]
    plus_ratio = ratios * np.exp(-h0)
    minus_ratio = ratios * np.exp(h0)
    plus_grid, minus_grid = _tracking_grid(plus_ratio, tracking_step), _tracking_grid(minus_ratio, tracking_step)
    plus_eval = evaluate_branch_shape_observations(
        x, plus_ratio, plus_grid, sensors, order=order, n_modes=n_modes,
        tracks=track_dimensionless_coupled_branches(x, plus_grid, order, n_modes, "legendre"),
    )
    minus_eval = evaluate_branch_shape_observations(
        x, minus_ratio, minus_grid, sensors, order=order, n_modes=n_modes,
        tracks=track_dimensionless_coupled_branches(x, minus_grid, order, n_modes, "legendre"),
    )
    plus_tracks = align_parameter_tracks(baseline_tracks, plus_eval["tracks"])
    minus_tracks = align_parameter_tracks(baseline_tracks, minus_eval["tracks"])
    plus_values = evaluate_branch_shape_observations(
        x, plus_ratio, plus_grid, sensors, order, n_modes, tracks=plus_tracks
    )
    minus_values = evaluate_branch_shape_observations(
        x, minus_ratio, minus_grid, sensors, order, n_modes, tracks=minus_tracks
    )
    plus_feature, _ = _branch_shape_features(plus_values, branch_classes, len(sensors))
    minus_feature, _ = _branch_shape_features(minus_values, branch_classes, len(sensors))
    chain_rule_fd = (plus_feature - minus_feature) / (2.0 * h0)
    chain_error = np.linalg.norm(chain_rule_fd - shape_jacobian[:, 0]) / max(
        np.linalg.norm(shape_jacobian[:, 0]), 1e-14
    )
    diagnostics["log_omega_shape_chain_rule_relative_error"] = float(chain_error)
    diagnostics["finite_difference_step_sensitivity"] = {}
    for index in (0, 1, 2):
        selected = step_map[index]
        if len(selected) > 1:
            small, large = min(selected), max(selected)
            for label, derivatives in (("frequency", frequency_derivatives), ("shape", shape_derivatives)):
                left = derivatives[(index, small)]
                right = derivatives[(index, large)]
                diagnostics["finite_difference_step_sensitivity"][f"{label}_{index}"] = float(
                    np.linalg.norm(right-left) / max(np.linalg.norm(left), 1e-14)
                )
    diagnostics["frequency_step_sizes"] = {str(k): list(v) for k, v in step_map.items()}
    diagnostics["selected_steps"] = {str(k): float(v) for k, v in selected_frequency_steps.items()}
    diagnostics["selected_branch_count"] = len(selected_branches)
    diagnostics["minimum_selected_branch_mac"] = min(
        diagnostics["minimum_baseline_transition_mac"],
        diagnostics["minimum_parameter_match_mac"],
        diagnostics["minimum_perturbed_transition_mac"],
    )
    return {
        "physical_speeds": physical_speeds,
        "dimensionless_speeds": baseline_targets,
        "frequencies": baseline_frequency,
        "frequency_jacobian": frequency_jacobian,
        "shape_features": baseline_shape,
        "shape_jacobian": shape_jacobian,
        "branch_classes": branch_classes,
        "diagnostics": diagnostics,
    }
