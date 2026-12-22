"""Fixed-physical-speed nuisance-parameter Jacobians for the compliant-root model.

Parameter coordinates:
[log(omega_b), hub_ratio, alpha, log(kappa_u), log(kappa_v),
 log(kappa_theta), log(t_root)].

The support stiffness ratios are dimensionless. t_root is the common physical
Kelvin-Voigt support relaxation time in seconds. Modal branches are tracked
with mass-weighted MAC and matched at zero speed under every perturbation.
"""
from __future__ import annotations

import numpy as np

from reference.compliant_root_rotating_beam import DimensionlessCompliantRootBeam
from reference.compliant_root_mode_tracking import (
    match_compliant_root_mode_family,
    track_compliant_root_coupled_branches,
    track_compliant_root_out_of_plane_branches,
)


PARAMETER_NAMES = (
    "log_omega_b",
    "hub_radius_ratio",
    "alpha",
    "log_root_axial_ratio",
    "log_root_transverse_ratio",
    "log_root_rotation_ratio",
    "log_root_relaxation_time",
)


def unpack_parameters(psi):
    values = np.asarray(psi, dtype=float)
    if values.shape != (7,) or np.any(~np.isfinite(values)):
        raise ValueError("psi must contain seven finite compliant-root parameters")
    theta = values[:3].copy()
    root = np.exp(values[3:])
    if np.any(~np.isfinite(root)) or np.any(root <= 0):
        raise ValueError("log root parameters must exponentiate to finite positive values")
    return theta, root[:3], float(root[3])


def _tracking_grid(target_speeds, step):
    targets = np.asarray(target_speeds, dtype=float)
    if targets.ndim != 1 or targets.size == 0:
        raise ValueError("target_speeds must be a nonempty vector")
    if np.any(~np.isfinite(targets)) or np.any(targets < 0):
        raise ValueError("target_speeds must be finite and nonnegative")
    if not np.isfinite(step) or step <= 0:
        raise ValueError("tracking step must be positive and finite")
    maximum = float(np.max(targets))
    count = max(1, int(np.ceil(maximum / step)))
    dense = np.linspace(0.0, maximum, count + 1)
    combined = np.sort(np.concatenate((dense, targets)))
    # Floating-point representations of a target and a dense-grid point can
    # differ by a few ulps. Cluster near-duplicates so each target resolves once.
    keep = np.ones(combined.size, dtype=bool)
    keep[1:] = np.diff(combined) > 1e-10
    return combined[keep]


def _track_one(psi, physical_speeds, order, n_modes, tracking_step, subsystem, minimum_mac):
    theta, root, relaxation_time = unpack_parameters(psi)
    omega_b = float(np.exp(theta[0]))
    target_speeds = np.asarray(physical_speeds, dtype=float) / omega_b
    grid = _tracking_grid(target_speeds, tracking_step)
    tracker = (
        track_compliant_root_coupled_branches
        if subsystem == "coupled"
        else track_compliant_root_out_of_plane_branches
    )
    tracks = tracker(
        theta,
        grid,
        order=order,
        n_modes=n_modes,
        root_axial_ratio=float(root[0]),
        root_transverse_ratio=float(root[1]),
        root_rotation_ratio=float(root[2]),
        root_relaxation_time=relaxation_time,
        minimum_mac=minimum_mac,
    )
    target_indices = []
    for speed in target_speeds:
        found = np.flatnonzero(np.isclose(grid, speed, rtol=0.0, atol=1e-10))
        if found.size != 1:
            raise RuntimeError("fixed-physical target speed not found exactly once in tracking grid")
        target_indices.append(int(found[0]))
    return tracks, grid, target_speeds, target_indices, omega_b


def _align_candidate_tracks(baseline, candidate, minimum_mac):
    match = match_compliant_root_mode_family(
        baseline["modes"][0],
        candidate["modes"][0],
        baseline["mass_matrix"],
        minimum_mac=minimum_mac,
    )
    mapping = match["assignment"]
    modes = candidate["modes"][:, :, mapping].copy()
    for branch in range(modes.shape[2]):
        overlap = np.vdot(
            baseline["modes"][0, :, branch],
            baseline["mass_matrix"] @ modes[0, :, branch],
        )
        phase = 1.0 + 0.0j if abs(overlap) == 0 else np.exp(-1j * np.angle(overlap))
        modes[:, :, branch] *= phase
    aligned = dict(candidate)
    aligned["modes"] = modes
    for key in ("frequencies", "damping_ratios", "decay_rates", "raw_frequency_order_indices"):
        aligned[key] = candidate[key][:, mapping]
    return aligned, float(np.min(match["scores"])), float(np.min(match["margins"]))


def _extract_observations(
    tracks,
    target_indices,
    omega_b,
    baseline_order_maps=None,
):
    if baseline_order_maps is None:
        order_maps = [
            np.argsort(tracks["raw_frequency_order_indices"][index])
            for index in target_indices
        ]
    else:
        order_maps = baseline_order_maps
    frequencies = np.vstack([
        tracks["frequencies"][index, order_map] * omega_b
        for index, order_map in zip(target_indices, order_maps)
    ]).reshape(-1)
    damping_ratios = np.vstack([
        tracks["damping_ratios"][index, order_map]
        for index, order_map in zip(target_indices, order_maps)
    ]).reshape(-1)
    sorted_order_maps = [
        np.argsort(tracks["frequencies"][index])
        for index in target_indices
    ]
    sorted_frequencies = np.vstack([
        tracks["frequencies"][index, order_map] * omega_b
        for index, order_map in zip(target_indices, sorted_order_maps)
    ]).reshape(-1)
    sorted_damping_ratios = np.vstack([
        tracks["damping_ratios"][index, order_map]
        for index, order_map in zip(target_indices, sorted_order_maps)
    ]).reshape(-1)
    return (
        frequencies, damping_ratios, order_maps,
        sorted_frequencies, sorted_damping_ratios,
    )




def _classify_coupled_shape_components(tracks, order, axial_threshold=0.8, bending_threshold=0.2):
    """Classify zero-speed coupled branches by axial/bending mass participation."""
    nu, nv = order + 1, order + 2
    mass = tracks["mass_matrix"]
    modes = tracks["modes"][0]
    Mu = mass[:nu, :nu]
    Mv = mass[nu:, nu:]
    labels = []
    fractions = []
    for branch in range(modes.shape[1]):
        u = modes[:nu, branch]
        v = modes[nu:, branch]
        axial_energy = float(np.real(np.vdot(u, Mu @ u)))
        bending_energy = float(np.real(np.vdot(v, Mv @ v)))
        total = axial_energy + bending_energy
        fraction = axial_energy / total if total > 0 else 0.5
        fractions.append(fraction)
        if fraction >= axial_threshold:
            labels.append(0)  # axial displacement channel
        elif fraction <= bending_threshold:
            labels.append(1)  # in-plane bending channel
        else:
            labels.append(-1)  # mixed at rest: omit from this simple channel model
    return np.asarray(labels, dtype=int), np.asarray(fractions, dtype=float)


def _reference_normalize_sensor_values(values, reference_sensor_indices, tolerance=1e-14):
    """Remove arbitrary complex modal scale/phase using fixed sensor references.

    values has shape (n_sensors, n_channels, n_modes); reference indices have
    shape (n_channels, n_modes). The reference sensor must be selected from
    the baseline and reused for all parameter perturbations.
    """
    samples = np.asarray(values, dtype=complex)
    references = np.asarray(reference_sensor_indices, dtype=int)
    if samples.ndim != 3 or references.shape != samples.shape[1:]:
        raise ValueError("reference indices must match channel/mode axes")
    if np.any(references < -1) or np.any(references >= samples.shape[0]):
        raise ValueError("reference sensor index is outside the sampled sensor array")
    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("tolerance must be finite and nonnegative")
    normalized = np.empty_like(samples)
    for channel in range(samples.shape[1]):
        for mode in range(samples.shape[2]):
            reference_index = references[channel, mode]
            if reference_index < 0:
                normalized[:, channel, mode] = 0.0
                continue
            reference = samples[reference_index, channel, mode]
            if not np.isfinite(reference) or abs(reference) <= tolerance:
                raise ValueError("fixed reference sensor is zero or near zero")
            normalized[:, channel, mode] = samples[:, channel, mode] / reference
    return normalized


def _normalization_jacobian(values, kind, reference_index=None):
    z = np.asarray(values, dtype=complex).reshape(-1)
    m = z.size
    x = np.concatenate((z.real, z.imag))
    def transform(raw):
        q = raw[:m] + 1j * raw[m:]
        if kind == 'reference':
            q = q / q[reference_index]
        elif kind == 'l2':
            q = q / np.linalg.norm(q)
        else:
            raise ValueError('unknown normalization')
        return np.concatenate((q.real, q.imag))
    H = np.empty((2*m, 2*m))
    h = 1e-6 * max(float(np.max(np.abs(x))), 1.0)
    for k in range(2*m):
        xp, xm = x.copy(), x.copy()
        xp[k] += h
        xm[k] -= h
        H[:, k] = (transform(xp) - transform(xm)) / (2*h)
    return H


def _propagated_shape_covariance(values, reference_index, relative_raw_sensor_noise):
    z = np.asarray(values, dtype=complex).reshape(-1)
    sigma = relative_raw_sensor_noise * float(np.max(np.abs(z)))
    H = _normalization_jacobian(z, 'reference', int(reference_index))
    return sigma*sigma * (H @ H.T)


def _fim_metrics_covariance(observation, jacobian, covariance, parameter_scales):
    y = np.asarray(observation, dtype=float)
    J = np.asarray(jacobian, dtype=float)
    C = np.asarray(covariance, dtype=float)
    scales = np.asarray(parameter_scales, dtype=float)
    if C.shape != (y.size, y.size) or J.shape != (y.size, 7):
        raise ValueError('observation, Jacobian and covariance dimensions are inconsistent')
    values, vectors = np.linalg.eigh(0.5 * (C + C.T))
    threshold = max(C.shape) * np.finfo(float).eps * max(float(np.max(values)), np.finfo(float).tiny)
    keep = values > threshold
    if not np.any(keep):
        raise ValueError('shape covariance has no positive eigenvalues')
    WJ = (vectors[:, keep].T @ J) / np.sqrt(values[keep, None])
    A = WJ * scales[None, :]
    singular = np.linalg.svd(A, compute_uv=False)
    tol = max(A.shape) * np.finfo(float).eps * singular[0]
    rank = int(np.count_nonzero(singular > tol))
    positive = singular[:rank]
    fim = A.T @ A
    condition = float(positive[0] / positive[-1]) if rank else float('inf')
    logp = float(2*np.sum(np.log(positive))) if rank else float('-inf')
    corr = None
    if rank == 7 and condition < 1e10:
        pcov = np.linalg.pinv(fim, rcond=1e-12)
        sd = np.sqrt(np.maximum(np.diag(pcov), 0.0))
        den = np.outer(sd, sd)
        corr = np.divide(pcov, den, out=np.full_like(pcov, np.nan), where=den > 0)
    return {'rank': rank, 'singular_values': singular.tolist(),
            'condition_identifiable_subspace': condition, 'log_pseudodeterminant': logp,
            'standardized_fim': fim.tolist(),
            'correlation_matrix': None if corr is None else corr.tolist()}

def _normalized_shape_features(
    psi, tracks, target_indices, order, sensor_positions, subsystem,
    component_labels=None, reference_sensor_indices=None,
    reference_node_tolerance=1e-3, relative_raw_sensor_noise=1e-3,
):
    """Return sensor ratios and covariance propagated from raw complex readings."""
    theta, root, relaxation_time = unpack_parameters(psi)
    sensors = np.asarray(sensor_positions, dtype=float)
    if sensors.ndim != 1 or sensors.size == 0 or np.any(~np.isfinite(sensors)):
        raise ValueError('sensor_positions must be a nonempty finite vector')
    if np.any(sensors < 0.0) or np.any(sensors > 1.0):
        raise ValueError('sensor positions must lie in [0,1]')
    complex_values, refs_out, node_fractions = [], [], []
    covariance_blocks, offsets = [], []
    offset = 0
    check_grid = np.linspace(0.0, 1.0, 401)
    for target_index in target_indices:
        speed = float(tracks['speeds'][target_index])
        model = DimensionlessCompliantRootBeam(
            theta, omega_bar=speed, order=order,
            root_axial_ratio=float(root[0]), root_transverse_ratio=float(root[1]),
            root_rotation_ratio=float(root[2]), root_relaxation_time=relaxation_time,
        )
        modes = tracks['modes'][target_index]
        if subsystem == 'coupled':
            point = model.evaluate_coupled_mode_shapes(sensors, modes)
            dense = model.evaluate_coupled_mode_shapes(check_grid, modes)
            active = sorted(set(int(x) for x in component_labels if x >= 0))
        else:
            point = model.evaluate_out_of_plane_mode_shapes(sensors, modes)[:, None, :]
            dense = model.evaluate_out_of_plane_mode_shapes(check_grid, modes)[:, None, :]
            active = [0]
        nc, nm = point.shape[1], point.shape[2]
        if reference_sensor_indices is None:
            refs = np.full((nc, nm), -1, dtype=int)
            if subsystem == 'coupled':
                for branch, component in enumerate(component_labels):
                    if component >= 0:
                        refs[int(component), branch] = int(np.argmax(np.abs(point[:, int(component), branch])))
            else:
                refs[0, :] = np.argmax(np.abs(point[:, 0, :]), axis=0)
        else:
            refs = np.asarray(reference_sensor_indices[len(refs_out)], dtype=int)
            if refs.shape != (nc, nm):
                raise ValueError('baseline reference sensor map has an inconsistent shape')
        normalized = _reference_normalize_sensor_values(point, refs)
        for channel in active:
            branches = range(nm) if subsystem == 'out_of_plane' else [
                j for j, component in enumerate(component_labels) if component == channel
            ]
            for branch in branches:
                ri = int(refs[channel, branch])
                raw = point[:, channel, branch]
                peak = float(np.max(np.abs(dense[:, channel, branch])))
                fraction = float(abs(raw[ri]) / peak) if peak > 0 else 0.0
                node_fractions.append(fraction)
                if not np.isfinite(fraction) or fraction < reference_node_tolerance:
                    raise ValueError(f'fixed reference sensor {ri} is near a node; ratio={fraction:.3e}')
                complex_values.extend(normalized[:, channel, branch].tolist())
                covariance_blocks.append(_propagated_shape_covariance(raw, ri, relative_raw_sensor_noise))
                offsets.append((offset, raw.size))
                offset += raw.size
        refs_out.append(refs.copy())
    values = np.asarray(complex_values, dtype=complex)
    features = np.concatenate((values.real, values.imag))
    covariance = np.zeros((2*values.size, 2*values.size), dtype=float)
    for block, (start, count) in zip(covariance_blocks, offsets):
        idx = np.concatenate((np.arange(start, start+count), values.size + np.arange(start, start+count)))
        covariance[np.ix_(idx, idx)] = block
    return features, np.asarray(refs_out, dtype=int), np.asarray(node_fractions), covariance


def _evaluate_parameter_set(
    psi,
    physical_speeds,
    order,
    n_modes,
    tracking_step,
    baseline_tracks=None,
    minimum_mac=0.5,
    sensor_positions=(0.25, 0.5, 0.75, 0.9),
    relative_raw_sensor_noise=1e-3,
):
    theta, _, _ = unpack_parameters(psi)
    omega_b = float(np.exp(theta[0]))
    observations = {}
    diagnostics = {
        "minimum_parameter_match_mac": 1.0,
        "minimum_parameter_assignment_margin": float("inf"),
        "minimum_perturbed_transition_mac": 1.0,
    }
    aligned_tracks_by_subsystem = {}
    target_indices_by_subsystem = {}
    order_maps_by_subsystem = {}
    shape_components_by_subsystem = {}
    shape_component_fractions_by_subsystem = {}
    shape_reference_sensor_indices_by_subsystem = {}
    shape_reference_node_fractions_by_subsystem = {}
    shape_covariances_by_subsystem = {}

    for subsystem in ("out_of_plane", "coupled"):
        tracks, grid, targets, indices, current_omega_b = _track_one(
            psi, physical_speeds, order, n_modes, tracking_step,
            subsystem, minimum_mac,
        )
        if baseline_tracks is not None:
            aligned, min_match, min_margin = _align_candidate_tracks(
                baseline_tracks["tracks"][subsystem]["tracks"], tracks, minimum_mac
            )
            tracks = aligned
            diagnostics["minimum_parameter_match_mac"] = min(
                diagnostics["minimum_parameter_match_mac"], min_match
            )
            diagnostics["minimum_parameter_assignment_margin"] = min(
                diagnostics["minimum_parameter_assignment_margin"], min_margin
            )
            diagnostics["minimum_perturbed_transition_mac"] = min(
                diagnostics["minimum_perturbed_transition_mac"],
                float(np.min(tracks["transition_mac"][1:])),
            )
            order_maps = baseline_tracks["tracks"][subsystem]["order_maps"]
        else:
            order_maps = None

        (
            frequency, damping, resolved_order_maps,
            frequency_sorted, damping_sorted,
        ) = _extract_observations(
            tracks, indices, current_omega_b, order_maps
        )
        observations[f"{subsystem}_frequency"] = frequency
        observations[f"{subsystem}_damping"] = damping
        observations[f"{subsystem}_frequency_sorted"] = frequency_sorted
        observations[f"{subsystem}_damping_sorted"] = damping_sorted
        if subsystem == "coupled":
            if baseline_tracks is None:
                component_labels, component_fractions = _classify_coupled_shape_components(
                    tracks, order
                )
            else:
                component_labels = baseline_tracks["shape_components"][subsystem]
                component_fractions = baseline_tracks["shape_component_fractions"][subsystem]
            shape_components_by_subsystem[subsystem] = component_labels
            shape_component_fractions_by_subsystem[subsystem] = component_fractions
            shape_features, reference_indices, node_fractions, shape_covariance = _normalized_shape_features(
                psi, tracks, indices, order, sensor_positions,
                subsystem, component_labels,
                reference_sensor_indices=(
                    baseline_tracks["shape_reference_sensors"][subsystem]
                    if baseline_tracks is not None else None
                ),
                relative_raw_sensor_noise=relative_raw_sensor_noise,
            )
            observations[f"{subsystem}_shape"] = shape_features
        else:
            shape_components_by_subsystem[subsystem] = None
            shape_component_fractions_by_subsystem[subsystem] = None
            shape_features, reference_indices, node_fractions, shape_covariance = _normalized_shape_features(
                psi, tracks, indices, order, sensor_positions,
                subsystem, None,
                reference_sensor_indices=(
                    baseline_tracks["shape_reference_sensors"][subsystem]
                    if baseline_tracks is not None else None
                ),
                relative_raw_sensor_noise=relative_raw_sensor_noise,
            )
            observations[f"{subsystem}_shape"] = shape_features
        shape_reference_sensor_indices_by_subsystem[subsystem] = reference_indices
        shape_reference_node_fractions_by_subsystem[subsystem] = node_fractions.tolist()
        shape_covariances_by_subsystem[subsystem] = shape_covariance
        aligned_tracks_by_subsystem[subsystem] = {
            "tracks": tracks,
            "grid": grid,
            "target_speeds": targets,
            "target_indices": indices,
            "order_maps": resolved_order_maps,
        }
        target_indices_by_subsystem[subsystem] = indices
        order_maps_by_subsystem[subsystem] = resolved_order_maps
    observations["combined_frequency"] = np.concatenate((
        observations["out_of_plane_frequency"],
        observations["coupled_frequency"],
    ))
    observations["combined_damping"] = np.concatenate((
        observations["out_of_plane_damping"],
        observations["coupled_damping"],
    ))
    observations["combined_frequency_damping"] = np.concatenate((
        observations["combined_frequency"],
        observations["combined_damping"],
    ))
    observations["combined_frequency_sorted"] = np.concatenate((
        observations["out_of_plane_frequency_sorted"],
        observations["coupled_frequency_sorted"],
    ))
    observations["combined_damping_sorted"] = np.concatenate((
        observations["out_of_plane_damping_sorted"],
        observations["coupled_damping_sorted"],
    ))
    observations["combined_frequency_damping_sorted"] = np.concatenate((
        observations["combined_frequency_sorted"],
        observations["combined_damping_sorted"],
    ))
    observations["combined_shape"] = np.concatenate((
        observations["out_of_plane_shape"],
        observations["coupled_shape"],
    ))
    observations["combined_frequency_shape"] = np.concatenate((
        observations["combined_frequency"],
        observations["combined_shape"],
    ))
    observations["combined_damping_shape"] = np.concatenate((
        observations["combined_damping"],
        observations["combined_shape"],
    ))
    observations["combined_frequency_damping_shape"] = np.concatenate((
        observations["combined_frequency"],
        observations["combined_damping"],
        observations["combined_shape"],
    ))
    return observations, {
        "tracks": aligned_tracks_by_subsystem,
        "target_indices": target_indices_by_subsystem,
        "order_maps": order_maps_by_subsystem,
        "shape_components": shape_components_by_subsystem,
        "shape_component_fractions": shape_component_fractions_by_subsystem,
        "shape_reference_sensors": shape_reference_sensor_indices_by_subsystem,
        "shape_reference_node_fractions": shape_reference_node_fractions_by_subsystem,
        "shape_covariances": shape_covariances_by_subsystem,
        "diagnostics": diagnostics,
    }


def _fim_metrics(observation, jacobian, sigma, parameter_scales):
    y = np.asarray(observation, dtype=float)
    J = np.asarray(jacobian, dtype=float)
    noise = np.asarray(sigma, dtype=float)
    scales = np.asarray(parameter_scales, dtype=float)
    if J.shape != (y.size, 7) or noise.shape != y.shape or np.any(noise <= 0):
        raise ValueError("observation/Jacobian/noise dimensions are inconsistent")
    standardized_jacobian = (J / noise[:, None]) * scales[None, :]
    singular_values = np.linalg.svd(standardized_jacobian, compute_uv=False)
    tolerance = (
        max(standardized_jacobian.shape) * np.finfo(float).eps * singular_values[0]
        if singular_values.size and singular_values[0] > 0 else 0.0
    )
    rank = int(np.count_nonzero(singular_values > tolerance))
    positive = singular_values[:rank]
    log_pdet = float(2.0 * np.sum(np.log(positive))) if rank else float("-inf")
    condition = float(positive[0] / positive[-1]) if rank else float("inf")
    fim = standardized_jacobian.T @ standardized_jacobian
    correlation = None
    if rank == 7 and condition < 1e10:
        covariance = np.linalg.pinv(fim, rcond=1e-12)
        sd = np.sqrt(np.maximum(np.diag(covariance), 0.0))
        denominator = np.outer(sd, sd)
        correlation = np.divide(
            covariance, denominator,
            out=np.full_like(covariance, np.nan),
            where=denominator > 0,
        )
    return {
        "rank": rank,
        "singular_values": singular_values.tolist(),
        "condition_identifiable_subspace": condition,
        "log_pseudodeterminant": log_pdet,
        "standardized_fim": fim.tolist(),
        "correlation_matrix": None if correlation is None else correlation.tolist(),
    }


def compliant_root_fixed_physical_jacobians(
    psi,
    baseline_dimensionless_speeds=(0.0, 0.5, 1.0, 2.0, 3.0),
    order=10,
    n_modes=8,
    tracking_step=0.05,
    minimum_mac=0.5,
    finite_difference_steps=None,
    relative_frequency_noise=1e-3,
    absolute_damping_ratio_noise=1e-3,
    relative_raw_sensor_noise=1e-3,
    sensor_positions=(0.25, 0.5, 0.75, 0.9),
):
    """Compute fixed-physical-speed frequency, damping and shape Jacobians/FIM scenarios.

    Frequency and damping features are reported in both branch-tracked and
    frequency-sorted order. Complex shape features are sensor-only ratios to a
    baseline-selected, fixed reference sensor for each tracked mode/channel.
    All noise levels are assumed scenarios, not calibrated measurement errors.
    """
    base = np.asarray(psi, dtype=float)
    theta, root, relaxation_time = unpack_parameters(base)
    for noise_name, noise_value in (
        ("relative_frequency_noise", relative_frequency_noise),
        ("absolute_damping_ratio_noise", absolute_damping_ratio_noise),
        ("relative_raw_sensor_noise", relative_raw_sensor_noise),
    ):
        if not np.isfinite(noise_value) or noise_value <= 0:
            raise ValueError(f"{noise_name} must be positive and finite")
    speeds_bar = np.asarray(baseline_dimensionless_speeds, dtype=float)
    if speeds_bar.ndim != 1 or speeds_bar.size == 0 or np.any(~np.isfinite(speeds_bar)):
        raise ValueError("baseline dimensionless speeds must be a nonempty finite vector")
    if np.any(speeds_bar < 0) or np.any(np.diff(speeds_bar) < 0):
        raise ValueError("baseline dimensionless speeds must be sorted and nonnegative")
    physical_speeds = speeds_bar * np.exp(theta[0])

    baseline_observations, baseline_details = _evaluate_parameter_set(
        base, physical_speeds, order, n_modes, tracking_step,
        baseline_tracks=None, minimum_mac=minimum_mac,
        sensor_positions=sensor_positions,
        relative_raw_sensor_noise=relative_raw_sensor_noise,
    )
    baseline_observations["physical_speeds"] = physical_speeds
    diagnostics_reference = {
        "shape_reference_sensor_indices": {
            name: values.tolist()
            for name, values in baseline_details["shape_reference_sensors"].items()
        },
        "shape_reference_node_fractions": baseline_details["shape_reference_node_fractions"],
        "shape_reference_node_tolerance": 1e-3,
    }

    if finite_difference_steps is None:
        steps = np.array([
            1e-4,
            1e-4,
            1e-3 * theta[2],
            1e-3,
            1e-3,
            1e-3,
            1e-3,
        ], dtype=float)
    else:
        steps = np.asarray(finite_difference_steps, dtype=float)
        if steps.shape != (7,) or np.any(~np.isfinite(steps)) or np.any(steps <= 0):
            raise ValueError("finite_difference_steps must contain seven positive finite values")
        if steps[1] >= theta[1]:
            raise ValueError("hub-ratio step must remain positive")

    observation_names = (
        "coupled_frequency",
        "out_of_plane_frequency",
        "combined_frequency",
        "coupled_damping",
        "out_of_plane_damping",
        "combined_damping",
        "combined_frequency_damping",
        "coupled_frequency_sorted",
        "out_of_plane_frequency_sorted",
        "combined_frequency_sorted",
        "coupled_damping_sorted",
        "out_of_plane_damping_sorted",
        "combined_damping_sorted",
        "combined_frequency_damping_sorted",
        "coupled_shape",
        "out_of_plane_shape",
        "combined_shape",
        "combined_frequency_shape",
        "combined_damping_shape",
        "combined_frequency_damping_shape",
    )
    jacobians = {name: np.empty((baseline_observations[name].size, 7)) for name in observation_names}
    diagnostics = {
        "parameter_names": list(PARAMETER_NAMES),
        "physical_speeds": physical_speeds.tolist(),
        "baseline_dimensionless_speeds": speeds_bar.tolist(),
        "root_stiffness_ratios": root.tolist(),
        "root_relaxation_time_seconds": relaxation_time,
        "sensor_positions": list(sensor_positions),
        "minimum_baseline_transition_mac": min(
            float(np.min(v["tracks"]["transition_mac"][1:]))
            for v in baseline_details["tracks"].values()
        ),
        "minimum_parameter_match_mac": 1.0,
        "minimum_parameter_assignment_margin": float("inf"),
        "minimum_perturbed_transition_mac": 1.0,
        "finite_difference_steps": steps.tolist(),
        "parameter_step_diagnostics": [],
    }

    for parameter_index, step in enumerate(steps):
        plus, minus = base.copy(), base.copy()
        plus[parameter_index] += step
        minus[parameter_index] -= step
        if parameter_index == 1 and minus[1] <= 0:
            raise ValueError("hub-ratio perturbation crossed zero")
        plus_obs, plus_details = _evaluate_parameter_set(
            plus, physical_speeds, order, n_modes, tracking_step,
            baseline_tracks=baseline_details, minimum_mac=minimum_mac,
            sensor_positions=sensor_positions,
            relative_raw_sensor_noise=relative_raw_sensor_noise,
        )
        minus_obs, minus_details = _evaluate_parameter_set(
            minus, physical_speeds, order, n_modes, tracking_step,
            baseline_tracks=baseline_details, minimum_mac=minimum_mac,
            sensor_positions=sensor_positions,
            relative_raw_sensor_noise=relative_raw_sensor_noise,
        )
        diagnostics["minimum_parameter_match_mac"] = min(
            diagnostics["minimum_parameter_match_mac"],
            plus_details["diagnostics"]["minimum_parameter_match_mac"],
            minus_details["diagnostics"]["minimum_parameter_match_mac"],
        )
        diagnostics["minimum_parameter_assignment_margin"] = min(
            diagnostics["minimum_parameter_assignment_margin"],
            plus_details["diagnostics"]["minimum_parameter_assignment_margin"],
            minus_details["diagnostics"]["minimum_parameter_assignment_margin"],
        )
        diagnostics["minimum_perturbed_transition_mac"] = min(
            diagnostics["minimum_perturbed_transition_mac"],
            plus_details["diagnostics"]["minimum_perturbed_transition_mac"],
            minus_details["diagnostics"]["minimum_perturbed_transition_mac"],
        )
        for name in observation_names:
            jacobians[name][:, parameter_index] = (
                plus_obs[name] - minus_obs[name]
            ) / (2.0 * step)
        diagnostics["parameter_step_diagnostics"].append({
            "parameter": PARAMETER_NAMES[parameter_index],
            "step": float(step),
            "minimum_plus_parameter_match_mac": plus_details["diagnostics"]["minimum_parameter_match_mac"],
            "minimum_minus_parameter_match_mac": minus_details["diagnostics"]["minimum_parameter_match_mac"],
            "minimum_plus_perturbed_transition_mac": plus_details["diagnostics"]["minimum_perturbed_transition_mac"],
            "minimum_minus_perturbed_transition_mac": minus_details["diagnostics"]["minimum_perturbed_transition_mac"],
        })

    stacked_frequency_damping = np.vstack((
        jacobians["combined_frequency"],
        jacobians["combined_damping"],
    ))
    combined_stack_error = np.linalg.norm(
        jacobians["combined_frequency_damping"] - stacked_frequency_damping
    ) / max(np.linalg.norm(stacked_frequency_damping), 1e-30)
    diagnostics["combined_jacobian_stack_relative_error"] = float(combined_stack_error)
    sorted_stacked_jacobian = np.vstack((
        jacobians["combined_frequency_sorted"],
        jacobians["combined_damping_sorted"],
    ))
    sorted_stack_error = np.linalg.norm(
        jacobians["combined_frequency_damping_sorted"] - sorted_stacked_jacobian
    ) / max(np.linalg.norm(sorted_stacked_jacobian), 1e-30)
    diagnostics["sorted_combined_jacobian_stack_relative_error"] = float(sorted_stack_error)

    scales = np.array([0.01, 0.01, 0.01 * theta[2], 0.1, 0.1, 0.1, 0.1])
    metrics = {}
    for name in observation_names:
        observation = baseline_observations[name]
        if name in ("combined_frequency_damping", "combined_frequency_damping_sorted"):
            suffix = "_sorted" if name.endswith("_sorted") else ""
            sigma = np.concatenate((
                relative_frequency_noise * baseline_observations[f"combined_frequency{suffix}"],
                np.full(
                    baseline_observations[f"combined_damping{suffix}"].size,
                    absolute_damping_ratio_noise,
                ),
            ))
        elif name == "combined_frequency_damping_shape":
            sigma = np.concatenate((
                relative_frequency_noise * baseline_observations["combined_frequency"],
                np.full(baseline_observations["combined_damping"].size, absolute_damping_ratio_noise),
                np.ones(baseline_observations["combined_shape"].size),
            ))
        elif name == "combined_frequency_shape":
            sigma = np.concatenate((
                relative_frequency_noise * baseline_observations["combined_frequency"],
                np.full(baseline_observations["combined_shape"].size, relative_raw_sensor_noise),
            ))
        elif name == "combined_damping_shape":
            sigma = np.concatenate((
                np.full(baseline_observations["combined_damping"].size, absolute_damping_ratio_noise),
                np.full(baseline_observations["combined_shape"].size, relative_raw_sensor_noise),
            ))
        elif name == "combined_frequency_damping_shape":
            sigma = np.concatenate((
                relative_frequency_noise * baseline_observations["combined_frequency"],
                np.full(baseline_observations["combined_damping"].size, absolute_damping_ratio_noise),
                np.full(baseline_observations["combined_shape"].size, relative_raw_sensor_noise),
            ))
        elif name.endswith("_frequency") or name.endswith("_frequency_sorted"):
            sigma = relative_frequency_noise * observation
        elif name.endswith("_damping") or name.endswith("_damping_sorted"):
            sigma = np.full(observation.size, absolute_damping_ratio_noise)
        elif name.endswith("_shape"):
            sigma = np.ones(observation.size)
        else:
            raise ValueError(f"unhandled observation set: {name}")
        if "shape" not in name:
            metrics[name] = _fim_metrics(observation, jacobians[name], sigma, scales)
        else:
            out_cov = baseline_details["shape_covariances"]["out_of_plane"]
            coupled_cov = baseline_details["shape_covariances"]["coupled"]
            shape_cov = np.zeros((out_cov.shape[0] + coupled_cov.shape[0],
                                  out_cov.shape[0] + coupled_cov.shape[0]))
            shape_cov[:out_cov.shape[0], :out_cov.shape[0]] = out_cov
            shape_cov[out_cov.shape[0]:, out_cov.shape[0]:] = coupled_cov
            if name == "out_of_plane_shape":
                covariance = out_cov
            elif name == "coupled_shape":
                covariance = coupled_cov
            elif name == "combined_shape":
                covariance = shape_cov
            elif name == "combined_frequency_shape":
                fs = relative_frequency_noise * baseline_observations["combined_frequency"]
                covariance = np.zeros((fs.size + shape_cov.shape[0],) * 2)
                covariance[:fs.size, :fs.size] = np.diag(fs ** 2)
                covariance[fs.size:, fs.size:] = shape_cov
            elif name == "combined_damping_shape":
                ds = np.full(baseline_observations["combined_damping"].size,
                             absolute_damping_ratio_noise)
                covariance = np.zeros((ds.size + shape_cov.shape[0],) * 2)
                covariance[:ds.size, :ds.size] = np.diag(ds ** 2)
                covariance[ds.size:, ds.size:] = shape_cov
            else:
                fs = relative_frequency_noise * baseline_observations["combined_frequency"]
                ds = np.full(baseline_observations["combined_damping"].size,
                             absolute_damping_ratio_noise)
                diag = np.concatenate((fs ** 2, ds ** 2))
                covariance = np.zeros((diag.size + shape_cov.shape[0],) * 2)
                covariance[:diag.size, :diag.size] = np.diag(diag)
                covariance[diag.size:, diag.size:] = shape_cov
            metrics[name] = _fim_metrics_covariance(
                observation, jacobians[name], covariance, scales
            )

    separate_fim_sum = (
        np.asarray(metrics["combined_frequency"]["standardized_fim"])
        + np.asarray(metrics["combined_damping"]["standardized_fim"])
    )
    combined_fim = np.asarray(metrics["combined_frequency_damping"]["standardized_fim"])
    diagnostics["combined_fim_stack_relative_error"] = float(
        np.linalg.norm(combined_fim - separate_fim_sum)
        / max(np.linalg.norm(separate_fim_sum), 1e-30)
    )
    sorted_fim_sum = (
        np.asarray(metrics["combined_frequency_sorted"]["standardized_fim"])
        + np.asarray(metrics["combined_damping_sorted"]["standardized_fim"])
    )
    sorted_combined_fim = np.asarray(
        metrics["combined_frequency_damping_sorted"]["standardized_fim"]
    )
    diagnostics["sorted_combined_fim_stack_relative_error"] = float(
        np.linalg.norm(sorted_combined_fim - sorted_fim_sum)
        / max(np.linalg.norm(sorted_fim_sum), 1e-30)
    )
    shape_fim = np.asarray(metrics["combined_shape"]["standardized_fim"])
    frequency_shape_fim = np.asarray(metrics["combined_frequency_shape"]["standardized_fim"])
    diagnostics["frequency_shape_fim_stack_relative_error"] = float(
        np.linalg.norm(
            frequency_shape_fim
            - np.asarray(metrics["combined_frequency"]["standardized_fim"])
            - shape_fim
        ) / max(np.linalg.norm(frequency_shape_fim), 1e-30)
    )
    damping_shape_fim = np.asarray(metrics["combined_damping_shape"]["standardized_fim"])
    diagnostics["damping_shape_fim_stack_relative_error"] = float(
        np.linalg.norm(
            damping_shape_fim
            - np.asarray(metrics["combined_damping"]["standardized_fim"])
            - shape_fim
        ) / max(np.linalg.norm(damping_shape_fim), 1e-30)
    )
    all_three_fim = np.asarray(metrics["combined_frequency_damping_shape"]["standardized_fim"])
    expected_all_three = (
        np.asarray(metrics["combined_frequency"]["standardized_fim"])
        + np.asarray(metrics["combined_damping"]["standardized_fim"])
        + shape_fim
    )
    diagnostics["frequency_damping_shape_fim_stack_relative_error"] = float(
        np.linalg.norm(all_three_fim - expected_all_three)
        / max(np.linalg.norm(expected_all_three), 1e-30)
    )
    diagnostics["coupled_shape_component_labels"] = (
        baseline_details["shape_components"]["coupled"].tolist()
    )
    diagnostics["coupled_shape_axial_mass_fractions"] = (
        baseline_details["shape_component_fractions"]["coupled"].tolist()
    )
    diagnostics["branch_vs_sorted_frequency_jacobian_relative_difference"] = float(
        np.linalg.norm(
            jacobians["combined_frequency"] - jacobians["combined_frequency_sorted"]
        ) / max(np.linalg.norm(jacobians["combined_frequency"]), 1e-30)
    )
    diagnostics["branch_vs_sorted_damping_jacobian_relative_difference"] = float(
        np.linalg.norm(
            jacobians["combined_damping"] - jacobians["combined_damping_sorted"]
        ) / max(np.linalg.norm(jacobians["combined_damping"]), 1e-30)
    )
    diagnostics["relative_raw_sensor_noise_per_quadrature"] = float(relative_raw_sensor_noise)
    diagnostics["raw_sensor_noise_scaling"] = "independent Gaussian Re/Im noise; sigma_raw = relative_raw_sensor_noise times the maximum raw sensor amplitude per mode/channel/speed"

    return {
        "baseline_observations": baseline_observations,
        "jacobians": jacobians,
        "parameter_scales": scales,
        "fim_metrics": metrics,
        "diagnostics": {**diagnostics, **diagnostics_reference},
    }
