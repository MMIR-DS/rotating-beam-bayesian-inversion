"""Compare frequency and point-displacement mode-shape observations.

The measurement operators sample normalized axial u and in-plane bending v
mode-shape fields at interior x/L positions. Modal branches are initialized
at rest, continued by mass-weighted MAC, and phase-aligned across parameter
perturbations. This is a theoretical observation study, not a calibrated
sensor model or sensor-placement optimization.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from reference.branch_identifiability import (
    _mass_polarization,
    branch_aware_jacobian,
    track_coupled_branches,
)
from reference.identifiability import equal_count_speed_designs
from reference.measurement_operators import (
    align_parameter_tracks,
    evaluate_branch_shape_observations,
    shape_feature_vector,
)


def _metrics(whitened_jacobian, scales):
    standardized = np.asarray(whitened_jacobian, dtype=float) * np.asarray(scales)[None, :]
    singular = np.linalg.svd(standardized, compute_uv=False)
    tolerance = (
        max(standardized.shape) * np.finfo(float).eps * singular[0]
        if singular.size and singular[0] > 0 else 0.0
    )
    rank = int(np.count_nonzero(singular > tolerance))
    positive = singular[:rank]
    logpdet = float(2.0 * np.sum(np.log(positive))) if rank else float("-inf")
    condition = float(positive[0] / positive[-1]) if rank > 1 else 1.0
    std_proxy = None
    correlations = None
    if rank == 3:
        covariance = np.linalg.inv(standardized.T @ standardized)
        std_proxy = np.sqrt(np.diag(covariance))
        correlations = covariance / np.outer(std_proxy, std_proxy)
    return {
        "rank": rank,
        "condition": condition,
        "log_pseudodeterminant": logpdet,
        "singular_values": singular,
        "standard_deviation_proxy": std_proxy,
        "correlation_matrix": correlations,
    }


def _feature_sets(shape_values, branch_classes):
    bending = [i for i, value in enumerate(branch_classes) if value == "bending"]
    axial = [i for i, value in enumerate(branch_classes) if value == "axial"]
    dominant = bending + axial
    component_map = {
        i: (0 if value == "axial" else 1)
        for i, value in enumerate(branch_classes)
        if value in {"axial", "bending"}
    }
    return {
        "bending_channel": (bending, component_map),
        "axial_channel": (axial, component_map),
        "dominant_channel_all_branches": (dominant, component_map),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="results/mode_shape_measurements")
    parser.add_argument("--order", type=int, default=16)
    parser.add_argument("--modes", type=int, default=6)
    parser.add_argument("--tracking-step", type=float, default=0.125)
    parser.add_argument("--minimum-mac", type=float, default=0.5)
    parser.add_argument("--frequency-noise", type=float, default=1e-3)
    parser.add_argument("--shape-noise", type=float, default=1e-3)
    args = parser.parse_args()
    if args.order < 4 or args.modes < 4 or args.tracking_step <= 0:
        parser.error("order >=4, modes >=4 and tracking-step >0 are required")
    if args.frequency_noise <= 0 or args.shape_noise <= 0:
        parser.error("noise scenarios must be positive")

    designs = equal_count_speed_designs()
    target_speeds = sorted({
        round(float(speed), 12)
        for values in designs.values()
        for speed in values
    })
    maximum = max(target_speeds)
    n_intervals = int(round(maximum / args.tracking_step))
    if not np.isclose(n_intervals * args.tracking_step, maximum):
        parser.error("tracking-step must divide largest design maximum")
    tracking_grid = np.linspace(0.0, maximum, n_intervals + 1)
    sensor_positions = np.array([0.25, 0.5, 0.75, 0.9], dtype=float)
    results = []
    character_rows = []
    correspondence_rows = []

    for alpha in (31.6, 70.0):
        for hub_ratio in (0.05, 0.1, 0.25):
            theta = np.array([0.0, hub_ratio, alpha], dtype=float)
            frequencies, frequency_jacobian, frequency_diagnostics = (
                branch_aware_jacobian(
                    theta,
                    target_speeds,
                    tracking_grid=tracking_grid,
                    order=args.order,
                    n_modes=args.modes,
                    minimum_mac=args.minimum_mac,
                    steps={1: (1e-5,), 2: (1e-4 * alpha,)},
                )
            )
            baseline = evaluate_branch_shape_observations(
                theta, target_speeds, tracking_grid, sensor_positions,
                order=args.order, n_modes=args.modes,
            )
            baseline_tracks = baseline["tracks"]
            axial_zero = baseline["axial_mass_fraction"][0]
            branch_classes = [
                "axial" if value >= 0.8 else
                "bending" if value <= 0.2 else "mixed"
                for value in axial_zero
            ]
            sets = _feature_sets(baseline["sensor_values"], branch_classes)
            correspondence_rows.append({
                "alpha": alpha,
                "hub_radius_ratio": hub_ratio,
                "minimum_continuation_mac": float(
                    np.min(baseline_tracks["transition_mac"][1:])
                ),
                "minimum_parameter_match_mac": float(
                    frequency_diagnostics["minimum_parameter_match_mac"]
                ),
            })

            for speed_index, speed in enumerate(target_speeds):
                for branch in range(args.modes):
                    character_rows.append({
                        "alpha": alpha,
                        "hub_radius_ratio": hub_ratio,
                        "dimensionless_speed": speed,
                        "branch_id": branch + 1,
                        "zero_speed_class": branch_classes[branch],
                        "axial_mass_fraction": float(
                            baseline["axial_mass_fraction"][speed_index, branch]
                        ),
                        "bending_mass_fraction": float(
                            baseline["bending_mass_fraction"][speed_index, branch]
                        ),
                    })

            # Compute parameter finite differences once for all three feature sets.
            feature_baselines = {
                name: shape_feature_vector(
                    baseline["sensor_values"], branches, component_map
                )
                for name, (branches, component_map) in sets.items()
            }
            shape_jacobians = {
                name: np.zeros((values.size, 3), dtype=float)
                for name, values in feature_baselines.items()
            }
            step_sensitivity = {
                name: {"hub": None, "alpha": None}
                for name in feature_baselines
            }
            step_sets = {
                1: (1e-5, 1e-4),
                2: (1e-4 * alpha, 1e-3 * alpha),
            }
            derivative_by_step = {name: {} for name in feature_baselines}

            for parameter_index, steps in step_sets.items():
                for step in steps:
                    plus_theta = theta.copy()
                    minus_theta = theta.copy()
                    plus_theta[parameter_index] += step
                    minus_theta[parameter_index] -= step
                    plus_eval = evaluate_branch_shape_observations(
                        plus_theta, target_speeds, tracking_grid, sensor_positions,
                        order=args.order, n_modes=args.modes,
                    )
                    minus_eval = evaluate_branch_shape_observations(
                        minus_theta, target_speeds, tracking_grid, sensor_positions,
                        order=args.order, n_modes=args.modes,
                    )
                    plus_tracks = align_parameter_tracks(
                        baseline_tracks, plus_eval["tracks"]
                    )
                    minus_tracks = align_parameter_tracks(
                        baseline_tracks, minus_eval["tracks"]
                    )
                    plus_aligned = evaluate_branch_shape_observations(
                        plus_theta, target_speeds, tracking_grid, sensor_positions,
                        order=args.order, n_modes=args.modes, tracks=plus_tracks,
                    )["sensor_values"]
                    minus_aligned = evaluate_branch_shape_observations(
                        minus_theta, target_speeds, tracking_grid, sensor_positions,
                        order=args.order, n_modes=args.modes, tracks=minus_tracks,
                    )["sensor_values"]
                    for name, (branches, component_map) in sets.items():
                        plus_feature = shape_feature_vector(
                            plus_aligned, branches, component_map
                        )
                        minus_feature = shape_feature_vector(
                            minus_aligned, branches, component_map
                        )
                        derivative_by_step[name][(parameter_index, step)] = (
                            plus_feature - minus_feature
                        ) / (2.0 * step)

            for name in feature_baselines:
                for parameter_index in (1, 2):
                    small, large = step_sets[parameter_index]
                    small_derivative = derivative_by_step[name][
                        (parameter_index, small)
                    ]
                    large_derivative = derivative_by_step[name][
                        (parameter_index, large)
                    ]
                    shape_jacobians[name][:, parameter_index] = small_derivative
                    denom = max(np.linalg.norm(small_derivative), 1e-14)
                    value = float(
                        np.linalg.norm(large_derivative - small_derivative) / denom
                    )
                    step_sensitivity[name][
                        "hub" if parameter_index == 1 else "alpha"
                    ] = value

            raw_order = np.asarray(
                frequency_diagnostics["raw_frequency_order_indices"], dtype=int
            )
            branch_sets = {
                "all_coupled_frequencies": list(range(args.modes)),
                "bending_dominated_frequencies": [
                    i for i, value in enumerate(branch_classes) if value == "bending"
                ],
                "axial_dominated_frequencies": [
                    i for i, value in enumerate(branch_classes) if value == "axial"
                ],
            }
            for maximum_speed, speed_design in designs.items():
                target_positions = [
                    target_speeds.index(round(float(speed), 12))
                    for speed in speed_design
                ]
                for shape_name, shape_jacobian in shape_jacobians.items():
                    shape_branches, _ = sets[shape_name]
                    if not shape_branches:
                        continue
                    n_per_branch = len(target_speeds) * len(sensor_positions)
                    shape_positions = np.concatenate([
                        branch_index * n_per_branch +
                        position * len(sensor_positions) +
                        np.arange(len(sensor_positions))
                        for branch_index in range(len(shape_branches))
                        for position in target_positions
                    ])
                    n_complex = shape_jacobian.shape[0] // 2
                    shape_rows = np.concatenate((shape_positions, shape_positions + n_complex))
                    js = shape_jacobian[shape_rows]
                    jsw = js / args.shape_noise
                    scales = np.array([0.01, 0.01, 0.01 * alpha])
                    shape_metric = _metrics(jsw, scales)
                    results.append({
                        "alpha": alpha,
                        "hub_radius_ratio": hub_ratio,
                        "maximum_speed_ratio": float(maximum_speed),
                        "frequency_subset": "not_used",
                        "shape_subset": shape_name,
                        "observation_type": "shape_only",
                        "n_frequency_observations": 0,
                        "n_shape_real_imag_observations": int(len(shape_rows)),
                        "rank": shape_metric["rank"],
                        "condition_identifiable_subspace": shape_metric["condition"],
                        "log_pseudodeterminant": shape_metric["log_pseudodeterminant"],
                        "singular_values": ";".join(f"{value:.12g}" for value in shape_metric["singular_values"]),
                        "std_proxy_logomega": None,
                        "std_proxy_hub": None,
                        "std_proxy_alpha": None,
                        "corr_logomega_alpha": None,
                        "corr_hub_alpha": None,
                        "hub_step_sensitivity_rel": step_sensitivity[shape_name]["hub"],
                        "alpha_step_sensitivity_rel": step_sensitivity[shape_name]["alpha"],
                        "minimum_selected_continuation_mac": float(np.min(baseline_tracks["transition_mac"][1:])),
                    })
                    for frequency_name, frequency_branches in branch_sets.items():
                        frequency_rows = [
                            position * args.modes + int(raw_order[position, branch])
                            for position in target_positions
                            for branch in frequency_branches
                        ]
                        f = frequencies[frequency_rows]
                        jf = frequency_jacobian[frequency_rows]
                        jfw = jf / (args.frequency_noise * f[:, None])
                        observation_blocks = [
                            ("frequency_plus_shape", [jfw, jsw]),
                        ]
                        if shape_name == next(iter(feature_baselines)):
                            observation_blocks.insert(0, ("frequency_only", [jfw]))
                        for observation_name, blocks in observation_blocks:
                            metric = _metrics(np.vstack(blocks), scales)
                            std = metric["standard_deviation_proxy"]
                            corr = metric["correlation_matrix"]
                            results.append({
                                "alpha": alpha,
                                "hub_radius_ratio": hub_ratio,
                                "maximum_speed_ratio": float(maximum_speed),
                                "frequency_subset": frequency_name,
                                "shape_subset": (
                                    "not_used" if observation_name == "frequency_only"
                                    else shape_name
                                ),
                                "observation_type": observation_name,
                                "n_frequency_observations": int(len(frequency_rows)),
                                "n_shape_real_imag_observations": int(len(shape_rows)) if observation_name == "frequency_plus_shape" else 0,
                                "rank": metric["rank"],
                                "condition_identifiable_subspace": metric["condition"],
                                "log_pseudodeterminant": metric["log_pseudodeterminant"],
                                "singular_values": ";".join(f"{value:.12g}" for value in metric["singular_values"]),
                                "std_proxy_logomega": float(std[0]) if std is not None else None,
                                "std_proxy_hub": float(std[1]) if std is not None else None,
                                "std_proxy_alpha": float(std[2]) if std is not None else None,
                                "corr_logomega_alpha": float(corr[0, 2]) if corr is not None else None,
                                "corr_hub_alpha": float(corr[1, 2]) if corr is not None else None,
                                "hub_step_sensitivity_rel": (
                                    None if observation_name == "frequency_only"
                                    else step_sensitivity[shape_name]["hub"]
                                ),
                                "alpha_step_sensitivity_rel": (
                                    None if observation_name == "frequency_only"
                                    else step_sensitivity[shape_name]["alpha"]
                                ),
                                "minimum_selected_continuation_mac": float(np.min(baseline_tracks["transition_mac"][1:])),
                            })

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    for filename, rows in (
        ("frequency_shape_fim.csv", results),
        ("shape_branch_character.csv", character_rows),
        ("shape_branch_correspondence.csv", correspondence_rows),
    ):
        with (output / filename).open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    summary = {
        "model": "reconstructed rotating Euler-Bernoulli coupled axial/in-plane subsystem",
        "parameter_vector": ["log_omega_b", "hub_radius_ratio", "alpha"],
        "parameter_configurations": 6,
        "target_speeds": target_speeds,
        "tracking_grid_step": args.tracking_step,
        "sensor_positions_x_over_L": sensor_positions.tolist(),
        "shape_measurement": (
            "Complex axial u and in-plane bending v displacement fields sampled at "
            "candidate positions. Each component is normalized by its spatial L2 norm "
            "on 401 points; modal branch phase is aligned to the baseline zero-speed mode."
        ),
        "branch_selection": (
            "At-rest axial mass fraction >=0.8 selects axial channel; <=0.2 selects "
            "in-plane bending channel; intermediate branches are excluded."
        ),
        "noise_scenarios": {
            "frequency_relative_noise": args.frequency_noise,
            "shape_absolute_noise": args.shape_noise,
        },
        "parameter_scales": [0.01, 0.01, "0.01*alpha"],
        "speed_convention": "fixed dimensionless speed",
        "interpretation_limits": (
            "Normalized modal-shape point observations are theoretical operators, not "
            "calibrated sensor outputs. No sensor transfer function, spatial averaging, "
            "noise covariance, damping, root compliance, or experimental data is included. "
            "At fixed dimensionless speed, normalized shapes are invariant to log_omega_b; "
            "shape-only information therefore cannot identify the frequency scale."
        ),
        "results": results,
        "branch_correspondence": correspondence_rows,
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({
        "parameter_configurations": 6,
        "target_speed_points": len(target_speeds),
        "sensor_positions": sensor_positions.tolist(),
        "result_rows": len(results),
        "output": str(output),
    }, indent=2))


if __name__ == "__main__":
    main()
