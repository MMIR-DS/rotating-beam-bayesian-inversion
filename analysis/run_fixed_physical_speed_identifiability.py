"""Compare local identifiability at fixed dimensionless vs physical shaft speeds."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from reference.identifiability import (  # noqa: E402
    dimensionless_speed_derivative,
    equal_count_speed_designs,
    fixed_physical_speed_jacobian,
    frequency_observations,
    standardized_fisher_metrics,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="results/fixed_physical_speed")
    parser.add_argument("--order", type=int, default=16)
    parser.add_argument("--modes", type=int, default=6)
    parser.add_argument("--points-per-design", type=int, default=5)
    parser.add_argument("--speed-derivative-step", type=float, default=3e-4)
    parser.add_argument("--direct-log-step", type=float, default=1e-4)
    args = parser.parse_args()

    designs = equal_count_speed_designs(n_points=args.points_per_design)
    union_speeds = sorted({
        round(float(speed), 12)
        for speeds in designs.values()
        for speed in speeds
    })
    speed_index = {round(speed, 12): index for index, speed in enumerate(union_speeds)}
    parameter_scales_by_alpha = lambda alpha: np.array(
        [0.01, 0.01, 0.01 * alpha], dtype=float
    )
    noise_rel = 1e-3
    subsets = ("flapwise", "coupled", "combined")
    rows = []
    summaries = []
    direct_checks = []
    derivative_step_checks = []

    for alpha in (31.6, 70.0):
        for hub_ratio in (0.05, 0.1, 0.25):
            theta = np.array([0.0, hub_ratio, alpha], dtype=float)
            frequencies, fixed_jacobian = fixed_physical_speed_jacobian(
                theta,
                union_speeds,
                subsystem="combined",
                order=args.order,
                n_modes=args.modes,
                speed_step=args.speed_derivative_step,
            )
            dimensionless_jacobian = fixed_jacobian.copy()
            dimensionless_jacobian[:, 0] = frequencies
            observation_count = 2 * args.modes
            f_matrix = frequencies.reshape(len(union_speeds), observation_count)
            j_phys_matrix = fixed_jacobian.reshape(
                len(union_speeds), observation_count, 3
            )
            j_dim_matrix = dimensionless_jacobian.reshape(
                len(union_speeds), observation_count, 3
            )
            scales = parameter_scales_by_alpha(alpha)

            # Independent direct finite difference in log(omega_b), adjusting
            # dimensionless speeds inversely to preserve each physical Omega.
            h_log = args.direct_log_step
            plus = theta.copy()
            minus = theta.copy()
            plus[0] += h_log
            minus[0] -= h_log
            f_plus = frequency_observations(
                plus, np.asarray(union_speeds) * np.exp(-h_log),
                subsystem="combined", order=args.order, n_modes=args.modes,
            )
            f_minus = frequency_observations(
                minus, np.asarray(union_speeds) * np.exp(h_log),
                subsystem="combined", order=args.order, n_modes=args.modes,
            )
            direct = (f_plus - f_minus) / (2.0 * h_log)
            chain = fixed_jacobian[:, 0]
            direct_checks.append({
                "alpha": alpha,
                "hub_radius_ratio": hub_ratio,
                "direct_log_step": h_log,
                "relative_l2_chain_vs_direct": float(
                    np.linalg.norm(chain - direct) / max(np.linalg.norm(direct), 1e-15)
                ),
                "max_abs_difference_over_frequency_scale": float(
                    np.max(np.abs(chain - direct)) / max(np.max(frequencies), 1e-15)
                ),
            })

            # Sensitivity of the numerical d f / d Omega_bar estimate to its
            # central-difference step. Compare against the smallest step.
            derivative_by_step = {}
            for step in (1e-3, 3e-4, 1e-4):
                derivative_by_step[step] = dimensionless_speed_derivative(
                    theta, union_speeds, subsystem="combined",
                    order=args.order, n_modes=args.modes, step=step,
                )
            reference_derivative = derivative_by_step[1e-4]
            for step, derivative in derivative_by_step.items():
                derivative_step_checks.append({
                    "alpha": alpha,
                    "hub_radius_ratio": hub_ratio,
                    "speed_derivative_step": step,
                    "relative_l2_difference_vs_1e-4": float(
                        np.linalg.norm(derivative - reference_derivative)
                        / max(np.linalg.norm(reference_derivative), 1e-15)
                    ),
                })

            for maximum, design_speeds in designs.items():
                indices = [
                    speed_index[round(float(speed), 12)]
                    for speed in design_speeds
                ]
                selected_f = f_matrix[indices]
                selected_phys = j_phys_matrix[indices]
                selected_dim = j_dim_matrix[indices]
                observations = {
                    "flapwise": (
                        selected_f[:, :args.modes].reshape(-1),
                        selected_dim[:, :args.modes, :].reshape(-1, 3),
                        selected_phys[:, :args.modes, :].reshape(-1, 3),
                    ),
                    "coupled": (
                        selected_f[:, args.modes:].reshape(-1),
                        selected_dim[:, args.modes:, :].reshape(-1, 3),
                        selected_phys[:, args.modes:, :].reshape(-1, 3),
                    ),
                    "combined": (
                        selected_f.reshape(-1),
                        selected_dim.reshape(-1, 3),
                        selected_phys.reshape(-1, 3),
                    ),
                }
                for subset, (f_obs, j_dim, j_phys) in observations.items():
                    dim_metrics = standardized_fisher_metrics(
                        f_obs, j_dim, noise_rel, scales
                    )
                    phys_metrics = standardized_fisher_metrics(
                        f_obs, j_phys, noise_rel, scales
                    )
                    rows.append({
                        "alpha": alpha,
                        "hub_radius_ratio": hub_ratio,
                        "maximum_speed_ratio": float(maximum),
                        "subsystem": subset,
                        "relative_noise": noise_rel,
                        "n_frequency_observations": int(f_obs.size),
                        "dimensionless_speed_rank": int(dim_metrics["rank"]),
                        "fixed_physical_speed_rank": int(phys_metrics["rank"]),
                        "dimensionless_log_pseudodeterminant": float(
                            dim_metrics["log_pseudodeterminant"]
                        ),
                        "fixed_physical_log_pseudodeterminant": float(
                            phys_metrics["log_pseudodeterminant"]
                        ),
                        "log_pseudodeterminant_change": float(
                            phys_metrics["log_pseudodeterminant"]
                            - dim_metrics["log_pseudodeterminant"]
                        ),
                        "dimensionless_condition": float(
                            dim_metrics["condition_identifiable_subspace"]
                        ),
                        "fixed_physical_condition": float(
                            phys_metrics["condition_identifiable_subspace"]
                        ),
                        "dimensionless_log_omega_column_norm": float(
                            np.linalg.norm(j_dim[:, 0])
                        ),
                        "fixed_physical_log_omega_column_norm": float(
                            np.linalg.norm(j_phys[:, 0])
                        ),
                    })

    # Compare design gains relative to the same maximum-speed-0.5 baseline
    # within each configuration, subsystem and derivative convention.
    lookup = {}
    for row in rows:
        key = (row["alpha"], row["hub_radius_ratio"], row["subsystem"])
        if row["maximum_speed_ratio"] == min(designs):
            lookup[key] = (
                row["dimensionless_log_pseudodeterminant"],
                row["fixed_physical_log_pseudodeterminant"],
            )
    for row in rows:
        key = (row["alpha"], row["hub_radius_ratio"], row["subsystem"])
        base_dim, base_phys = lookup[key]
        row["dimensionless_design_gain_vs_0_5"] = (
            row["dimensionless_log_pseudodeterminant"] - base_dim
        )
        row["fixed_physical_design_gain_vs_0_5"] = (
            row["fixed_physical_log_pseudodeterminant"] - base_phys
        )

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    summary = {
        "order": args.order,
        "modes_per_subsystem": args.modes,
        "speed_designs": {
            str(maximum): speeds.tolist()
            for maximum, speeds in designs.items()
        },
        "union_dimensionless_speed_grid": union_speeds,
        "baseline_physical_speed_convention": (
            "For each baseline theta, physical shaft speeds are Omega_i = "
            "omega_b * Omega_bar_i. The fixed-physical Jacobian holds those "
            "Omega_i constant when differentiating log(omega_b)."
        ),
        "chain_rule": (
            "d f / d log(omega_b) at fixed physical Omega = "
            "f - Omega_bar * d f / d Omega_bar at fixed omega_b."
        ),
        "speed_derivative_step": args.speed_derivative_step,
        "direct_log_step": args.direct_log_step,
        "relative_noise_scenario": noise_rel,
        "parameter_scales": {
            "log_omega_b": 0.01,
            "hub_radius_ratio": 0.01,
            "alpha": "0.01 * alpha",
            "note": "Local coordinate increments, not priors.",
        },
        "direct_chain_rule_checks": direct_checks,
        "speed_derivative_step_checks": derivative_step_checks,
        "results": rows,
    }
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    with (output / "fixed_physical_speed_metrics.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print(json.dumps({
        "parameter_configurations": 6,
        "speed_designs": len(designs),
        "subsets": list(subsets),
        "metric_rows": len(rows),
        "max_direct_chain_rule_relative_l2": max(
            item["relative_l2_chain_vs_direct"] for item in direct_checks
        ),
        "max_speed_step_relative_l2": max(
            item["relative_l2_difference_vs_1e-4"]
            for item in derivative_step_checks
        ),
        "output": str(output),
    }, indent=2))


if __name__ == "__main__":
    main()
