"""Compare equal-count Stage 4A dimensionless speed designs using standardized FIMs."""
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
    equal_count_speed_designs,
    finite_difference_jacobian,
    standardized_fisher_metrics,
)


def _jsonable(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="results/speed_design")
    parser.add_argument("--order", type=int, default=16)
    parser.add_argument("--modes", type=int, default=6)
    parser.add_argument("--points-per-design", type=int, default=5)
    args = parser.parse_args()

    designs = equal_count_speed_designs(n_points=args.points_per_design)
    union_speeds = sorted({
        round(float(speed), 12)
        for speeds in designs.values()
        for speed in speeds
    })
    speed_index = {round(speed, 12): index for index, speed in enumerate(union_speeds)}
    noise_scenarios = (1e-4, 1e-3, 1e-2)
    subsets = ("flapwise", "coupled", "combined")
    results = []
    rows = []

    for alpha in (31.6, 70.0):
        for hub_ratio in (0.05, 0.1, 0.25):
            theta = np.array([0.0, hub_ratio, alpha])
            frequencies, jacobian = finite_difference_jacobian(
                theta,
                union_speeds,
                subsystem="combined",
                order=args.order,
                n_modes=args.modes,
            )
            frequency_matrix = frequencies.reshape(
                len(union_speeds), 2 * args.modes
            )
            jacobian_matrix = jacobian.reshape(
                len(union_speeds), 2 * args.modes, 3
            )
            parameter_scales = np.array([0.01, 0.01, 0.01 * alpha])

            for maximum, design_speeds in designs.items():
                indices = [
                    speed_index[round(float(speed), 12)]
                    for speed in design_speeds
                ]
                selected_f = frequency_matrix[indices]
                selected_j = jacobian_matrix[indices]

                observations = {
                    "flapwise": (
                        selected_f[:, :args.modes].reshape(-1),
                        selected_j[:, :args.modes, :].reshape(-1, 3),
                    ),
                    "coupled": (
                        selected_f[:, args.modes:].reshape(-1),
                        selected_j[:, args.modes:, :].reshape(-1, 3),
                    ),
                    "combined": (
                        selected_f.reshape(-1),
                        selected_j.reshape(-1, 3),
                    ),
                }

                for subset in subsets:
                    f, J = observations[subset]
                    for sigma_rel in noise_scenarios:
                        metrics = standardized_fisher_metrics(
                            f, J, sigma_rel, parameter_scales
                        )
                        item = {
                            "alpha": alpha,
                            "hub_radius_ratio": hub_ratio,
                            "maximum_speed_ratio": float(maximum),
                            "speed_ratios": design_speeds.tolist(),
                            "number_of_speed_points": int(len(design_speeds)),
                            "subsystem": subset,
                            "relative_noise": sigma_rel,
                            "number_of_frequency_observations": int(f.size),
                            "parameter_scales": parameter_scales.tolist(),
                            "rank": int(metrics["rank"]),
                            "standardized_singular_values": _jsonable(
                                metrics["singular_values"]
                            ),
                            "log_pseudodeterminant": float(
                                metrics["log_pseudodeterminant"]
                            ),
                            "condition_identifiable_subspace": float(
                                metrics["condition_identifiable_subspace"]
                            ),
                            "correlation_matrix": _jsonable(
                                metrics["correlation_matrix"]
                            ),
                            "standard_deviation_proxy_z": _jsonable(
                                metrics["standard_deviation_proxy"]
                            ),
                            "standardized_fim": _jsonable(
                                metrics["standardized_fim"]
                            ),
                        }
                        results.append(item)

    baseline = {}
    for item in results:
        if item["maximum_speed_ratio"] == min(designs):
            key = (
                item["alpha"],
                item["hub_radius_ratio"],
                item["subsystem"],
                item["relative_noise"],
            )
            baseline[key] = item["log_pseudodeterminant"]

    for item in results:
        key = (
            item["alpha"],
            item["hub_radius_ratio"],
            item["subsystem"],
            item["relative_noise"],
        )
        item["log_pseudodeterminant_gain_vs_max_0_5"] = (
            item["log_pseudodeterminant"] - baseline[key]
        )
        singular = item["standardized_singular_values"]
        rows.append({
            "alpha": item["alpha"],
            "hub_radius_ratio": item["hub_radius_ratio"],
            "maximum_speed_ratio": item["maximum_speed_ratio"],
            "subsystem": item["subsystem"],
            "relative_noise": item["relative_noise"],
            "n_speed_points": item["number_of_speed_points"],
            "n_frequency_observations": item["number_of_frequency_observations"],
            "rank": item["rank"],
            "singular_value_1": singular[0],
            "singular_value_2": singular[1],
            "singular_value_3": singular[2],
            "condition_identifiable_subspace": item[
                "condition_identifiable_subspace"
            ],
            "log_pseudodeterminant": item["log_pseudodeterminant"],
            "log_pseudodeterminant_gain_vs_max_0_5": item[
                "log_pseudodeterminant_gain_vs_max_0_5"
            ],
        })

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    summary = {
        "order": args.order,
        "modes_per_subsystem": args.modes,
        "points_per_design": args.points_per_design,
        "speed_designs": {
            str(maximum): speeds.tolist()
            for maximum, speeds in designs.items()
        },
        "union_speed_grid": union_speeds,
        "noise_scenarios": list(noise_scenarios),
        "parameter_scale_convention": {
            "log_omega_b_increment": 0.01,
            "hub_ratio_increment": 0.01,
            "alpha_increment": "0.01 * alpha (1% relative)",
            "note": "Local coordinate scaling for FIM comparison; not a prior."
        },
        "dimensionless_speed_convention": (
            "Omega_bar is held fixed when differentiating log(omega_b); "
            "not the same derivative as fixed physical shaft speed."
        ),
        "results": results,
    }
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    with (output / "speed_design_metrics.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print(json.dumps({
        "designs": len(designs),
        "parameter_configurations": 6,
        "result_rows": len(rows),
        "speed_points_per_design": args.points_per_design,
        "output": str(output),
    }, indent=2))


if __name__ == "__main__":
    main()
