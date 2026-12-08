"""Stress-test branch-aware Jacobians around the alpha=70, a/L=0.1 veering case.

This is a numerical benchmark, not an operating-speed recommendation. The
tracking grid is refined to 0.05 in dimensionless speed over 0--24.5 and the
observation set concentrates around the previously located tracks-3/4 veering.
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

from reference.branch_identifiability import branch_aware_jacobian  # noqa: E402
from reference.identifiability import (  # noqa: E402
    finite_difference_jacobian,
    standardized_fisher_metrics,
)


def relative_difference(left, right):
    return float(np.linalg.norm(left - right) / max(np.linalg.norm(left), 1e-30))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="results/branch_veering_stress")
    parser.add_argument("--tracking-step", type=float, default=0.05)
    parser.add_argument("--order", type=int, default=16)
    parser.add_argument("--modes", type=int, default=6)
    args = parser.parse_args()

    if not np.isclose(0.5 / args.tracking_step, round(0.5 / args.tracking_step)):
        parser.error("tracking-step must divide 0.5 so all target speeds are represented")
    maximum = 24.5
    n_intervals = int(round(maximum / args.tracking_step))
    if not np.isclose(n_intervals * args.tracking_step, maximum):
        parser.error("tracking-step must divide 24.5")
    tracking_grid = np.linspace(0.0, maximum, n_intervals + 1)
    target_speeds = np.array([22.5, 23.0, 23.25, 23.5, 23.75, 24.0, 24.5])

    alpha = 70.0
    hub_ratio = 0.1
    theta = np.array([0.0, hub_ratio, alpha], dtype=float)
    hub_steps = (1e-5, 1e-4, 1e-3)
    alpha_steps = tuple(alpha * value for value in (1e-4, 1e-3, 1e-2))

    baseline, branch_j, diagnostics = branch_aware_jacobian(
        theta,
        target_speeds,
        tracking_grid=tracking_grid,
        order=args.order,
        n_modes=args.modes,
        steps={1: hub_steps, 2: alpha_steps},
        minimum_mac=0.5,
    )

    rows = []
    step_results = diagnostics["jacobian_by_step"]
    for parameter_index, parameter_name, steps in (
        (1, "hub_ratio", hub_steps),
        (2, "alpha", alpha_steps),
    ):
        for step in steps:
            key = f"{parameter_index}:{step:.12g}"
            branch_derivative = np.asarray(step_results[key], dtype=float)
            sorted_steps = np.array([1e-5, step, 1e-5]) if parameter_index == 1 else np.array([1e-5, 1e-5, step])
            sorted_baseline, sorted_j = finite_difference_jacobian(
                theta,
                target_speeds,
                subsystem="coupled",
                order=args.order,
                n_modes=args.modes,
                steps=sorted_steps,
            )
            if not np.allclose(baseline, sorted_baseline, rtol=2e-9, atol=2e-9):
                raise RuntimeError("branch and sorted baseline frequencies disagree")
            sorted_derivative = sorted_j[:, parameter_index]
            for index, speed in enumerate(target_speeds):
                sl = slice(index * args.modes, (index + 1) * args.modes)
                rows.append({
                    "parameter": parameter_name,
                    "step": float(step),
                    "dimensionless_speed": float(speed),
                    "relative_jacobian_difference": relative_difference(
                        branch_derivative[sl], sorted_derivative[sl]
                    ),
                    "branch_derivative_norm": float(np.linalg.norm(branch_derivative[sl])),
                    "sorted_derivative_norm": float(np.linalg.norm(sorted_derivative[sl])),
                })

    # Use the smallest tested central-difference step for each parameter.
    branch_selected = branch_j.copy()
    sorted_selected = np.empty_like(branch_j)
    sorted_selected[:, 0] = baseline
    for parameter_index, step in ((1, hub_steps[0]), (2, alpha_steps[0])):
        key = f"{parameter_index}:{step:.12g}"
        branch_selected[:, parameter_index] = np.asarray(step_results[key], dtype=float)
        steps = np.array([1e-5, step, 1e-5]) if parameter_index == 1 else np.array([1e-5, 1e-5, step])
        _, sorted_j = finite_difference_jacobian(
            theta, target_speeds, subsystem="coupled",
            order=args.order, n_modes=args.modes, steps=steps,
        )
        sorted_selected[:, parameter_index] = sorted_j[:, parameter_index]

    scales = np.array([0.01, 0.01, 0.01 * alpha])
    branch_metrics = standardized_fisher_metrics(
        baseline, branch_selected, 1e-3, scales
    )
    sorted_metrics = standardized_fisher_metrics(
        baseline, sorted_selected, 1e-3, scales
    )

    step_sensitivity = {}
    for parameter_index, parameter_name, steps in (
        (1, "hub_ratio", hub_steps),
        (2, "alpha", alpha_steps),
    ):
        smallest = np.asarray(step_results[f"{parameter_index}:{steps[0]:.12g}"])
        step_sensitivity[parameter_name] = {
            f"{step:.12g}": relative_difference(
                np.asarray(step_results[f"{parameter_index}:{step:.12g}"]), smallest
            )
            for step in steps
        }

    summary = {
        "configuration": {"alpha": alpha, "hub_radius_ratio": hub_ratio},
        "target_speed_grid": target_speeds.tolist(),
        "tracking_grid": {
            "start": 0.0, "stop": maximum, "step": args.tracking_step,
            "points": int(len(tracking_grid)),
        },
        "order": args.order,
        "modes": args.modes,
        "minimum_mac_gate": 0.5,
        "minimum_baseline_transition_mac": diagnostics["minimum_baseline_transition_mac"],
        "minimum_baseline_assignment_margin": diagnostics["minimum_baseline_assignment_margin"],
        "minimum_parameter_match_mac": diagnostics["minimum_parameter_match_mac"],
        "minimum_parameter_assignment_margin": diagnostics["minimum_parameter_assignment_margin"],
        "minimum_perturbed_transition_mac": diagnostics["minimum_perturbed_transition_mac"],
        "minimum_perturbed_assignment_margin": diagnostics["minimum_perturbed_assignment_margin"],
        "maximum_branch_vs_sorted_relative_jacobian_difference": max(
            row["relative_jacobian_difference"] for row in rows
        ),
        "step_size_relative_sensitivity": step_sensitivity,
        "branch_aware_fim": {
            "rank": int(branch_metrics["rank"]),
            "condition": float(branch_metrics["condition_identifiable_subspace"]),
            "log_pseudodeterminant": float(branch_metrics["log_pseudodeterminant"]),
        },
        "frequency_sorted_fim": {
            "rank": int(sorted_metrics["rank"]),
            "condition": float(sorted_metrics["condition_identifiable_subspace"]),
            "log_pseudodeterminant": float(sorted_metrics["log_pseudodeterminant"]),
        },
        "fim_log_pseudodeterminant_difference": float(
            branch_metrics["log_pseudodeterminant"] - sorted_metrics["log_pseudodeterminant"]
        ),
        "interpretation": (
            "Near-veering numerical stress test for branch identity and local sensitivities. "
            "The dimensionless speed range is a benchmark coordinate, not a physical RPM plan. "
            "All results are conditional on the reconstructed Euler-Bernoulli model and "
            "the stated illustrative parameterization."
        ),
    }

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    with (output / "jacobian_comparison.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
