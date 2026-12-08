"""Compare branch-aware and frequency-sorted Stage 4B Jacobians.

The modal labels are initialized at zero dimensionless speed, continued on a
0.125 speed grid, and matched across parameter perturbations by zero-speed
mass-weighted MAC. The derivative rows are then mapped to the baseline's
frequency-sorted observation order at each requested design speed. This keeps
the Stage 4A observation vector compatible while preventing plus/minus
eigensolver sorting from silently changing modal identity.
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
    equal_count_speed_designs,
    finite_difference_jacobian,
    standardized_fisher_metrics,
)


def _relative_norm_difference(left, right):
    return float(np.linalg.norm(left - right) / max(np.linalg.norm(left), 1e-30))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="results/branch_aware_jacobians")
    parser.add_argument("--order", type=int, default=16)
    parser.add_argument("--modes", type=int, default=6)
    parser.add_argument("--tracking-step", type=float, default=0.125)
    parser.add_argument("--minimum-mac", type=float, default=0.5)
    args = parser.parse_args()

    designs = equal_count_speed_designs()
    target_speeds = sorted({
        round(float(speed), 12)
        for values in designs.values()
        for speed in values
    })
    maximum = max(target_speeds)
    n_intervals = int(round(maximum / args.tracking_step))
    if not np.isclose(n_intervals * args.tracking_step, maximum):
        parser.error("tracking-step must divide the largest design maximum")
    tracking_grid = np.linspace(0.0, maximum, n_intervals + 1)
    if not all(np.any(np.isclose(tracking_grid, speed, atol=1e-10, rtol=0.0))
               for speed in target_speeds):
        parser.error("tracking grid must contain every design speed")

    noise_rel = 1e-3
    results = []
    step_rows = []
    jacobian_rows = []

    for alpha in (31.6, 70.0):
        for hub_ratio in (0.05, 0.1, 0.25):
            theta = np.array([0.0, hub_ratio, alpha], dtype=float)
            branch_f, branch_j, diagnostics = branch_aware_jacobian(
                theta,
                target_speeds,
                tracking_grid=tracking_grid,
                order=args.order,
                n_modes=args.modes,
                minimum_mac=args.minimum_mac,
            )
            sorted_f, sorted_j = finite_difference_jacobian(
                theta,
                target_speeds,
                subsystem="coupled",
                order=args.order,
                n_modes=args.modes,
            )
            if not np.allclose(branch_f, sorted_f, rtol=2e-9, atol=2e-9):
                raise RuntimeError("baseline branch and sorted observations disagree")

            step_jacobians = {
                key: np.asarray(value, dtype=float)
                for key, value in diagnostics["jacobian_by_step"].items()
            }
            for key, derivative in step_jacobians.items():
                parameter_index_text, step_text = key.split(":")
                parameter_index = int(parameter_index_text)
                parameter_steps = [
                    (float(key.split(":")[1]), value)
                    for key, value in step_jacobians.items()
                    if int(key.split(":")[0]) == parameter_index
                ]
                smallest_step = min(parameter_steps, key=lambda pair: pair[0])[0]
                selected = next(
                    value for value_step, value in parameter_steps
                    if np.isclose(value_step, smallest_step, rtol=1e-12, atol=0.0)
                )
                step_rows.append({
                    "alpha": alpha,
                    "hub_radius_ratio": hub_ratio,
                    "parameter": "hub_ratio" if parameter_index == 1 else "alpha",
                    "step": float(step_text),
                    "relative_difference_vs_smallest_step": _relative_norm_difference(
                        derivative, selected
                    ),
                    "relative_difference_vs_sorted_same_step": _relative_norm_difference(
                        derivative,
                        _sorted_same_step_jacobian(
                            theta, target_speeds, args, parameter_index, float(step_text)
                        ),
                    ),
                })

            for maximum_speed, speeds in designs.items():
                indices = [
                    target_speeds.index(round(float(speed), 12))
                    for speed in speeds
                ]
                obs_indices = np.concatenate([
                    np.arange(index * args.modes, (index + 1) * args.modes)
                    for index in indices
                ])
                scales = np.array([0.01, 0.01, 0.01 * alpha])
                branch_metrics = standardized_fisher_metrics(
                    branch_f[obs_indices],
                    branch_j[obs_indices],
                    noise_rel,
                    scales,
                )
                sorted_metrics = standardized_fisher_metrics(
                    sorted_f[obs_indices],
                    sorted_j[obs_indices],
                    noise_rel,
                    scales,
                )
                item = {
                    "alpha": alpha,
                    "hub_radius_ratio": hub_ratio,
                    "maximum_speed_ratio": maximum_speed,
                    "speed_ratios": speeds.tolist(),
                    "n_observations": int(len(obs_indices)),
                    "branch_aware_rank": int(branch_metrics["rank"]),
                    "sorted_rank": int(sorted_metrics["rank"]),
                    "branch_aware_condition": float(
                        branch_metrics["condition_identifiable_subspace"]
                    ),
                    "sorted_condition": float(
                        sorted_metrics["condition_identifiable_subspace"]
                    ),
                    "branch_aware_log_pseudodeterminant": float(
                        branch_metrics["log_pseudodeterminant"]
                    ),
                    "sorted_log_pseudodeterminant": float(
                        sorted_metrics["log_pseudodeterminant"]
                    ),
                    "log_pseudodeterminant_difference": float(
                        branch_metrics["log_pseudodeterminant"]
                        - sorted_metrics["log_pseudodeterminant"]
                    ),
                    "minimum_baseline_transition_mac": diagnostics[
                        "minimum_baseline_transition_mac"
                    ],
                    "minimum_parameter_match_mac": diagnostics[
                        "minimum_parameter_match_mac"
                    ],
                    "minimum_perturbed_transition_mac": diagnostics[
                        "minimum_perturbed_transition_mac"
                    ],
                }
                results.append(item)

            for row, (f_value, j_branch, j_sorted) in enumerate(
                zip(branch_f, branch_j, sorted_j)
            ):
                jacobian_rows.append({
                    "alpha": alpha,
                    "hub_radius_ratio": hub_ratio,
                    "observation_index": row,
                    "baseline_frequency": float(f_value),
                    "branch_d_log_omega_b": float(j_branch[0]),
                    "branch_d_hub_ratio": float(j_branch[1]),
                    "branch_d_alpha": float(j_branch[2]),
                    "sorted_d_hub_ratio": float(j_sorted[1]),
                    "sorted_d_alpha": float(j_sorted[2]),
                })

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    summary = {
        "parameter_vector": ["log_omega_b", "hub_radius_ratio", "alpha"],
        "observation_subsystem": "coupled axial/in-plane modes",
        "parameter_configurations": 6,
        "target_speed_grid": target_speeds,
        "tracking_speed_grid": tracking_grid.tolist(),
        "tracking_step": args.tracking_step,
        "order": args.order,
        "modes": args.modes,
        "minimum_mac_gate": args.minimum_mac,
        "relative_noise_for_fim_comparison": noise_rel,
        "step_sizes": {
            "hub_ratio_absolute": [1e-5, 1e-4, 1e-3],
            "alpha_relative": [1e-4, 1e-3, 1e-2],
        },
        "results": results,
        "interpretation": (
            "Branch-aware derivatives match perturbed eigenpairs to persistent "
            "baseline modal tracks. Returned observation rows are reindexed to "
            "baseline frequency order at each speed. A difference from the "
            "frequency-sorted Jacobian indicates mode reordering or a sensitivity "
            "to finite-difference branch assignment; it is not automatically a "
            "physical identifiability gain. The 0.125 dimensionless tracking grid "
            "is a numerical continuation resolution, not an operating-speed claim."
        ),
    }
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    with (output / "fim_comparison.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    with (output / "jacobian_rows.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(jacobian_rows[0]))
        writer.writeheader()
        writer.writerows(jacobian_rows)
    with (output / "step_size_sensitivity.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(step_rows[0]))
        writer.writeheader()
        writer.writerows(step_rows)

    print(json.dumps({
        "parameter_configurations": 6,
        "target_speed_points": len(target_speeds),
        "tracking_speed_points": len(tracking_grid),
        "fim_rows": len(results),
        "jacobian_rows": len(jacobian_rows),
        "step_size_rows": len(step_rows),
        "output": str(output),
    }, indent=2))


def _sorted_same_step_jacobian(theta, target_speeds, args, parameter_index, step):
    from reference.identifiability import frequency_observations

    plus = theta.copy()
    minus = theta.copy()
    plus[parameter_index] += step
    minus[parameter_index] -= step
    if parameter_index == 1 and minus[1] <= 0:
        raise ValueError("hub-ratio step must remain interior")
    f_plus = frequency_observations(
        plus, target_speeds, subsystem="coupled",
        order=args.order, n_modes=args.modes,
    )
    f_minus = frequency_observations(
        minus, target_speeds, subsystem="coupled",
        order=args.order, n_modes=args.modes,
    )
    return (f_plus - f_minus) / (2.0 * step)


if __name__ == "__main__":
    main()
