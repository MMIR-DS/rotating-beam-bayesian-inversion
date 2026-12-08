"""Frequency-only identifiability under coupled-mode observation subsets.

Persistent branch labels are initialized at zero speed and continued with
mass-weighted MAC. Branch character is classified at rest from axial and
in-plane bending mass participation, then the same branch identities are
observed across each speed design. This is a theoretical modal-frequency
subset study, not a sensor-placement or mode-shape-observability model.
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

from reference.branch_identifiability import branch_aware_jacobian
from reference.identifiability import (
    equal_count_speed_designs,
    standardized_fisher_metrics,
)


def _branch_class(axial_fraction: float) -> str:
    if axial_fraction >= 0.8:
        return "axial_dominated"
    if axial_fraction <= 0.2:
        return "bending_dominated"
    return "mixed"


def _correlation_value(matrix, i, j):
    if matrix is None:
        return None
    return float(matrix[i, j])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="results/coupled_mode_subsets")
    parser.add_argument("--order", type=int, default=16)
    parser.add_argument("--modes", type=int, default=6)
    parser.add_argument("--tracking-step", type=float, default=0.125)
    parser.add_argument("--minimum-mac", type=float, default=0.5)
    args = parser.parse_args()
    if args.order < 4 or args.modes < 4 or args.tracking_step <= 0:
        parser.error("order >=4, modes >=4 and tracking-step >0 are required")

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
    character_rows = []
    configuration_rows = []

    for alpha in (31.6, 70.0):
        for hub_ratio in (0.05, 0.1, 0.25):
            theta = np.array([0.0, hub_ratio, alpha], dtype=float)
            frequencies, jacobian, diagnostics = branch_aware_jacobian(
                theta,
                target_speeds,
                tracking_grid=tracking_grid,
                order=args.order,
                n_modes=args.modes,
                minimum_mac=args.minimum_mac,
                steps={
                    1: (1e-5,),
                    2: (1e-4 * alpha,),
                },
            )

            axial_zero = np.asarray(
                diagnostics["zero_speed_axial_mass_fraction"], dtype=float
            )
            branch_classes = [_branch_class(value) for value in axial_zero]
            raw_order = np.asarray(
                diagnostics["raw_frequency_order_indices"], dtype=int
            )
            axial_by_speed = np.asarray(
                diagnostics["target_axial_mass_fraction"], dtype=float
            )
            bending_by_speed = np.asarray(
                diagnostics["target_bending_mass_fraction"], dtype=float
            )
            transition_mac = np.asarray(
                diagnostics["target_transition_mac"], dtype=float
            )
            configuration_rows.append({
                "alpha": alpha,
                "hub_radius_ratio": hub_ratio,
                "minimum_baseline_transition_mac": diagnostics[
                    "minimum_baseline_transition_mac"
                ],
                "minimum_parameter_match_mac": diagnostics[
                    "minimum_parameter_match_mac"
                ],
                "minimum_perturbed_transition_mac": diagnostics[
                    "minimum_perturbed_transition_mac"
                ],
            })

            for speed_index, speed in enumerate(target_speeds):
                for branch_index in range(args.modes):
                    sorted_index = int(raw_order[speed_index, branch_index])
                    character_rows.append({
                        "alpha": alpha,
                        "hub_radius_ratio": hub_ratio,
                        "dimensionless_speed": speed,
                        "branch_id": branch_index + 1,
                        "frequency_sorted_mode": sorted_index + 1,
                        "frequency": float(frequencies[
                            speed_index * args.modes + sorted_index
                        ]),
                        "zero_speed_branch_class": branch_classes[branch_index],
                        "zero_speed_axial_mass_fraction": float(axial_zero[branch_index]),
                        "axial_mass_fraction": float(axial_by_speed[
                            speed_index, branch_index
                        ]),
                        "bending_mass_fraction": float(bending_by_speed[
                            speed_index, branch_index
                        ]),
                        "transition_mac": float(transition_mac[
                            speed_index, branch_index
                        ]),
                    })

            subset_branches = {
                "all_coupled_modes": list(range(args.modes)),
                "bending_dominated_at_rest": [
                    i for i, value in enumerate(branch_classes)
                    if value == "bending_dominated"
                ],
                "axial_dominated_at_rest": [
                    i for i, value in enumerate(branch_classes)
                    if value == "axial_dominated"
                ],
                "mixed_at_rest": [
                    i for i, value in enumerate(branch_classes)
                    if value == "mixed"
                ],
            }

            for maximum_speed, speeds in designs.items():
                target_positions = [
                    target_speeds.index(round(float(speed), 12))
                    for speed in speeds
                ]
                for subset_name, branches in subset_branches.items():
                    observation_rows = []
                    selected_character = []
                    for target_position in target_positions:
                        for branch_index in branches:
                            sorted_index = int(
                                raw_order[target_position, branch_index]
                            )
                            observation_rows.append(
                                target_position * args.modes + sorted_index
                            )
                            selected_character.append(
                                branch_classes[branch_index]
                            )

                    if not observation_rows:
                        results.append({
                            "alpha": alpha,
                            "hub_radius_ratio": hub_ratio,
                            "maximum_speed_ratio": maximum_speed,
                            "subset": subset_name,
                            "selected_branches": "",
                            "n_modes_at_rest": 0,
                            "n_observations": 0,
                            "rank": 0,
                            "condition_identifiable_subspace": None,
                            "log_pseudodeterminant": None,
                            "singular_values": "",
                            "corr_logomega_hub": None,
                            "corr_logomega_alpha": None,
                            "corr_hub_alpha": None,
                            "std_proxy_logomega": None,
                            "std_proxy_hub": None,
                            "std_proxy_alpha": None,
                            "minimum_selected_transition_mac": None,
                        })
                        continue

                    rows = np.asarray(observation_rows, dtype=int)
                    f_selected = frequencies[rows]
                    j_selected = jacobian[rows]
                    scales = np.array([0.01, 0.01, 0.01 * alpha])
                    metrics = standardized_fisher_metrics(
                        f_selected, j_selected, noise_rel, scales
                    )
                    correlation = metrics["correlation_matrix"]
                    std_proxy = metrics["standard_deviation_proxy"]
                    selected_branch_ids = [
                        index + 1 for index in branches
                    ]
                    selected_macs = [
                        transition_mac[position, index]
                        for position in target_positions
                        for index in branches
                    ]
                    results.append({
                        "alpha": alpha,
                        "hub_radius_ratio": hub_ratio,
                        "maximum_speed_ratio": maximum_speed,
                        "subset": subset_name,
                        "selected_branches": ";".join(map(str, selected_branch_ids)),
                        "n_modes_at_rest": len(branches),
                        "n_observations": int(len(rows)),
                        "rank": int(metrics["rank"]),
                        "condition_identifiable_subspace": float(
                            metrics["condition_identifiable_subspace"]
                        ),
                        "log_pseudodeterminant": float(
                            metrics["log_pseudodeterminant"]
                        ),
                        "singular_values": ";".join(
                            f"{value:.12g}" for value in metrics["singular_values"]
                        ),
                        "corr_logomega_hub": _correlation_value(correlation, 0, 1),
                        "corr_logomega_alpha": _correlation_value(correlation, 0, 2),
                        "corr_hub_alpha": _correlation_value(correlation, 1, 2),
                        "std_proxy_logomega": (
                            float(std_proxy[0]) if std_proxy is not None else None
                        ),
                        "std_proxy_hub": (
                            float(std_proxy[1]) if std_proxy is not None else None
                        ),
                        "std_proxy_alpha": (
                            float(std_proxy[2]) if std_proxy is not None else None
                        ),
                        "minimum_selected_transition_mac": float(min(selected_macs)),
                    })

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    for filename, rows in (
        ("fim_mode_subsets.csv", results),
        ("mode_character.csv", character_rows),
        ("branch_correspondence.csv", configuration_rows),
    ):
        with (output / filename).open(
            "w", newline="", encoding="utf-8"
        ) as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    summary = {
        "model": "reconstructed rotating Euler-Bernoulli coupled axial/in-plane subsystem",
        "parameter_vector": ["log_omega_b", "hub_radius_ratio", "alpha"],
        "parameter_configurations": 6,
        "target_speeds": target_speeds,
        "tracking_step": args.tracking_step,
        "order": args.order,
        "modes": args.modes,
        "relative_noise_scenario": noise_rel,
        "parameter_scales": [0.01, 0.01, "0.01*alpha"],
        "branch_classification": (
            "At-rest mass participation: axial-dominated if axial fraction >=0.8; "
            "bending-dominated if <=0.2; otherwise mixed. Persistent branch identities "
            "are continued by mass-weighted MAC; the same rest-classified branches are "
            "selected at every speed."
        ),
        "observation_subsets": list(subset_branches),
        "interpretation_limits": (
            "Frequency-only theoretical observation subsets. Mass participation is a "
            "modal-character proxy, not a physical sensor transfer function, measurement "
            "noise model, or proof that a sensor can isolate a mode. The study uses fixed "
            "dimensionless speed and local Jacobians; physical RPM, damping, root compliance, "
            "mode-shape observations and experimental validation are not represented."
        ),
        "results": results,
        "branch_correspondence": configuration_rows,
    }
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps({
        "parameter_configurations": 6,
        "target_speed_points": len(target_speeds),
        "tracking_speed_points": len(tracking_grid),
        "fim_rows": len(results),
        "mode_character_rows": len(character_rows),
        "output": str(output),
    }, indent=2))


if __name__ == "__main__":
    main()
