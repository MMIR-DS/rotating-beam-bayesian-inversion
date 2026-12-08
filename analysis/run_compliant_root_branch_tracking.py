"""Stress-test compliant-root branch continuation and parameter-family matching."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from reference.compliant_root_rotating_beam import DimensionlessCompliantRootBeam
from reference.compliant_root_mode_tracking import (
    match_compliant_root_mode_family,
    track_compliant_root_coupled_branches,
    track_compliant_root_out_of_plane_branches,
)


def _zero_speed_modes(theta, order, n_modes, stiffness, relaxation_time, out_of_plane):
    model = DimensionlessCompliantRootBeam(
        theta, omega_bar=0.0, order=order,
        root_axial_ratio=stiffness,
        root_transverse_ratio=stiffness,
        root_rotation_ratio=stiffness,
        root_relaxation_time=relaxation_time,
    )
    result = (
        model.out_of_plane_eigenpairs(n_modes=n_modes)
        if out_of_plane else model.eigenpairs(n_modes=n_modes)
    )
    return result["modes"], result["matrices"]["M"]


def _family_match_summary(theta, order, n_modes, stiffness, relaxation_time, out_of_plane):
    base_modes, mass = _zero_speed_modes(
        theta, order, n_modes, stiffness, relaxation_time, out_of_plane
    )
    perturbations = {
        "log_omega_b_plus_0.01": (theta + np.array([0.01, 0.0, 0.0]), stiffness, relaxation_time),
        "hub_ratio_plus_1e-4": (theta + np.array([0.0, 1e-4, 0.0]), stiffness, relaxation_time),
        "alpha_plus_0.1pct": (theta + np.array([0.0, 0.0, 1e-3 * theta[2]]), stiffness, relaxation_time),
        "root_stiffness_plus_1pct": (theta, stiffness * 1.01, relaxation_time),
        "support_time_plus_1pct": (theta, stiffness, relaxation_time * 1.01),
    }
    output = {}
    for name, (candidate_theta, candidate_stiffness, candidate_time) in perturbations.items():
        modes, _ = _zero_speed_modes(
            candidate_theta, order, n_modes, candidate_stiffness,
            candidate_time, out_of_plane,
        )
        match = match_compliant_root_mode_family(
            base_modes, modes, mass, minimum_mac=0.5
        )
        output[name] = {
            "minimum_mac": float(np.min(match["scores"])),
            "minimum_row_assignment_margin": float(np.min(match["margins"])),
        }
    return output


def run_configuration(alpha, hub_ratio, order, n_modes, speeds):
    theta = np.array([0.0, hub_ratio, alpha])
    rows = []
    for stiffness in (100.0, 1e3, 1e5):
        for subsystem, tracker in (
            ("coupled", track_compliant_root_coupled_branches),
            ("out_of_plane", track_compliant_root_out_of_plane_branches),
        ):
            result = tracker(
                theta,
                speeds,
                order=order,
                n_modes=n_modes,
                root_axial_ratio=stiffness,
                root_transverse_ratio=stiffness,
                root_rotation_ratio=stiffness,
                root_relaxation_time=1e-3,
                minimum_mac=0.0,
            )
            identity = np.arange(n_modes)
            raw = result["raw_frequency_order_indices"]
            transition = result["transition_mac"][1:]
            minimum_location = np.unravel_index(
                int(np.argmin(transition)), transition.shape
            )
            minimum_mac = float(transition[minimum_location])
            minimum_mac_speed = float(speeds[minimum_location[0] + 1])
            minimum_mac_branch = int(minimum_location[1])
            minimum_row = minimum_location[0] + 1
            neighborhood = []
            for row_index in range(max(1, minimum_row - 1), min(len(speeds), minimum_row + 2)):
                branch_frequency = float(result["frequencies"][row_index, minimum_mac_branch])
                nearest_gap = float(np.min(np.abs(
                    np.delete(result["frequencies"][row_index], minimum_mac_branch)
                    - branch_frequency
                )))
                neighborhood.append({
                    "speed": float(speeds[row_index]),
                    "transition_mac_for_branch": float(result["transition_mac"][row_index, minimum_mac_branch]),
                    "assignment_margin_for_branch": float(result["transition_assignment_margin"][row_index, minimum_mac_branch]),
                    "branch_frequency": branch_frequency,
                    "nearest_branch_frequency_gap": nearest_gap,
                    "raw_frequency_order_index": int(raw[row_index, minimum_mac_branch]),
                })
            order_switch_rows = [
                int(i) for i in range(1, len(speeds))
                if not np.array_equal(raw[i], identity)
            ]
            rows.append({
                "subsystem": subsystem,
                "root_stiffness_ratio": stiffness,
                "minimum_transition_mac": minimum_mac,
                "minimum_transition_mac_speed": minimum_mac_speed,
                "minimum_transition_mac_branch": minimum_mac_branch,
                "minimum_mac_neighborhood": neighborhood,
                "passes_mac_0_5_gate": bool(minimum_mac >= 0.5),
                "number_of_transitions_below_mac_0_5": int(np.sum(transition < 0.5)),
                "minimum_transition_assignment_margin": float(
                    np.min(result["transition_assignment_margin"][1:])
                ),
                "frequency_order_switch_speed_indices": order_switch_rows,
                "minimum_damping_ratio": float(np.min(result["damping_ratios"])),
                "maximum_damping_ratio": float(np.max(result["damping_ratios"])),
                "parameter_family_matches": _family_match_summary(
                    theta, order, n_modes, stiffness, 1e-3,
                    out_of_plane=(subsystem == "out_of_plane"),
                ),
            })
    return {
        "alpha": alpha,
        "hub_radius_ratio": hub_ratio,
        "speed_grid": speeds.tolist(),
        "subsystem_results": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="results/compliant_root_branch_tracking")
    parser.add_argument("--order", type=int, default=10)
    parser.add_argument("--n-modes", type=int, default=6)
    parser.add_argument("--max-speed", type=float, default=3.0)
    parser.add_argument("--speed-step", type=float, default=0.25)
    args = parser.parse_args()
    if args.order < 6 or args.n_modes < 2:
        parser.error("order must be >=6 and n-modes >=2")
    if args.max_speed <= 0 or args.speed_step <= 0:
        parser.error("max-speed and speed-step must be positive")
    count = int(round(args.max_speed / args.speed_step))
    if not np.isclose(count * args.speed_step, args.max_speed):
        parser.error("max-speed must be an integer multiple of speed-step")
    speeds = np.linspace(0.0, args.max_speed, count + 1)
    results = [
        run_configuration(alpha, hub, args.order, args.n_modes, speeds)
        for alpha in (31.6, 70.0)
        for hub in (0.05, 0.1, 0.25)
    ]
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "compliant_root_branch_tracking.json").write_text(
        json.dumps({
            "model": "dimensionless compliant-root EB model with Kelvin-Voigt support damping",
            "root_relaxation_time_seconds": 1e-3,
            "speed_units": "dimensionless Omega_bar",
            "frequency_order_switches": "raw frequency-order index differs from persistent MAC branch order",
            "limitations": [
                "illustrative configurations and support stiffnesses, not calibrated physical values",
                "branch MAC continuation is a numerical identity diagnostic, not sensor observability",
                "the exploratory runner records but does not enforce the 0.5 MAC gate; all sub-threshold cases are flagged and must be refined before Jacobian use",
                "parameter-family matching is performed at zero speed only",
                "no Jacobian, Fisher information, posterior or experimental validation is included",
            ],
            "configurations": results,
        }, indent=2),
        encoding="utf-8",
    )
    print(json.dumps({"configurations": len(results), "speed_points": len(speeds), "output": str(output)}, indent=2))


if __name__ == "__main__":
    main()
