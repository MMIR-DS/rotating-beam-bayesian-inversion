"""Fixed-physical-speed frequency/shape identifiability diagnostic."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from reference.fixed_physical_measurements import fixed_physical_measurement_jacobians
from reference.identifiability import equal_count_speed_designs


def _metrics(jacobian, noise_scales, parameter_scales):
    whitened = np.asarray(jacobian, dtype=float) / np.asarray(noise_scales, dtype=float)[:, None]
    standardized = whitened * np.asarray(parameter_scales, dtype=float)[None, :]
    singular = np.linalg.svd(standardized, compute_uv=False)
    tolerance = max(standardized.shape) * np.finfo(float).eps * singular[0] if singular.size and singular[0] else 0.0
    rank = int(np.count_nonzero(singular > tolerance))
    positive = singular[:rank]
    return {
        "rank": rank,
        "condition": float(positive[0] / positive[-1]) if rank > 1 else 1.0,
        "log_pseudodeterminant": float(2.0 * np.sum(np.log(positive))) if rank else float("-inf"),
        "singular_values": singular.tolist(),
        "standard_deviation_proxy": None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="results/fixed_physical_mode_shapes")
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
    union_speeds = sorted({round(float(s), 12) for v in designs.values() for s in v})
    results, config_summaries = [], []
    for alpha in (31.6, 70.0):
        for hub in (0.05, 0.1, 0.25):
            theta = np.array([0.0, hub, alpha])
            result = fixed_physical_measurement_jacobians(
                theta, union_speeds, tracking_step=args.tracking_step,
                order=args.order, n_modes=args.modes,
                minimum_mac=args.minimum_mac,
            )
            diag = result["diagnostics"]
            config_summaries.append({
                "alpha": alpha,
                "hub_radius_ratio": hub,
                "minimum_selected_branch_mac": diag["minimum_selected_branch_mac"],
                "log_omega_shape_chain_rule_relative_error": diag["log_omega_shape_chain_rule_relative_error"],
                "branch_classes": diag["branch_classes"],
                "selected_branch_count": diag["selected_branch_count"],
                "selected_steps": diag["selected_steps"],
                "finite_difference_step_sensitivity": diag["finite_difference_step_sensitivity"],
                "step_results": diag["step_results"],
            })
            n_speed = len(union_speeds)
            n_mode = args.modes
            n_sensor = 4
            selected_branches = diag["selected_branch_count"]
            n_complex = selected_branches * n_speed * n_sensor
            for maximum, speed_design in designs.items():
                speed_indices = [union_speeds.index(round(float(s), 12)) for s in speed_design]
                frequency_rows = [i*n_mode + mode for i in speed_indices for mode in range(n_mode)]
                jf = result["frequency_jacobian"][frequency_rows]
                f = result["frequencies"][frequency_rows]
                jf_white = jf / (args.frequency_noise * f[:, None])

                shape_positions = []
                for branch_position in range(selected_branches):
                    for speed_index in speed_indices:
                        shape_positions.extend(
                            branch_position*n_speed*n_sensor + speed_index*n_sensor + sensor
                            for sensor in range(n_sensor)
                        )
                shape_rows = np.asarray(shape_positions + [i+n_complex for i in shape_positions], dtype=int)
                js = result["shape_jacobian"][shape_rows]
                js_white = js / args.shape_noise
                scales = np.array([0.01, 0.01, 0.01*alpha])
                blocks = {
                    "frequency_only": jf_white,
                    "shape_only": js_white,
                    "frequency_plus_shape": np.vstack((jf_white, js_white)),
                }
                for observation, matrix in blocks.items():
                    metric = _metrics(matrix, np.ones(matrix.shape[0]), scales)
                    results.append({
                        "alpha": alpha,
                        "hub_radius_ratio": hub,
                        "maximum_baseline_dimensionless_speed": float(maximum),
                        "observation_type": observation,
                        "rank": metric["rank"],
                        "condition_identifiable_subspace": metric["condition"],
                        "log_pseudodeterminant": metric["log_pseudodeterminant"],
                        "singular_values": ";".join(f"{v:.12g}" for v in metric["singular_values"]),
                        "n_frequency_observations": len(frequency_rows) if observation != "shape_only" else 0,
                        "n_shape_real_imag_observations": len(shape_rows) if observation != "frequency_only" else 0,
                        "minimum_selected_branch_mac": diag["minimum_selected_branch_mac"],
                        "log_omega_shape_chain_rule_relative_error": diag["log_omega_shape_chain_rule_relative_error"],
                    })

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    for filename, rows in (("fixed_physical_fim.csv", results), ("fixed_physical_diagnostics.json", config_summaries)):
        if filename.endswith(".csv"):
            with (output/filename).open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
        else:
            (output/filename).write_text(json.dumps(rows, indent=2), encoding="utf-8")
    summary = {
        "model": "reconstructed Euler-Bernoulli coupled axial/in-plane subsystem",
        "speed_convention": "fixed physical Omega; dimensionless targets recomputed under every parameter perturbation",
        "baseline_dimensionless_speed_designs": {str(k): v.tolist() for k,v in designs.items()},
        "physical_speeds_are_configuration_specific": True,
        "noise_scenarios": {"frequency_relative": args.frequency_noise, "normalized_shape_absolute": args.shape_noise},
        "parameter_scales": [0.01, 0.01, "0.01*alpha"],
        "sensor_positions_x_over_L": [0.25, 0.5, 0.75, 0.9],
        "limitations": "Idealized normalized point displacement observations; not calibrated sensor data. No spatial averaging, covariance, damping, root compliance, excitation/observability or experiments. FIM is local and is not posterior uncertainty. Physical speeds are generated from illustrative baseline omega_b=1 realizations.",
        "configurations": config_summaries,
        "results": results,
    }
    (output/"summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({"configurations": len(config_summaries), "rows": len(results), "output": str(output)}, indent=2))


if __name__ == "__main__":
    main()
