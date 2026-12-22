"""Pilot fixed-physical-speed FIM for compliant-root nuisance parameters."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from reference.compliant_root_inverse import (
    PARAMETER_NAMES,
    compliant_root_fixed_physical_jacobians,
)


def run_case(alpha, hub_ratio, order, n_modes, tracking_step, max_speed):
    psi = np.array([
        0.0,
        hub_ratio,
        alpha,
        np.log(1e3),
        np.log(1e3),
        np.log(1e3),
        np.log(1e-3),
    ])
    speed_design = (0.0, 0.5, 1.0, 2.0, max_speed)
    base_steps = np.array([
        1e-4, 1e-4, 1e-3 * alpha, 1e-3, 1e-3, 1e-3, 1e-3,
    ])
    result = compliant_root_fixed_physical_jacobians(
        psi,
        baseline_dimensionless_speeds=speed_design,
        order=order,
        n_modes=n_modes,
        tracking_step=tracking_step,
        minimum_mac=0.5,
        finite_difference_steps=base_steps,
        relative_frequency_noise=1e-3,
        absolute_damping_ratio_noise=1e-3,
        relative_raw_sensor_noise=1e-3,
    )
    doubled = compliant_root_fixed_physical_jacobians(
        psi,
        baseline_dimensionless_speeds=speed_design,
        order=order,
        n_modes=n_modes,
        tracking_step=tracking_step,
        minimum_mac=0.5,
        finite_difference_steps=2.0 * base_steps,
        relative_frequency_noise=1e-3,
        absolute_damping_ratio_noise=1e-3,
        relative_raw_sensor_noise=1e-3,
    )
    step_sensitivity = {}
    for observation_name, jacobian in result["jacobians"].items():
        coarse_jacobian = doubled["jacobians"][observation_name]
        column_relative = np.linalg.norm(coarse_jacobian - jacobian, axis=0) / np.maximum(
            np.linalg.norm(jacobian, axis=0), 1e-12
        )
        step_sensitivity[observation_name] = {
            "relative_change_by_parameter": column_relative.tolist(),
            "maximum_relative_change": float(np.max(column_relative)),
        }
    summaries = {}
    for name, metrics in result["fim_metrics"].items():
        summaries[name] = {
            "rank": metrics["rank"],
            "condition_identifiable_subspace": metrics["condition_identifiable_subspace"],
            "log_pseudodeterminant": metrics["log_pseudodeterminant"],
            "singular_values": metrics["singular_values"],
            "standardized_fim": metrics["standardized_fim"],
            "correlation_matrix": metrics["correlation_matrix"],
        }
    return {
        "alpha": alpha,
        "hub_radius_ratio": hub_ratio,
        "order": order,
        "n_modes": n_modes,
        "baseline_dimensionless_speeds": list(speed_design),
        "root_stiffness_ratios": [1e3, 1e3, 1e3],
        "root_relaxation_time_seconds": 1e-3,
        "parameter_names": list(PARAMETER_NAMES),
        "parameter_scales": result["parameter_scales"].tolist(),
        "noise_scenarios": {
            "relative_damped_frequency_noise": 1e-3,
            "absolute_modal_damping_ratio_noise": 1e-3,
            "relative_raw_sensor_noise_per_quadrature": 1e-3,
            "raw_sensor_noise_scaling": "independent Gaussian noise on Re and Im; sigma_raw = 1e-3 times the maximum raw sensor amplitude per mode/channel/speed",
            "shape_feature_covariance_assumption": "full delta-method covariance propagated from independent raw complex sensor noise through the reference-sensor ratio; shared-denominator correlations retained",
        },
        "sensor_positions_x_over_L": [0.25, 0.5, 0.75, 0.9],
        "shape_normalization": "per mode/channel complex sensor ratios to a baseline-selected reference sensor, fixed under parameter perturbations",
        "fim_summaries": summaries,
        "finite_difference_step_sensitivity_2h_vs_h": step_sensitivity,
        "doubled_step_diagnostics": doubled["diagnostics"],
        "diagnostics": result["diagnostics"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="results/compliant_root_nuisance_fim")
    parser.add_argument("--order", type=int, default=10)
    parser.add_argument("--n-modes", type=int, default=8)
    parser.add_argument("--tracking-step", type=float, default=0.05)
    parser.add_argument("--max-speed", type=float, default=3.0)
    args = parser.parse_args()
    if args.order < 6 or args.n_modes < 3:
        parser.error("order must be >=6 and n-modes >=3")
    if args.tracking_step <= 0 or args.max_speed <= 0:
        parser.error("tracking-step and max-speed must be positive")
    results = [
        run_case(alpha, 0.1, args.order, args.n_modes, args.tracking_step, args.max_speed)
        for alpha in (31.6, 70.0)
    ]
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "compliant_root_nuisance_fim.json").write_text(
        json.dumps({
            "model": "dimensionless compliant-root EB model with fixed physical-speed observations",
            "parameters": list(PARAMETER_NAMES),
            "interpretation": [
                "local finite-difference Fisher information only",
                "frequency, modal damping-ratio, and sensor-normalized mode-shape observations are local features",
                "noise levels and parameter scales are illustrative scenarios, not calibrated data or priors",
                "root stiffness ratios and common physical support relaxation time are nuisance coordinates",
                "no posterior sampling or experimental validation",
            ],
            "cases": results,
        }, indent=2),
        encoding="utf-8",
    )
    compact = []
    for case in results:
        fim = {}
        for name, metrics in case["fim_summaries"].items():
            correlation = metrics["correlation_matrix"]
            fim[name] = {
                "rank": metrics["rank"],
                "condition_identifiable_subspace": metrics["condition_identifiable_subspace"],
                "alpha_log_root_axial_ratio_correlation": (
                    correlation[2][3] if correlation is not None else None
                ),
            }
        compact.append({"alpha": case["alpha"], "fim": fim})
    print(json.dumps({
        "cases": len(results),
        "output": str(output),
        "fim_summary": compact,
    }, indent=2))


if __name__ == "__main__":
    main()
