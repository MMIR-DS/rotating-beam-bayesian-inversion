"""Screen four idealized sensor-position layouts for compliant-root mode shapes."""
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


SENSOR_LAYOUTS = {
    "baseline_spread": [0.25, 0.5, 0.75, 0.9],
    "tip_biased": [0.5, 0.7, 0.85, 0.95],
    "midspan": [0.2, 0.4, 0.6, 0.8],
    "root_biased": [0.1, 0.2, 0.3, 0.4],
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="results/compliant_root_sensor_sweep")
    parser.add_argument("--order", type=int, default=10)
    parser.add_argument("--n-modes", type=int, default=8)
    parser.add_argument("--tracking-step", type=float, default=0.05)
    args = parser.parse_args()

    alpha = 31.6
    hub_ratio = 0.1
    psi = np.array([
        0.0, hub_ratio, alpha,
        np.log(1e3), np.log(1e3), np.log(1e3), np.log(1e-3),
    ])
    speed_design = (0.0, 0.5, 1.0, 2.0, 3.0)
    selected_metrics = (
        "coupled_shape",
        "out_of_plane_shape",
        "combined_shape",
        "combined_frequency_shape",
        "combined_frequency_damping_shape",
    )
    layouts = []
    for name, positions in SENSOR_LAYOUTS.items():
        result = compliant_root_fixed_physical_jacobians(
            psi,
            baseline_dimensionless_speeds=speed_design,
            order=args.order,
            n_modes=args.n_modes,
            tracking_step=args.tracking_step,
            minimum_mac=0.5,
            relative_frequency_noise=1e-3,
            absolute_damping_ratio_noise=1e-3,
            absolute_shape_noise=1e-3,
            sensor_positions=positions,
        )
        summaries = {}
        for metric_name in selected_metrics:
            metric = result["fim_metrics"][metric_name]
            summaries[metric_name] = {
                "rank": metric["rank"],
                "condition_identifiable_subspace": metric["condition_identifiable_subspace"],
                "log_pseudodeterminant": metric["log_pseudodeterminant"],
                "singular_values": metric["singular_values"],
                "correlation_matrix": metric["correlation_matrix"],
            }
        layouts.append({
            "layout": name,
            "sensor_positions_x_over_L": positions,
            "fim_summaries": summaries,
            "diagnostics": result["diagnostics"],
        })

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "compliant_root_sensor_position_sweep.json").write_text(
        json.dumps({
            "model": "fixed-physical-speed compliant-root modal inverse model",
            "configuration": {
                "alpha": alpha,
                "hub_radius_ratio": hub_ratio,
                "root_stiffness_ratios": [1e3, 1e3, 1e3],
                "root_relaxation_time_seconds": 1e-3,
                "baseline_dimensionless_speeds": list(speed_design),
                "order": args.order,
                "n_modes": args.n_modes,
                "tracking_step": args.tracking_step,
            },
            "shape_normalization": "per mode/channel complex sensor ratios to a baseline-selected reference sensor, fixed under parameter perturbations",
            "noise_scenarios": {
                "relative_damped_frequency_noise": 1e-3,
                "absolute_modal_damping_ratio_noise": 1e-3,
                "absolute_reference_sensor_shape_feature_noise": 1e-3,\n                "shape_feature_covariance_assumption": "diagonal covariance: independent equal-variance additive noise on each real and imaginary reference-normalized sensor feature; induced correlations from shared noisy reference sensors are ignored",
            },
            "limitations": [
                "one illustrative alpha/hub configuration only",
                "idealized point-displacement sensors, no transfer functions or spatial averaging",
                "diagonal independent equal-variance noise on real/imag reference-normalized features; induced reference-sensor correlations are ignored",
                "no sensor orientation, excitation/observability or calibration",
                "local FIM only; no posterior or experimental validation",
            ],
            "layouts": layouts,
        }, indent=2),
        encoding="utf-8",
    )
    compact = []
    for layout in layouts:
        fim = {}
        for name, metrics in layout["fim_summaries"].items():
            correlation = metrics["correlation_matrix"]
            fim[name] = {
                "rank": metrics["rank"],
                "condition_identifiable_subspace": metrics["condition_identifiable_subspace"],
                "alpha_log_root_axial_ratio_correlation": (
                    correlation[2][3] if correlation is not None else None
                ),
            }
        compact.append({
            "layout": layout["layout"],
            "sensor_positions_x_over_L": layout["sensor_positions_x_over_L"],
            "fim": fim,
        })
    print(json.dumps({
        "layouts": len(layouts),
        "output": str(output),
        "fim_summary": compact,
    }, indent=2))


if __name__ == "__main__":
    main()
