"""Run Stage 4A forward-observation and Jacobian structural checks."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from reference.identifiability import finite_difference_jacobian, fisher_information  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="results/identifiability_jacobians")
    parser.add_argument("--order", type=int, default=16)
    parser.add_argument("--modes", type=int, default=6)
    args = parser.parse_args()

    speeds = np.array([0.0, 0.5, 1.0, 2.0, 3.13])
    noise_scenarios = (1e-4, 1e-3, 1e-2)
    rows = []
    summaries = []
    for alpha in (31.6, 70.0):
        for hub_ratio in (0.05, 0.1, 0.25):
            theta = np.array([0.0, hub_ratio, alpha])
            for subset in ("flapwise", "coupled", "combined"):
                frequencies, jacobian = finite_difference_jacobian(
                    theta,
                    speeds,
                    subsystem=subset,
                    order=args.order,
                    n_modes=args.modes,
                )
                scale = max(np.linalg.norm(jacobian[:, 0]), 1.0)
                alpha_leakage = float(np.linalg.norm(jacobian[:, 2]) / scale)
                alpha_relative_sensitivity = float(
                    np.linalg.norm(alpha * jacobian[:, 2] / frequencies)
                    / np.sqrt(frequencies.size)
                )
                omega_scale_error = float(
                    np.linalg.norm(jacobian[:, 0] - frequencies)
                    / np.linalg.norm(frequencies)
                )
                fim_summaries = {}
                for sigma_rel in noise_scenarios:
                    fim, whitened = fisher_information(
                        frequencies, jacobian, sigma_rel
                    )
                    singular_values = np.linalg.svd(whitened, compute_uv=False)
                    fim_summaries[str(sigma_rel)] = {
                        "fim": fim.tolist(),
                        "whitened_jacobian_singular_values": singular_values.tolist(),
                        "numerical_rank": int(np.linalg.matrix_rank(whitened)),
                    }
                summaries.append({
                    "alpha": alpha,
                    "hub_radius_ratio": hub_ratio,
                    "subsystem": subset,
                    "speed_ratios": speeds.tolist(),
                    "frequency_count": int(frequencies.size),
                    "alpha_column_norm_over_log_omega_column_norm": alpha_leakage,
                    "alpha_relative_sensitivity_rms": alpha_relative_sensitivity,
                    "log_omega_column_relative_error_vs_frequency": omega_scale_error,
                    "noise_scenarios": fim_summaries,
                })
                for row_index, frequency in enumerate(frequencies):
                    rows.append({
                        "alpha": alpha,
                        "hub_radius_ratio": hub_ratio,
                        "subsystem": subset,
                        "observation_index": row_index,
                        "frequency": float(frequency),
                        "d_frequency_d_log_omega_b": float(jacobian[row_index, 0]),
                        "d_frequency_d_hub_ratio": float(jacobian[row_index, 1]),
                        "d_frequency_d_alpha": float(jacobian[row_index, 2]),
                    })

    flap = [s for s in summaries if s["subsystem"] == "flapwise"]
    coupled = [s for s in summaries if s["subsystem"] == "coupled"]
    max_flap_leakage = max(
        s["alpha_column_norm_over_log_omega_column_norm"] for s in flap
    )
    min_coupled_alpha_sensitivity = min(
        s["alpha_relative_sensitivity_rms"] for s in coupled
    )
    if max_flap_leakage > 1e-8:
        raise RuntimeError(
            f"flapwise alpha-independence check failed: {max_flap_leakage:.3e}"
        )
    if min_coupled_alpha_sensitivity < 1e-5:
        raise RuntimeError(
            "coupled subsystem did not show the expected alpha sensitivity: "
            f"{min_coupled_alpha_sensitivity:.3e}"
        )
    max_omega_scale_error = max(
        s["log_omega_column_relative_error_vs_frequency"] for s in summaries
    )
    if max_omega_scale_error > 2e-6:
        raise RuntimeError(
            f"log-omega scaling check failed: {max_omega_scale_error:.3e}"
        )

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "summary.json").write_text(
        json.dumps({
            "speeds": speeds.tolist(),
            "order": args.order,
            "modes": args.modes,
            "parameter_cases": len(summaries),
            "max_flapwise_alpha_leakage": max_flap_leakage,
            "min_coupled_alpha_relative_sensitivity": min_coupled_alpha_sensitivity,
            "max_log_omega_scaling_relative_error": max_omega_scale_error,
            "results": summaries,
        }, indent=2),
        encoding="utf-8",
    )
    with (output / "jacobian_rows.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps({
        "parameter_cases": len(summaries),
        "max_flapwise_alpha_leakage": max_flap_leakage,
        "min_coupled_alpha_relative_sensitivity": min_coupled_alpha_sensitivity,
        "max_log_omega_scaling_relative_error": max_omega_scale_error,
        "output": str(output),
    }, indent=2))


if __name__ == "__main__":
    main()
