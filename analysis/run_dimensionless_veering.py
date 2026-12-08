"""Dimensionless coupled mode-identity and veering sweep.

Default configurations include the illustrative reconstructed baseline
(alpha=sqrt(A*L^2/I)=31.62, a/L=0) and the Yoo–Shin comparison setting
(alpha=70, a/L=0.1). These are model-comparison cases, not measured properties.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from reference.coupled_mode_sweep import run_dimensionless_coupled_sweep  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "dimensionless_veering")
    parser.add_argument("--max-speed-ratio", type=float, default=30.0)
    parser.add_argument("--speed-step", type=float, default=0.5)
    parser.add_argument("--order", type=int, default=16)
    parser.add_argument("--basis-family", choices=["legendre", "jacobi"], default="legendre")
    parser.add_argument("--modes", type=int, default=6)
    parser.add_argument("--configuration", choices=["baseline", "benchmark", "both"], default="both")
    args = parser.parse_args()
    if args.order < 4 or args.modes < 4 or args.speed_step <= 0:
        parser.error("order >=4, modes >=4 and speed-step >0 are required")

    configurations = {
        "baseline": [{"label": "reconstructed_baseline", "alpha": 31.6227766017, "hub_radius_ratio": 0.0}],
        "benchmark": [{"label": "yoo_shin_comparison", "alpha": 70.0, "hub_radius_ratio": 0.1}],
        "both": [
            {"label": "reconstructed_baseline", "alpha": 31.6227766017, "hub_radius_ratio": 0.0},
            {"label": "yoo_shin_comparison", "alpha": 70.0, "hub_radius_ratio": 0.1},
        ],
    }[args.configuration]
    all_rows, summaries = [], []
    for config in configurations:
        rows, summary = run_dimensionless_coupled_sweep(
            alpha=config["alpha"],
            hub_radius_ratio=config["hub_radius_ratio"],
            max_speed_ratio=args.max_speed_ratio,
            speed_step=args.speed_step,
            order=args.order,
            basis_family=args.basis_family,
            n_modes=args.modes,
        )
        for row in rows:
            all_rows.append({"configuration": config["label"], **row})
        summaries.append({"configuration": config["label"], **summary})

    args.output.mkdir(parents=True, exist_ok=True)
    if all_rows:
        with (args.output / "coupled_mode_tracks.csv").open(
            "w", newline="", encoding="utf-8"
        ) as stream:
            writer = csv.DictWriter(stream, fieldnames=list(all_rows[0]))
            writer.writeheader()
            writer.writerows(all_rows)
    result = {
        "model": "dimensionless recovered rotating Euler-Bernoulli coupled axial/in-plane subsystem",
        "benchmark": "Yoo and Shin (1998), alpha=70, hub-radius ratio=0.1 comparison case",
        "summaries": summaries,
        "interpretation_limit": (
            "A mode-veering pattern is a qualitative model comparison. Exact numerical "
            "agreement requires matching the original paper's full normalization, assumed "
            "modes and all modelling assumptions. The reconstructed baseline uses "
            "illustrative parameters because original apparatus properties are unavailable."
        ),
    }
    (args.output / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    main()
