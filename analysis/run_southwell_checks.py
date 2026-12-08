"""Low-speed Southwell benchmark for the recovered rotating-beam model.

Run from the repository root:
    python analysis/run_southwell_checks.py --output results/southwell
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from reference.southwell import run_southwell_study  # noqa: E402
from reference.spectral_galerkin_reference import BeamParameters  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "southwell")
    parser.add_argument("--orders", type=int, nargs="+", default=[16, 20])
    parser.add_argument("--basis-families", nargs="+", choices=["legendre", "jacobi"],
                        default=["legendre", "jacobi"])
    parser.add_argument("--speed-ratios", type=float, nargs="+",
                        default=[0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.075, 0.1, 0.15, 0.2])
    parser.add_argument("--hub-radius", type=float, default=0.0)
    parser.add_argument("--length", type=float, default=1.0)
    args = parser.parse_args()
    if any(p < 4 for p in args.orders):
        parser.error("all spectral orders must be at least 4")
    if args.hub_radius < 0 or args.length <= 0:
        parser.error("hub radius must be nonnegative and length positive")

    parameters = BeamParameters(L=args.length, hub_radius=args.hub_radius)
    studies = [
        run_southwell_study(
            order=order, basis_family=basis, speed_ratios=args.speed_ratios,
            parameters=parameters,
        )
        for basis in args.basis_families
        for order in args.orders
    ]
    args.output.mkdir(parents=True, exist_ok=True)
    fit_rows = [fit for study in studies for fit in study["fits"]]
    sweep_rows = [
        {**row, "basis_family": study["basis_family"],
         "spectral_order": study["spectral_order"]}
        for study in studies for row in study["sweep"]
    ]
    for filename, rows in (
        ("southwell_fits.csv", fit_rows),
        ("southwell_speed_sweeps.csv", sweep_rows),
    ):
        with (args.output / filename).open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    summary = {
        "model": "recovered Euler-Bernoulli rotating cantilever",
        "hub_radius_m": args.hub_radius,
        "length_m": args.length,
        "studies": studies,
        "reference_notes": [
            "Classical uniform-cantilever flapwise Southwell coefficient is approximately 1.193.",
            "The uncoupled chordwise estimate is expected to be approximately 0.193 when the -Omega^2*M term is included.",
            "Gyroscopic coupling can change the coupled in-plane branch coefficient; compare only with literature using matching coupling and hub-radius assumptions.",
        ],
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({
        "study_count": len(studies),
        "fit_count": len(fit_rows),
        "coefficients": fit_rows,
    }, indent=2))


if __name__ == "__main__":
    main()
