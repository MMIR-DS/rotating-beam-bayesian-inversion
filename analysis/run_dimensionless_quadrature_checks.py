"""Matrix-level quadrature and dimensional-equivalence verification.

Run from the repository root:
    python analysis/run_dimensionless_quadrature_checks.py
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

from reference.dimensionless_rotating_beam import DimensionlessRotatingBeam  # noqa: E402
from reference.spectral_galerkin_reference import (  # noqa: E402
    BeamParameters,
    SpectralGalerkinRotatingBeam,
)


def relative_difference(a, b):
    a = np.asarray(a)
    b = np.asarray(b)
    norm = np.linalg.norm
    denominator = max(norm(b, ord="fro") if b.ndim == 2 else norm(b),
                      np.finfo(float).tiny)
    numerator = norm(a - b, ord="fro") if a.ndim == 2 else norm(a - b)
    return float(numerator / denominator)


def run_case(order, omega, basis, parameters):
    n_low = order + 3
    n_high = 2 * order + 6
    low = DimensionlessRotatingBeam(
        omega, order, parameters, quadrature_order=n_low, basis_family=basis
    )
    high = DimensionlessRotatingBeam(
        omega, order, parameters, quadrature_order=n_high, basis_family=basis
    )
    low_matrices = (*low.coupled_matrices(), *low.out_of_plane_matrices())
    high_matrices = (*high.coupled_matrices(), *high.out_of_plane_matrices())
    names = ("M_coupled", "C_coupled", "K_coupled", "M_out_of_plane", "K_out_of_plane")
    matrix_errors = {
        name: relative_difference(a, b)
        for name, a, b in zip(names, low_matrices, high_matrices)
    }

    dimensional = SpectralGalerkinRotatingBeam(
        omega, order, parameters, basis_family=basis
    )
    dimensional_c = dimensional.coupled_frequencies(4)
    dimensional_w = dimensional.out_of_plane_frequencies(4)
    dimensionless_c = low.coupled_frequencies(4)
    dimensionless_w = low.out_of_plane_frequencies(4)
    frequency_errors = {
        "coupled": relative_difference(dimensionless_c, dimensional_c),
        "out_of_plane": relative_difference(dimensionless_w, dimensional_w),
    }
    return {
        "basis": basis,
        "order": order,
        "omega_rad_s": omega,
        "quadrature_low": n_low,
        "quadrature_high": n_high,
        "matrix_relative_frobenius_errors": matrix_errors,
        "dimensional_frequency_relative_errors": frequency_errors,
        "max_matrix_relative_error": max(matrix_errors.values()),
        "max_frequency_relative_error": max(frequency_errors.values()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "dimensionless_quadrature")
    parser.add_argument("--orders", type=int, nargs="+", default=[8, 12, 16, 20])
    parser.add_argument("--speeds", type=float, nargs="+", default=[0.0, 100.0, 300.0, 500.0])
    parser.add_argument("--basis-families", nargs="+", choices=["legendre", "jacobi"],
                        default=["legendre", "jacobi"])
    parser.add_argument("--hub-radius", type=float, default=0.0)
    parser.add_argument("--length", type=float, default=1.0)
    args = parser.parse_args()

    if any(p < 4 for p in args.orders) or any(w < 0 for w in args.speeds):
        parser.error("orders must be >=4 and speeds nonnegative")
    if args.hub_radius < 0 or args.length <= 0:
        parser.error("hub radius must be nonnegative and length positive")

    parameters = BeamParameters(L=args.length, hub_radius=args.hub_radius)
    rows = [
        run_case(p, omega, basis, parameters)
        for basis in args.basis_families
        for p in args.orders
        for omega in args.speeds
    ]
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "quadrature_matrix_checks.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=[
            "basis", "order", "omega_rad_s", "quadrature_low", "quadrature_high",
            "max_matrix_relative_error", "max_frequency_relative_error",
            "matrix_relative_frobenius_errors", "dimensional_frequency_relative_errors",
        ])
        writer.writeheader()
        for row in rows:
            writer.writerow({
                **{key: row[key] for key in (
                    "basis", "order", "omega_rad_s", "quadrature_low",
                    "quadrature_high", "max_matrix_relative_error",
                    "max_frequency_relative_error",
                )},
                "matrix_relative_frobenius_errors": json.dumps(row["matrix_relative_frobenius_errors"]),
                "dimensional_frequency_relative_errors": json.dumps(row["dimensional_frequency_relative_errors"]),
            })

    summary = {
        "model": "dimensionless recovered Euler-Bernoulli spectral-Galerkin weak forms",
        "reference_frequency": "sqrt(E*I/(rho*A*L**4))",
        "dimensionless_rotation": "Omega/reference_frequency",
        "orders": args.orders,
        "speeds_rad_s": args.speeds,
        "basis_families": args.basis_families,
        "hub_radius_m": args.hub_radius,
        "length_m": args.length,
        "maximum_matrix_relative_error": max(row["max_matrix_relative_error"] for row in rows),
        "maximum_dimensional_frequency_relative_error": max(
            row["max_frequency_relative_error"] for row in rows
        ),
        "cases": rows,
        "interpretation": (
            "The p+3 Gauss rule is compared directly with a higher-order rule at "
            "the assembled matrix level. Dimensional and dimensionless eigenfrequencies "
            "are cross-checked independently. Passing these checks establishes algebraic "
            "and quadrature consistency, not physical model validity."
        ),
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({
        key: summary[key] for key in (
            "maximum_matrix_relative_error",
            "maximum_dimensional_frequency_relative_error",
            "orders", "speeds_rad_s", "basis_families",
        )
    }, indent=2))


if __name__ == "__main__":
    main()
