"""P-refinement study for independent Legendre/Jacobi spectral-Galerkin models.

Run from the repository root:
    python analysis/run_spectral_refinement.py --output results/spectral_refinement

The study compares consecutive spectral orders on common physical grids. It is
a discretization-convergence diagnostic for the recovered Euler-Bernoulli
model, not validation against a different beam theory or physical experiment.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "reference"))

from spectral_galerkin_reference import (  # noqa: E402
    BeamParameters,
    SpectralGalerkinRotatingBeam,
)


def displacement_mac(reference, candidate):
    """Complex displacement-only MAC between columns of two shape matrices."""
    numerator = np.abs(reference.conj().T @ candidate) ** 2
    ref_norm = np.sum(np.abs(reference) ** 2, axis=0)
    cand_norm = np.sum(np.abs(candidate) ** 2, axis=0)
    denominator = np.outer(ref_norm, cand_norm)
    return np.divide(
        numerator, denominator, out=np.zeros_like(numerator, dtype=float),
        where=denominator > 0.0,
    )


def subsystem_data(kind, omega, order, n_modes, parameters, grid, basis_family, mass_normalize):
    model = SpectralGalerkinRotatingBeam(
        omega=float(omega), order=int(order), parameters=parameters,
        basis_family=basis_family,
    )
    if kind == "coupled":
        values, _ = model.coupled_eigenpairs(n_modes, mass_normalize=mass_normalize)
        frequencies = np.sort(values.imag)
        shapes = model.coupled_mode_shapes(
            grid, n_modes, mass_normalize=mass_normalize
        )
        # Keep both physical displacement components [u, v]; no derivatives.
        shape_matrix = shapes.reshape(len(grid) * 2, n_modes)
    elif kind == "out_of_plane":
        frequencies, _ = model.out_of_plane_eigenpairs(n_modes)
        shapes = model.out_of_plane_mode_shapes(grid, n_modes)
        shape_matrix = shapes.reshape(len(grid), n_modes)
    else:
        raise ValueError(f"Unknown subsystem: {kind}")
    return np.asarray(frequencies), shape_matrix


def compare_orders(kind, omega, orders, n_modes, parameters, grid, basis_family, mass_normalize):
    """Compare valid orders and explicitly record rejected numerical solves."""
    rows = []
    previous = None
    for order in orders:
        try:
            current = subsystem_data(
                kind, omega, order, n_modes, parameters, grid, basis_family, mass_normalize
            )
        except (ValueError, np.linalg.LinAlgError) as exc:
            rows.append({
                "basis_family": basis_family,
                "mass_normalize": bool(mass_normalize),
                "subsystem": kind,
                "omega_rad_s": float(omega),
                "lower_order": previous[0] if previous is not None else "",
                "higher_order": int(order),
                "reference_mode": "",
                "matched_higher_order_mode": "",
                "relative_frequency_change": "",
                "displacement_shape_mac": "",
                "status": "solver_rejected",
                "failure_reason": f"{type(exc).__name__}: {exc}",
            })
            continue

        if previous is not None:
            prev_order, prev_freq, prev_shapes = previous
            freq, shapes = current
            mac = displacement_mac(prev_shapes, shapes)
            row_idx, col_idx = linear_sum_assignment(1.0 - mac)
            mapping = np.full(n_modes, -1, dtype=int)
            mapping[row_idx] = col_idx
            for mode in range(n_modes):
                matched = int(mapping[mode])
                rows.append({
                    "basis_family": basis_family,
                    "mass_normalize": bool(mass_normalize),
                    "subsystem": kind,
                    "omega_rad_s": float(omega),
                    "lower_order": int(prev_order),
                    "higher_order": int(order),
                    "reference_mode": mode + 1,
                    "matched_higher_order_mode": matched + 1,
                    "relative_frequency_change": float(
                        abs(freq[matched] - prev_freq[mode]) / abs(freq[matched])
                    ),
                    "displacement_shape_mac": float(mac[mode, matched]),
                    "status": "compared",
                    "failure_reason": "",
                })
        previous = (order, current[0], current[1])
    return rows

def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run_study(orders, speeds, n_modes, parameters, grid, basis_families, mass_normalize):
    rows = []
    for family in basis_families:
        for kind in ("coupled", "out_of_plane"):
            for omega in speeds:
                rows.extend(compare_orders(
                    kind, omega, orders, n_modes, parameters, grid, family, mass_normalize
                ))
    summary = {}
    for family in basis_families:
        summary[family] = {}
        for kind in ("coupled", "out_of_plane"):
            subset = [
                row for row in rows
                if row["basis_family"] == family and row["subsystem"] == kind
            ]
            valid = [row for row in subset if row["status"] == "compared"]
            failures = [row for row in subset if row["status"] == "solver_rejected"]
            item = {
                "comparisons": len(valid),
                "solver_rejections": len(failures),
                "rejected_cases": [
                    {
                        "omega_rad_s": row["omega_rad_s"],
                        "order": row["higher_order"],
                        "reason": row["failure_reason"],
                    }
                    for row in failures
                ],
            }
            if valid:
                worst = max(valid, key=lambda row: row["relative_frequency_change"])
                item.update({
                    "maximum_relative_frequency_change": worst["relative_frequency_change"],
                    "worst_case": {
                        "omega_rad_s": worst["omega_rad_s"],
                        "lower_order": worst["lower_order"],
                        "higher_order": worst["higher_order"],
                        "reference_mode": worst["reference_mode"],
                        "matched_higher_order_mode": worst["matched_higher_order_mode"],
                    },
                    "minimum_displacement_shape_mac": min(
                        row["displacement_shape_mac"] for row in valid
                    ),
                    "maximum_relative_frequency_change_by_order_pair": {
                        f'{lo}_to_{hi}': max(
                            row["relative_frequency_change"] for row in valid
                            if row["lower_order"] == lo and row["higher_order"] == hi
                        )
                        for lo, hi in sorted({
                            (row["lower_order"], row["higher_order"]) for row in valid
                        })
                    },
                    "maximum_relative_frequency_change_by_speed": {
                        str(speed): max(
                            row["relative_frequency_change"] for row in valid
                            if row["omega_rad_s"] == speed
                        )
                        for speed in sorted({row["omega_rad_s"] for row in valid})
                    },
                })
            summary[family][kind] = item
    return rows, summary

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=ROOT / "results" / "spectral_refinement")
    parser.add_argument("--orders", type=int, nargs="+",
                        default=[12, 16, 20, 24, 28, 32])
    parser.add_argument("--speeds", type=float, nargs="+",
                        default=[0.0, 100.0, 250.0, 500.0])
    parser.add_argument("--n-modes", type=int, default=6)
    parser.add_argument("--basis-families", nargs="+",
                        choices=["legendre", "jacobi"],
                        default=["legendre", "jacobi"])
    parser.add_argument("--mass-normalize", action="store_true",
                        help="Apply a Cholesky mass-coordinate transformation")
    parser.add_argument("--hub-radius", type=float, default=0.0)
    parser.add_argument("--length", type=float, default=1.0)
    args = parser.parse_args()

    if len(args.orders) < 2 or sorted(set(args.orders)) != args.orders:
        parser.error("orders must be at least two unique, increasing integers")
    if args.n_modes < 1 or args.n_modes >= min(args.orders):
        parser.error("n-modes must be positive and smaller than the lowest order")
    if any(speed < 0 for speed in args.speeds) or args.hub_radius < 0:
        parser.error("speeds and hub radius must be nonnegative")
    if args.length <= 0:
        parser.error("length must be positive")

    parameters = BeamParameters(L=args.length, hub_radius=args.hub_radius)
    parameters.validate()
    grid = np.linspace(0.0, parameters.L, 401)
    rows, summary = run_study(
        args.orders, args.speeds, args.n_modes, parameters, grid,
        args.basis_families, args.mass_normalize,
    )
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "spectral_p_refinement.csv", rows)
    metadata = {
        "model": "recovered report Euler-Bernoulli weak forms",
        "basis_families": args.basis_families,
        "mass_normalize": args.mass_normalize,
        "orders": args.orders,
        "speeds_rad_s": args.speeds,
        "n_modes": args.n_modes,
        "hub_radius_m": args.hub_radius,
        "length_m": args.length,
        "grid_points": len(grid),
        "interpretation": (
            "Consecutive-order comparisons estimate spectral discretization "
            "sensitivity only. They do not measure beam-theory model-form error "
            "or establish physical validity. A zero hub radius is illustrative "
            "unless independently specified."
        ),
        "summary": summary,
    }
    (args.output / "summary.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
