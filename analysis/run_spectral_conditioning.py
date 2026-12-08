"""Conditioning and eigenpair-residual diagnostics for the coupled spectral model.

This diagnostic deliberately bypasses no quality gate in production code: it
recomputes the generalized state-space spectrum only to report why a selected
order/speed would pass or fail the existing real-part gate. It also compares
default and doubled quadrature orders.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.linalg import eig

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "reference"))

from spectral_galerkin_reference import (  # noqa: E402
    BeamParameters,
    SpectralGalerkinRotatingBeam,
)


def raw_coupled_spectrum(model, n_modes):
    """Return selected positive-imaginary eigenvalues and normalized QEP residuals."""
    M, C, K = model.coupled_matrices()
    left, right = model._state_pencil(M, C, K)
    values, left_vectors, vectors = eig(left, right, left=True, right=True)
    selected = np.flatnonzero(np.isfinite(values) & (values.imag > 1e-7))
    selected = selected[np.argsort(values[selected].imag)][:n_modes]
    if len(selected) < n_modes:
        raise ValueError("Insufficient positive-imaginary eigenvalues")
    lam = values[selected]
    q = vectors[:M.shape[0], selected]
    residuals = []
    eigenvalue_conditions = []
    for j, value in enumerate(lam):
        qj = q[:, j]
        residual = (value**2 * M + value * C + K) @ qj
        scale = (
            np.linalg.norm(M, 2) * abs(value)**2
            + np.linalg.norm(C, 2) * abs(value)
            + np.linalg.norm(K, 2)
        ) * np.linalg.norm(qj)
        residuals.append(float(np.linalg.norm(residual) / max(scale, np.finfo(float).tiny)))
        right_vector = vectors[:, selected[j]]
        left_vector = left_vectors[:, selected[j]]
        denominator = abs(np.vdot(left_vector, right @ right_vector))
        condition_scale = np.linalg.norm(left, 2) + abs(value) * np.linalg.norm(right, 2)
        eigenvalue_conditions.append(float(
            np.linalg.norm(left_vector) * np.linalg.norm(right_vector)
            * condition_scale / max(denominator, np.finfo(float).tiny)
        ))
    scaled_real = np.abs(lam.real) / np.maximum(1.0, np.abs(lam))
    return lam, np.asarray(residuals), scaled_real, np.asarray(eigenvalue_conditions), M, K


def matrix_conditioning(M, K):
    """Report raw and diagonally equilibrated mass/stiffness condition numbers."""
    scale = 1.0 / np.sqrt(np.maximum(np.diag(M), np.finfo(float).tiny))
    D = np.diag(scale)
    Ms = D @ M @ D
    Ks = D @ K @ D
    return {
        "mass_condition_raw": float(np.linalg.cond(M)),
        "mass_condition_diagonally_scaled": float(np.linalg.cond(Ms)),
        "stiffness_condition_raw": float(np.linalg.cond(K)),
        "stiffness_condition_diagonally_scaled": float(np.linalg.cond(Ks)),
    }


def diagnose_case(omega, order, n_modes, parameters, quadrature_multiplier=2, basis_family="legendre"):
    base_nq = max(80, 4 * order + 24)
    models = [
        SpectralGalerkinRotatingBeam(
            omega, order, parameters, quadrature_order=base_nq,
            basis_family=basis_family
        ),
        SpectralGalerkinRotatingBeam(
            omega, order, parameters,
            quadrature_order=base_nq * quadrature_multiplier,
            basis_family=basis_family,
        ),
    ]
    spectra = [
        raw_coupled_spectrum(model, n_modes)
        for model in models
    ]
    lam, residuals, scaled_real, eigenvalue_conditions, M, K = spectra[0]
    lam_hi = spectra[1][0]
    quadrature_change = np.abs(lam_hi.imag - lam.imag) / np.maximum(
        np.abs(lam_hi.imag), np.finfo(float).tiny
    )
    worst_quadrature_mode = int(np.argmax(quadrature_change) + 1)
    worst_condition_mode = int(np.argmax(eigenvalue_conditions) + 1)
    return {
        "basis_family": basis_family,
        "omega_rad_s": float(omega),
        "spectral_order": int(order),
        "base_quadrature_points": int(base_nq),
        "comparison_quadrature_points": int(base_nq * quadrature_multiplier),
        "max_scaled_real_part": float(np.max(scaled_real)),
        "existing_gate_threshold": 2e-7,
        "existing_gate_would_reject": bool(np.max(scaled_real) > 2e-7),
        "max_normalized_qep_residual": float(np.max(residuals)),
        "max_generalized_eigenvalue_condition": float(np.max(eigenvalue_conditions)),
        "worst_eigenvalue_condition_mode": worst_condition_mode,
        "max_relative_frequency_change_on_quadrature_doubling": float(
            np.max(quadrature_change)
        ),
        "worst_quadrature_change_mode": worst_quadrature_mode,
        "minimum_selected_frequency_rad_s": float(np.min(lam.imag)),
        "maximum_selected_frequency_rad_s": float(np.max(lam.imag)),
        **matrix_conditioning(M, K),
    }


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=ROOT / "results" / "spectral_conditioning")
    parser.add_argument("--orders", type=int, nargs="+",
                        default=[12, 16, 20, 24, 28, 32])
    parser.add_argument("--speeds", type=float, nargs="+",
                        default=[0.0, 100.0, 250.0, 500.0])
    parser.add_argument("--n-modes", type=int, default=6)
    parser.add_argument("--basis-families", nargs="+",
                        choices=["legendre", "jacobi"],
                        default=["legendre", "jacobi"])
    parser.add_argument("--hub-radius", type=float, default=0.0)
    args = parser.parse_args()

    if any(order < 4 for order in args.orders):
        parser.error("all spectral orders must be at least 4")
    if args.n_modes < 1 or args.n_modes >= min(args.orders):
        parser.error("n-modes must be positive and below the smallest order")
    if any(speed < 0 for speed in args.speeds) or args.hub_radius < 0:
        parser.error("speeds and hub radius must be nonnegative")

    parameters = BeamParameters(hub_radius=args.hub_radius)
    parameters.validate()
    rows = [
        diagnose_case(
            omega, order, args.n_modes, parameters,
            basis_family=family,
        )
        for family in args.basis_families
        for order in args.orders
        for omega in args.speeds
    ]
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "coupled_spectral_conditioning.csv", rows)
    summary = {
        "model": "coupled axial/in-plane recovered Euler-Bernoulli weak form",
        "basis_families": args.basis_families,
        "orders": args.orders,
        "speeds_rad_s": args.speeds,
        "n_modes": args.n_modes,
        "hub_radius_m": args.hub_radius,
        "by_basis_family": {
            family: {
                "rejected_cases": [
                    {"order": row["spectral_order"], "omega_rad_s": row["omega_rad_s"],
                     "max_scaled_real_part": row["max_scaled_real_part"]}
                    for row in rows
                    if row["basis_family"] == family and row["existing_gate_would_reject"]
                ],
                "max_mass_condition_raw": max(
                    row["mass_condition_raw"] for row in rows
                    if row["basis_family"] == family
                ),
                "max_mass_condition_scaled": max(
                    row["mass_condition_diagonally_scaled"] for row in rows
                    if row["basis_family"] == family
                ),
                "max_normalized_qep_residual": max(
                    row["max_normalized_qep_residual"] for row in rows
                    if row["basis_family"] == family
                ),
                "max_generalized_eigenvalue_condition": max(
                    row["max_generalized_eigenvalue_condition"] for row in rows
                    if row["basis_family"] == family
                ),
                "worst_eigenvalue_condition_case": {
                    "order": max(
                        (row for row in rows if row["basis_family"] == family),
                        key=lambda row: row["max_generalized_eigenvalue_condition"],
                    )["spectral_order"],
                    "omega_rad_s": max(
                        (row for row in rows if row["basis_family"] == family),
                        key=lambda row: row["max_generalized_eigenvalue_condition"],
                    )["omega_rad_s"],
                    "mode": max(
                        (row for row in rows if row["basis_family"] == family),
                        key=lambda row: row["max_generalized_eigenvalue_condition"],
                    )["worst_eigenvalue_condition_mode"],
                },
                "max_stiffness_condition_raw": max(
                    row["stiffness_condition_raw"] for row in rows
                    if row["basis_family"] == family
                ),
                "max_stiffness_condition_scaled": max(
                    row["stiffness_condition_diagonally_scaled"] for row in rows
                    if row["basis_family"] == family
                ),
                "max_quadrature_frequency_change": max(
                    row["max_relative_frequency_change_on_quadrature_doubling"]
                    for row in rows if row["basis_family"] == family
                ),
                "worst_quadrature_case": {
                    "order": max(
                        (row for row in rows if row["basis_family"] == family),
                        key=lambda row: row["max_relative_frequency_change_on_quadrature_doubling"],
                    )["spectral_order"],
                    "omega_rad_s": max(
                        (row for row in rows if row["basis_family"] == family),
                        key=lambda row: row["max_relative_frequency_change_on_quadrature_doubling"],
                    )["omega_rad_s"],
                    "mode": max(
                        (row for row in rows if row["basis_family"] == family),
                        key=lambda row: row["max_relative_frequency_change_on_quadrature_doubling"],
                    )["worst_quadrature_change_mode"],
                },
            }
            for family in args.basis_families
        },
        "interpretation": (
            "Conditioning and eigenpair residual diagnostics only. The real-part "
            "gate is reported, not changed. Numerical rejection is not evidence "
            "of physical instability. The Jacobi basis spans the same polynomial "
            "trial spaces as the Legendre basis but is weighted-orthogonal for "
            "the mass inner products."
        ),
    }
    (args.output / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
