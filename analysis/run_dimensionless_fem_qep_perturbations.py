"""Calibrate FEM generalized-QEP sensitivity indicators with structured perturbations.

The study perturbs dimensionless M and K symmetrically and C skew-symmetrically,
then compares first-order left/right generalized-eigenvalue predictions with
roots from independently re-solved perturbed pencils. Mode identity is matched
using common-grid displacement MAC.

Perturbation directions are deterministic numerical stress tests, not a
probabilistic or physical uncertainty model. Strict gates are unchanged.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.linalg import cholesky, eig
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from analysis.run_dimensionless_fem_mesh_sensitivity import (  # noqa: E402
    _common_grid_mode_shapes,
    _modal_assurance_matrix,
    dimensionless_fem_matrices,
)
from reference.rotating_beam_reference import make_coupled  # noqa: E402
from reference.spectral_galerkin_reference import BeamParameters  # noqa: E402


STRICT_GATE = 1e-8


def _energy_metric_symmetric(matrix, rng):
    """Return dX=L Z L.T with unit norm in the X-energy metric.

    If X=L L.T and ||Z||_2=1, then
    ||L^{-1} dX L^{-T}||_2 = 1. For epsilon<1, X+epsilon*dX
    remains positive definite. This avoids perturbing the weakest stiffness
    directions by an uncontrolled amount merely because the Frobenius norm
    of X is dominated by its largest modes.
    """
    L = cholesky(matrix, lower=True, check_finite=True)
    raw = rng.standard_normal(matrix.shape)
    Z = 0.5 * (raw + raw.T)
    Z /= max(np.linalg.norm(Z, 2), np.finfo(float).tiny)
    return L @ Z @ L.T


def _normalised_skew(rng, shape, target_norm):
    raw = rng.standard_normal(shape)
    raw = raw - raw.T
    return raw * (
        target_norm / max(np.linalg.norm(raw, "fro"), np.finfo(float).tiny)
    )


def structured_directions(M, C, K, seed):
    """Create deterministic symmetric/symmetric/skew perturbation directions."""
    rng = np.random.default_rng(int(seed))
    dM = _energy_metric_symmetric(M, rng)
    dK = _energy_metric_symmetric(K, rng)
    dC = _normalised_skew(rng, C.shape, np.linalg.norm(C, "fro"))
    return dM, dC, dK


def _pencil(M, C, K):
    n = M.shape[0]
    zero = np.zeros((n, n))
    eye = np.eye(n)
    A = np.block([[zero, eye], [-K, -C]])
    B = np.block([[eye, zero], [zero, M]])
    return A, B


def _solve_pencil(M, C, K, n_modes):
    """Return quality-gated QEP roots, left/right vectors and diagnostics."""
    A, B = _pencil(M, C, K)
    values, left_vectors, right_vectors = eig(A, B, left=True, right=True)
    finite_idx = np.flatnonzero(np.isfinite(values))
    finite = values[finite_idx]
    scaled_real = np.abs(finite.real) / np.maximum(1.0, np.abs(finite))
    pair_error = max(
        np.min(np.abs(finite - np.conjugate(root))) / max(1.0, abs(root))
        for root in finite
    )
    positive_local = np.flatnonzero(finite.imag > 1e-8)
    positive_local = positive_local[np.argsort(finite[positive_local].imag)]
    if len(positive_local) < n_modes:
        raise ValueError("insufficient positive-frequency generalized-QEP roots")
    selected_local = positive_local[:n_modes]
    selected_original = finite_idx[selected_local]
    roots = finite[selected_local]
    q_modes = right_vectors[:M.shape[0], selected_original].T

    residuals = []
    for root, q in zip(roots, q_modes):
        residual = (root**2 * M + root * C + K) @ q
        denominator = (
            abs(root)**2 * np.linalg.norm(M, "fro")
            + abs(root) * np.linalg.norm(C, "fro")
            + np.linalg.norm(K, "fro")
        ) * np.linalg.norm(q)
        residuals.append(
            float(np.linalg.norm(residual) /
                  max(denominator, np.finfo(float).tiny))
        )
    selected_scaled_real = np.abs(roots.real) / np.maximum(1.0, np.abs(roots))
    worst_idx = int(np.argmax(scaled_real))
    rejection_reasons = []
    if np.max(scaled_real) > STRICT_GATE:
        rejection_reasons.append("full-spectrum real-part gate")
    if max(residuals) > STRICT_GATE:
        rejection_reasons.append("selected QEP residual gate")
    if pair_error > STRICT_GATE:
        rejection_reasons.append("full-spectrum conjugate-pair gate")
    diagnostics = {
        "max_scaled_real_part": float(np.max(scaled_real)),
        "worst_real_root_real_part": float(finite[worst_idx].real),
        "worst_real_root_imag_part": float(finite[worst_idx].imag),
        "max_selected_scaled_real_part": float(np.max(selected_scaled_real)),
        "selected_modes_real_part_gate_pass": bool(np.max(selected_scaled_real) <= STRICT_GATE),
        "max_selected_qep_residual": float(max(residuals)),
        "max_conjugate_pair_error": float(pair_error),
        "accepted": not rejection_reasons,
        "rejection_reasons": rejection_reasons,
    }
    return {
        "A": A,
        "B": B,
        "values": roots,
        "left_vectors": left_vectors[:, selected_original].T,
        "right_vectors": right_vectors[:, selected_original].T,
        "q_modes": q_modes,
        "diagnostics": diagnostics,
    }


def run_case(omega, n_elements, epsilons, parameters, n_modes=4,
             n_grid=401, seed=20261209):
    """Compare left/right first-order predictions with re-solved root shifts."""
    system = make_coupled(
        float(omega), int(n_elements), hub_radius=parameters.hub_radius,
        E=parameters.E, A=parameters.A, I=parameters.I,
        rho=parameters.rho, L=parameters.L,
    )
    _, matrices, omega_ref = dimensionless_fem_matrices(system, parameters)
    M, C, K = matrices
    baseline = _solve_pencil(M, C, K, n_modes)
    baseline_diag = baseline["diagnostics"]
    if not baseline_diag["accepted"]:
        raise ValueError(
            f"baseline QEP rejected at omega={omega}, ne={n_elements}: "
            f"{baseline_diag['rejection_reasons']} "
            f"(max scaled real={baseline_diag['max_scaled_real_part']:.3e})"
        )
    baseline_shapes = []
    for q in baseline["q_modes"]:
        shape, grid = _common_grid_mode_shapes(
            q, n_elements=n_elements, n_grid=n_grid
        )
        baseline_shapes.append(shape)
    baseline_shapes = np.asarray(baseline_shapes)

    dM, dC, dK = structured_directions(
        M, C, K, seed=seed + int(round(omega)) + 10 * int(n_elements)
    )
    zero = np.zeros_like(M)
    dA = np.block([[zero, zero], [-dK, -dC]])
    dB = np.block([[zero, zero], [zero, dM]])

    norm_A = np.linalg.norm(baseline["A"], "fro")
    norm_B = np.linalg.norm(baseline["B"], "fro")
    rows = []
    for epsilon in epsilons:
        M_perturbed = M + epsilon * dM
        C_perturbed = C + epsilon * dC
        K_perturbed = K + epsilon * dK
        # The energy-metric normalization guarantees SPD M/K for epsilon<1;
        # assert this explicitly before the generalized eigensolve.
        np.linalg.cholesky(M_perturbed)
        np.linalg.cholesky(K_perturbed)
        perturbed = _solve_pencil(
            M_perturbed, C_perturbed, K_perturbed, n_modes
        )
        perturbed_shapes = []
        for q in perturbed["q_modes"]:
            shape, _ = _common_grid_mode_shapes(
                q, n_elements=n_elements, n_grid=n_grid
            )
            perturbed_shapes.append(shape)
        perturbed_shapes = np.asarray(perturbed_shapes)

        mac = _modal_assurance_matrix(
            baseline_shapes, perturbed_shapes, grid
        )
        rr, cc = linear_sum_assignment(1.0 - mac)
        assignment = np.empty(n_modes, dtype=int)
        assignment[rr] = cc
        for mode in range(n_modes):
            lam = baseline["values"][mode]
            x = baseline["right_vectors"][mode]
            y = baseline["left_vectors"][mode]
            denominator = np.vdot(y, baseline["B"] @ x)
            derivative = np.vdot(
                y, (dA - lam * dB) @ x
            ) / denominator
            predicted_shift = epsilon * derivative
            matched = assignment[mode]
            actual_shift = perturbed["values"][matched] - lam
            condition_indicator = (
                np.linalg.norm(x) * np.linalg.norm(y)
                * (norm_A + abs(lam) * norm_B)
                / max(abs(denominator), np.finfo(float).tiny)
            )
            rows.append({
                "omega_rad_s": float(omega),
                "omega_dimensionless": float(omega / omega_ref),
                "mesh_elements": int(n_elements),
                "mode_track": mode + 1,
                "raw_perturbed_frequency_order": int(matched + 1),
                "seed": int(seed + int(round(omega)) + 10 * int(n_elements)),
                "epsilon": float(epsilon),
                "matrix_perturbation_norm_relative_M": float(
                    np.linalg.norm(epsilon * dM, "fro") / np.linalg.norm(M, "fro")
                ),
                "matrix_perturbation_norm_relative_C": float(
                    np.linalg.norm(epsilon * dC, "fro")
                    / max(np.linalg.norm(C, "fro"), np.finfo(float).tiny)
                ),
                "matrix_perturbation_norm_relative_K": float(
                    np.linalg.norm(epsilon * dK, "fro") / np.linalg.norm(K, "fro")
                ),
                "mass_energy_metric_perturbation_norm_2": float(epsilon),
                "stiffness_energy_metric_perturbation_norm_2": float(epsilon),
                "baseline_frequency_rad_s": float(lam.imag * omega_ref),
                "actual_frequency_shift_rad_s": float(actual_shift.imag * omega_ref),
                "predicted_first_order_frequency_shift_rad_s": float(
                    predicted_shift.imag * omega_ref
                ),
                "relative_actual_eigenvalue_shift": float(
                    abs(actual_shift) / max(abs(lam), np.finfo(float).tiny)
                ),
                "relative_predicted_eigenvalue_shift": float(
                    abs(predicted_shift) / max(abs(lam), np.finfo(float).tiny)
                ),
                "relative_first_order_prediction_error": float(
                    abs(actual_shift - predicted_shift)
                    / max(abs(actual_shift), np.finfo(float).tiny)
                ),
                "common_grid_transition_mac": float(
                    mac[mode, matched]
                ),
                "baseline_eigenvalue_sensitivity_indicator": float(
                    condition_indicator
                ),
                "perturbed_max_scaled_real_part": perturbed["diagnostics"][
                    "max_scaled_real_part"
                ],
                "perturbed_worst_real_root_real_part": perturbed["diagnostics"][
                    "worst_real_root_real_part"
                ],
                "perturbed_worst_real_root_imag_part": perturbed["diagnostics"][
                    "worst_real_root_imag_part"
                ],
                "perturbed_max_selected_scaled_real_part": perturbed["diagnostics"][
                    "max_selected_scaled_real_part"
                ],
                "perturbed_selected_modes_real_part_gate_pass": perturbed["diagnostics"][
                    "selected_modes_real_part_gate_pass"
                ],
                "perturbed_max_selected_qep_residual": perturbed["diagnostics"][
                    "max_selected_qep_residual"
                ],
                "perturbed_max_conjugate_pair_error": perturbed["diagnostics"][
                    "max_conjugate_pair_error"
                ],
                "status": (
                    "accepted" if perturbed["diagnostics"]["accepted"]
                    else "rejected_global_gate"
                ),
                "rejection_reasons": "; ".join(
                    perturbed["diagnostics"]["rejection_reasons"]
                ),
            })
    return rows, baseline_diag


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=ROOT / "results" / "dimensionless_fem_qep_perturbations")
    parser.add_argument("--speeds", type=float, nargs="+",
                        default=[100.0, 500.0])
    parser.add_argument("--meshes", type=int, nargs="+", default=[64, 128])
    parser.add_argument("--epsilons", type=float, nargs="+",
                        default=[1e-10, 1e-8, 1e-6])
    parser.add_argument("--n-modes", type=int, default=4)
    parser.add_argument("--grid-points", type=int, default=401)
    parser.add_argument("--seed", type=int, default=20261209)
    args = parser.parse_args()

    if args.n_modes < 3 or args.grid_points < 51:
        parser.error("n-modes must be >=3 and grid-points >=51")
    if any(x < 4 for x in args.meshes) or any(x < 0 for x in args.speeds):
        parser.error("meshes must be >=4 and speeds nonnegative")
    if any(x <= 0 or x >= 1e-2 for x in args.epsilons):
        parser.error("epsilons must be positive and below 1e-2")
    if sorted(set(args.meshes)) != args.meshes:
        parser.error("meshes must be unique and in ascending order")

    parameters = BeamParameters()
    parameters.validate()
    all_rows = []
    baseline_rows = []
    for omega in args.speeds:
        for mesh in args.meshes:
            rows, diagnostics = run_case(
                omega, mesh, args.epsilons, parameters,
                n_modes=args.n_modes, n_grid=args.grid_points, seed=args.seed
            )
            all_rows.extend(rows)
            baseline_rows.append({
                "omega_rad_s": float(omega),
                "mesh_elements": int(mesh),
                **diagnostics,
            })

    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "fem_qep_perturbations.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(all_rows[0]))
        writer.writeheader()
        writer.writerows(all_rows)

    summary = {
        "model": "dimensionless recovered coupled Euler-Bernoulli Hermite FEM",
        "perturbation_type": (
            "Deterministic matrix perturbations preserving symmetric M/K "
            "and skew-symmetric C; M/K perturbations have unit relative "
            "energy-metric operator norm before epsilon scaling; not physical uncertainty."
        ),
        "strict_gate": STRICT_GATE,
        "speeds_rad_s": args.speeds,
        "meshes": args.meshes,
        "epsilons": args.epsilons,
        "seed": args.seed,
        "n_modes": args.n_modes,
        "baseline_pencil_checks": baseline_rows,
        "perturbation_rows": all_rows,
        "interpretation_limits": [
            "The same deterministic perturbation direction is scaled by epsilon; M/K directions are normalized in their own SPD energy metrics so M and K remain positive definite for epsilon<1. This is a local numerical stress test, not a statistical ensemble.",
            "First-order predictions use the generalized left/right eigenvectors of the baseline pencil.",
            "Perturbed roots are matched back to baseline branches using common-grid displacement MAC.",
            "The comparison is meaningful only while strict real-part, QEP-residual and conjugate-pair gates pass.",
            "No experimental data or calibrated physical uncertainty model is used.",
        ],
    }
    (args.output / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    mode3 = [r for r in all_rows if r["mode_track"] == 3]
    accepted_rows = [r for r in all_rows if r["status"] == "accepted"]
    rejected_rows = [r for r in all_rows if r["status"] != "accepted"]
    print(json.dumps({
        "output": str((args.output / "summary.json").resolve()),
        "cases": len(all_rows),
        "accepted_cases": len(accepted_rows),
        "rejected_cases": len(rejected_rows),
        "mode3_rows": len(mode3),
        "max_mode3_prediction_error_accepted_only": max(
            (r["relative_first_order_prediction_error"] for r in mode3
             if r["status"] == "accepted"),
            default=None,
        ),
        "min_mode3_mac": min(
            (r["common_grid_transition_mac"] for r in mode3),
            default=None,
        ),
        "max_perturbed_scaled_real_part": max(
            r["perturbed_max_scaled_real_part"] for r in all_rows
        ),
        "rejected_epsilon_cases": [
            {k: r[k] for k in ("omega_rad_s", "mesh_elements", "mode_track",
                               "epsilon", "perturbed_max_scaled_real_part",
                               "perturbed_worst_real_root_real_part",
                               "perturbed_worst_real_root_imag_part",
                               "perturbed_max_selected_scaled_real_part",
                               "perturbed_selected_modes_real_part_gate_pass",
                               "rejection_reasons")}
            for r in all_rows if r["status"] != "accepted"
        ],
    }, indent=2))


if __name__ == "__main__":
    main()
