"""Compare generalized and mass-whitened FEM QEP linearizations.

The mass-whitened transform uses M = L L.T and q = L^{-T} y, giving
y_ddot + Cbar y_dot + Kbar y = 0 with Mbar = I. The experiment compares
full-spectrum gates and selected modes against the existing generalized-QEP
pencil for identical baseline and structure-preserving perturbation matrices.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.linalg import cholesky, eig, solve_triangular
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from analysis.run_dimensionless_fem_mesh_sensitivity import (  # noqa: E402
    _common_grid_mode_shapes,
    _modal_assurance_matrix,
    dimensionless_fem_matrices,
)
from analysis.run_dimensionless_fem_qep_perturbations import (  # noqa: E402
    STRICT_GATE,
    _solve_pencil,
    structured_directions,
)
from reference.rotating_beam_reference import make_coupled  # noqa: E402
from reference.spectral_galerkin_reference import BeamParameters  # noqa: E402


def mass_whitened_matrices(M, C, K):
    """Return L and mass-whitened C/K for M = L L.T."""
    L = cholesky(M, lower=True, check_finite=True)
    C_bar = solve_triangular(L, C, lower=True, check_finite=True)
    C_bar = solve_triangular(L, C_bar.T, lower=True, check_finite=True).T
    K_bar = solve_triangular(L, K, lower=True, check_finite=True)
    K_bar = solve_triangular(L, K_bar.T, lower=True, check_finite=True).T
    return L, C_bar, K_bar


def _solve_mass_whitened(M, C, K, n_modes):
    """Solve the mass-whitened standard state-space eigenproblem."""
    L, C_bar, K_bar = mass_whitened_matrices(M, C, K)
    n = M.shape[0]
    zero = np.zeros((n, n))
    eye = np.eye(n)
    A = np.block([[zero, eye], [-K_bar, -C_bar]])
    values, _, vectors = eig(A, left=True, right=True)
    finite_indices = np.flatnonzero(np.isfinite(values))
    finite = values[finite_indices]
    scaled_real = np.abs(finite.real) / np.maximum(1.0, np.abs(finite))
    conjugate_error = max(
        np.min(np.abs(finite - np.conjugate(root))) / max(1.0, abs(root))
        for root in finite
    )
    axis_error = max(
        np.min(np.abs(finite + root)) / max(1.0, abs(root))
        for root in finite
    )
    positive = np.flatnonzero(finite.imag > 1e-8)
    positive = positive[np.argsort(finite[positive].imag)]
    if len(positive) < n_modes:
        raise ValueError("insufficient positive-frequency mass-whitened roots")
    selected_original = finite_indices[positive[:n_modes]]
    roots = values[selected_original]
    y_modes = vectors[:n, selected_original].T
    q_modes = solve_triangular(
        L.T, y_modes.T, lower=False, check_finite=True
    ).T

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
    C_skew_residual = np.linalg.norm(C_bar + C_bar.T, "fro") / max(
        np.linalg.norm(C_bar, "fro"), np.finfo(float).tiny
    )
    K_sym_residual = np.linalg.norm(K_bar - K_bar.T, "fro") / max(
        np.linalg.norm(K_bar, "fro"), np.finfo(float).tiny
    )
    reasons = []
    if np.max(scaled_real) > STRICT_GATE:
        reasons.append("full-spectrum real-part gate")
    if max(residuals) > STRICT_GATE:
        reasons.append("selected QEP residual gate")
    if conjugate_error > STRICT_GATE:
        reasons.append("full-spectrum conjugate-pair gate")
    if axis_error > STRICT_GATE:
        reasons.append("full-spectrum positive/negative root symmetry gate")
    if C_skew_residual > STRICT_GATE:
        reasons.append("mass-whitened gyroscopic skew-symmetry check")
    if K_sym_residual > STRICT_GATE:
        reasons.append("mass-whitened stiffness symmetry check")
    diagnostics = {
        "max_scaled_real_part": float(np.max(scaled_real)),
        "max_selected_qep_residual": float(max(residuals)),
        "max_conjugate_pair_error": float(conjugate_error),
        "max_plus_minus_symmetry_error": float(axis_error),
        "Cwhitened_skew_symmetry_residual": float(C_skew_residual),
        "Kwhitened_symmetry_residual": float(K_sym_residual),
        "accepted": not reasons,
        "rejection_reasons": reasons,
    }
    return {"values": roots, "q_modes": q_modes, "diagnostics": diagnostics}


def _shape_array(q_modes, n_elements, n_grid):
    shapes = []
    grid = None
    for q in q_modes:
        shape, grid = _common_grid_mode_shapes(
            q, n_elements=n_elements, n_grid=n_grid
        )
        shapes.append(shape)
    return np.asarray(shapes), grid


def run_case(omega, n_elements, epsilons, parameters, n_modes=4,
             n_grid=401, seed=20261209):
    system = make_coupled(
        float(omega), int(n_elements), hub_radius=parameters.hub_radius,
        E=parameters.E, A=parameters.A, I=parameters.I,
        rho=parameters.rho, L=parameters.L,
    )
    _, matrices, omega_ref = dimensionless_fem_matrices(system, parameters)
    M, C, K = matrices
    direction_seed = seed + int(round(omega)) + 10 * int(n_elements)
    dM, dC, dK = structured_directions(M, C, K, seed=direction_seed)

    rows = []
    case_summaries = []
    perturbation_levels = [("baseline", 0.0)] + [
        ("perturbed", float(epsilon)) for epsilon in epsilons
    ]
    for case_type, epsilon in perturbation_levels:
        Mp = M + epsilon * dM
        Cp = C + epsilon * dC
        Kp = K + epsilon * dK
        np.linalg.cholesky(Mp)
        np.linalg.cholesky(Kp)

        generalized = _solve_pencil(Mp, Cp, Kp, n_modes)
        whitened = _solve_mass_whitened(Mp, Cp, Kp, n_modes)
        generalized_shapes, grid = _shape_array(
            generalized["q_modes"], n_elements, n_grid
        )
        whitened_shapes, _ = _shape_array(
            whitened["q_modes"], n_elements, n_grid
        )
        mac = _modal_assurance_matrix(
            generalized_shapes, whitened_shapes, grid
        )
        rr, cc = linear_sum_assignment(1.0 - mac)
        assignment = np.empty(n_modes, dtype=int)
        assignment[rr] = cc

        relative_frequency_differences = []
        for mode in range(n_modes):
            matched = int(assignment[mode])
            g_root = generalized["values"][mode]
            w_root = whitened["values"][matched]
            rel_diff = float(
                abs(g_root.imag - w_root.imag)
                / max(abs(g_root.imag), abs(w_root.imag),
                      np.finfo(float).tiny)
            )
            relative_frequency_differences.append(rel_diff)
            rows.append({
                "omega_rad_s": float(omega),
                "omega_dimensionless": float(omega / omega_ref),
                "mesh_elements": int(n_elements),
                "case_type": case_type,
                "epsilon": epsilon,
                "mode_track": mode + 1,
                "mass_whitened_mode_index": matched + 1,
                "generalized_frequency_rad_s": float(g_root.imag * omega_ref),
                "mass_whitened_frequency_rad_s": float(w_root.imag * omega_ref),
                "relative_frequency_difference": rel_diff,
                "cross_solver_displacement_mac": float(mac[mode, matched]),
                "generalized_accepted": bool(
                    generalized["diagnostics"]["accepted"]
                ),
                "mass_whitened_accepted": bool(
                    whitened["diagnostics"]["accepted"]
                ),
                "generalized_max_scaled_real_part": generalized[
                    "diagnostics"]["max_scaled_real_part"
                ],
                "mass_whitened_max_scaled_real_part": whitened[
                    "diagnostics"]["max_scaled_real_part"
                ],
                "generalized_max_qep_residual": generalized[
                    "diagnostics"]["max_selected_qep_residual"
                ],
                "mass_whitened_max_qep_residual": whitened[
                    "diagnostics"]["max_selected_qep_residual"
                ],
                "mass_whitened_plus_minus_symmetry_error": whitened[
                    "diagnostics"]["max_plus_minus_symmetry_error"
                ],
                "generalized_rejection_reasons": "; ".join(
                    generalized["diagnostics"]["rejection_reasons"]
                ),
                "mass_whitened_rejection_reasons": "; ".join(
                    whitened["diagnostics"]["rejection_reasons"]
                ),
            })
        case_summaries.append({
            "omega_rad_s": float(omega),
            "mesh_elements": int(n_elements),
            "case_type": case_type,
            "epsilon": epsilon,
            "generalized_diagnostics": generalized["diagnostics"],
            "mass_whitened_diagnostics": whitened["diagnostics"],
            "max_relative_selected_frequency_difference": max(
                relative_frequency_differences
            ),
            "min_cross_solver_displacement_mac": float(np.min(mac)),
        })
    return rows, case_summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path,
        default=ROOT / "results" / "mass_whitened_fem_qep",
    )
    parser.add_argument("--speeds", type=float, nargs="+", default=[100.0, 500.0])
    parser.add_argument("--meshes", type=int, nargs="+", default=[64, 128])
    parser.add_argument("--epsilons", type=float, nargs="+",
                        default=[1e-10, 1e-8, 1e-6])
    parser.add_argument("--n-modes", type=int, default=4)
    parser.add_argument("--grid-points", type=int, default=401)
    parser.add_argument("--seed", type=int, default=20261209)
    args = parser.parse_args()

    if args.n_modes < 1 or args.grid_points < 51:
        parser.error("n-modes must be >=1 and grid-points >=51")
    if any(x < 4 for x in args.meshes) or any(x < 0 for x in args.speeds):
        parser.error("meshes must be >=4 and speeds nonnegative")
    if any(x <= 0 or x >= 1e-2 for x in args.epsilons):
        parser.error("epsilons must be positive and below 1e-2")
    if sorted(set(args.meshes)) != args.meshes:
        parser.error("meshes must be unique and in ascending order")

    parameters = BeamParameters()
    parameters.validate()
    all_rows, all_cases = [], []
    for omega in args.speeds:
        for mesh in args.meshes:
            rows, cases = run_case(
                omega, mesh, args.epsilons, parameters,
                n_modes=args.n_modes, n_grid=args.grid_points, seed=args.seed,
            )
            all_rows.extend(rows)
            all_cases.extend(cases)

    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "mass_whitened_comparison.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(all_rows[0]))
        writer.writeheader()
        writer.writerows(all_rows)

    summary = {
        "model": "dimensionless recovered coupled Euler-Bernoulli Hermite FEM",
        "method": "Cholesky mass whitening followed by standard first-order eigensolve",
        "strict_gate": STRICT_GATE,
        "speeds_rad_s": args.speeds,
        "meshes": args.meshes,
        "epsilons": args.epsilons,
        "n_modes": args.n_modes,
        "cases": all_cases,
        "interpretation_limits": [
            "Mass whitening is a coordinate transformation, not a new physical model.",
            "The standard eigensolve is not claimed to be a structure-preserving Hamiltonian eigensolver.",
            "The same M/C/K perturbation matrices are used in both formulations.",
            "All full-spectrum and selected-residual gates remain unchanged.",
            "No experimental data or physical uncertainty distribution is used.",
        ],
    }
    (args.output / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    for label, predicate in [
        ("generalized", lambda c: c["generalized_diagnostics"]["accepted"]),
        ("mass_whitened", lambda c: c["mass_whitened_diagnostics"]["accepted"]),
    ]:
        accepted = sum(predicate(c) for c in all_cases)
        print(f"{label}_accepted_cases={accepted}/{len(all_cases)}")
    print(f"comparison_rows={len(all_rows)}")
    print(f"output={(args.output / 'summary.json').resolve()}")


if __name__ == "__main__":
    main()
