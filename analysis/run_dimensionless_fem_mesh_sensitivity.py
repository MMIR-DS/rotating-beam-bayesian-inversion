"""Dimensionless Hermite-FEM conditioning and cross-mesh modal convergence.

This diagnostic complements run_dimensionless_fem_solver_diagnostics.py:
- estimates mass/stiffness conditioning before and after diagonal equilibration;
- computes left/right generalized-eigenvalue sensitivity indicators;
- tracks the first modes between h-refined meshes using common-grid
  displacement MAC, with Hungarian assignment;
- reports frequency changes branch-by-branch, including mode 3.

No stability, residual, or conjugate-pair acceptance threshold is relaxed.
The common-grid MAC is displacement-only (u,v); Hermite slopes are used
to evaluate v between nodes but are not treated as a separate field.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.linalg import eig
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from reference.rotating_beam_reference import hermite_shape, make_coupled  # noqa: E402
from reference.spectral_galerkin_reference import BeamParameters  # noqa: E402


STRICT_GATE = 1e-8


def dimensionless_fem_matrices(system, parameters):
    """Return dimensional and dimensionless matrices plus the reference scale."""
    M, C, K = system.assemble()
    M, C, K = system.apply_bc(M, C, K)
    scales = np.tile([parameters.L, parameters.L, 1.0], system.n_nodes - 1)
    D = np.diag(scales)
    mass_scale = parameters.rho * parameters.A * parameters.L**3
    omega_ref = np.sqrt(
        parameters.E * parameters.I
        / (parameters.rho * parameters.A * parameters.L**4)
    )
    Mbar = D.T @ M @ D / mass_scale
    Cbar = D.T @ C @ D / (mass_scale * omega_ref)
    Kbar = D.T @ K @ D / (mass_scale * omega_ref**2)
    return (M, C, K), (Mbar, Cbar, Kbar), float(omega_ref)


def _equilibrated_condition(matrix):
    diagonal = np.diag(matrix)
    if np.any(diagonal <= 0):
        return None
    scale = 1.0 / np.sqrt(diagonal)
    balanced = matrix * scale[:, None] * scale[None, :]
    return float(np.linalg.cond(balanced))


def _matrix_conditioning(dim_matrices, bar_matrices):
    output = {}
    for prefix, matrices in (("dimensional", dim_matrices),
                             ("dimensionless", bar_matrices)):
        M, _, K = matrices
        output[f"{prefix}_mass_condition_2norm"] = float(np.linalg.cond(M))
        output[f"{prefix}_mass_condition_diagonally_equilibrated"] = (
            _equilibrated_condition(M)
        )
        output[f"{prefix}_stiffness_condition_2norm"] = float(np.linalg.cond(K))
        output[f"{prefix}_stiffness_condition_diagonally_equilibrated"] = (
            _equilibrated_condition(K)
        )
    return output


def _common_grid_mode_shapes(q_bar, n_elements, n_grid=401):
    """Evaluate dimensionless axial/in-plane displacement on xi in [0,1]."""
    n_nodes = n_elements + 1
    full = np.zeros(3 * n_nodes, dtype=complex)
    full[3:] = q_bar
    nodal = full.reshape(n_nodes, 3)
    h = 1.0 / n_elements
    grid = np.linspace(0.0, 1.0, n_grid)
    u = np.zeros(n_grid, dtype=complex)
    v = np.zeros(n_grid, dtype=complex)

    for k, xi in enumerate(grid):
        element = min(int(xi / h), n_elements - 1)
        local_x = min(max(xi - element * h, 0.0), h)
        r = local_x / h
        left = nodal[element]
        right = nodal[element + 1]
        u[k] = (1.0 - r) * left[0] + r * right[0]
        N, _, _ = hermite_shape(local_x, h)
        local_bending = np.array(
            [left[1], left[2], right[1], right[2]], dtype=complex
        )
        v[k] = N @ local_bending

    return np.vstack([u, v]), grid


def _integrate_trapezoidal(values, grid):
    """Composite trapezoidal integration without NumPy-version-specific APIs."""
    values = np.asarray(values)
    return np.sum(0.5 * (values[..., 1:] + values[..., :-1]) * np.diff(grid), axis=-1)


def _modal_assurance_matrix(previous, current, grid):
    """Complex displacement MAC using a common-grid L2 inner product."""
    n_prev, n_curr = previous.shape[0], current.shape[0]
    mac = np.zeros((n_prev, n_curr), dtype=float)
    for i in range(n_prev):
        for j in range(n_curr):
            cross = _integrate_trapezoidal(
                np.sum(np.conjugate(previous[i]) * current[j], axis=0), grid
            )
            norm_i = _integrate_trapezoidal(
                np.sum(np.abs(previous[i])**2, axis=0), grid
            )
            norm_j = _integrate_trapezoidal(
                np.sum(np.abs(current[j])**2, axis=0), grid
            )
            mac[i, j] = float(
                abs(cross)**2 / max(norm_i * norm_j, np.finfo(float).tiny)
            )
    return np.clip(mac, 0.0, 1.0)


def solve_mesh_case(omega, n_elements, parameters, n_modes=4, n_grid=401):
    """Solve one dimensionless generalized QEP and compute condition indicators."""
    system = make_coupled(
        float(omega), int(n_elements), hub_radius=parameters.hub_radius,
        E=parameters.E, A=parameters.A, I=parameters.I,
        rho=parameters.rho, L=parameters.L,
    )
    dim_matrices, bar_matrices, omega_ref = dimensionless_fem_matrices(
        system, parameters
    )
    M, C, K = bar_matrices
    n = M.shape[0]
    zero = np.zeros((n, n))
    eye = np.eye(n)
    A = np.block([[zero, eye], [-K, -C]])
    B = np.block([[eye, zero], [zero, M]])

    values, left_vectors, right_vectors = eig(A, B, left=True, right=True)
    finite_idx = np.flatnonzero(np.isfinite(values))
    finite = values[finite_idx]
    positive_local = np.flatnonzero(finite.imag > 1e-8)
    positive_local = positive_local[np.argsort(finite[positive_local].imag)]
    if len(positive_local) < n_modes:
        raise ValueError(
            f"mesh {n_elements}: only {len(positive_local)} positive roots"
        )

    scaled_real = np.abs(finite.real) / np.maximum(1.0, np.abs(finite))
    pair_error = max(
        np.min(np.abs(finite - np.conjugate(root))) / max(1.0, abs(root))
        for root in finite
    )
    selected_local = positive_local[:n_modes]
    selected_original = finite_idx[selected_local]
    roots = finite[selected_local]
    q_modes = right_vectors[:n, selected_original].T

    qep_residuals = []
    for root, q in zip(roots, q_modes):
        residual = (root**2 * M + root * C + K) @ q
        denominator = (
            abs(root)**2 * np.linalg.norm(M, "fro")
            + abs(root) * np.linalg.norm(C, "fro")
            + np.linalg.norm(K, "fro")
        ) * np.linalg.norm(q)
        qep_residuals.append(
            float(np.linalg.norm(residual) /
                  max(denominator, np.finfo(float).tiny))
        )

    norm_A = np.linalg.norm(A, "fro")
    norm_B = np.linalg.norm(B, "fro")
    condition_indicators = []
    for root, idx in zip(roots, selected_original):
        x = right_vectors[:, idx]
        y = left_vectors[:, idx]
        denominator = abs(np.vdot(y, B @ x))
        indicator = (
            np.linalg.norm(x) * np.linalg.norm(y)
            * (norm_A + abs(root) * norm_B)
            / max(denominator, np.finfo(float).tiny)
        )
        condition_indicators.append(float(indicator))

    diagnostics = {
        "omega_rad_s": float(omega),
        "omega_dimensionless": float(omega / omega_ref),
        "mesh_elements": int(n_elements),
        "ndof_after_root_clamp": int(n),
        "status": "accepted",
        "max_scaled_real_part": float(np.max(scaled_real)),
        "max_selected_qep_residual": float(max(qep_residuals)),
        "max_conjugate_pair_error": float(pair_error),
        "max_first_modes_eigenvalue_condition_indicator": float(
            max(condition_indicators)
        ),
        "mode_eigenvalue_condition_indicators": condition_indicators,
        **_matrix_conditioning(dim_matrices, bar_matrices),
    }

    failures = []
    if diagnostics["max_scaled_real_part"] > STRICT_GATE:
        failures.append("scaled real-part gate")
    if diagnostics["max_selected_qep_residual"] > STRICT_GATE:
        failures.append("selected QEP residual gate")
    if diagnostics["max_conjugate_pair_error"] > STRICT_GATE:
        failures.append("conjugate-pair gate")
    if failures:
        diagnostics["status"] = "rejected"
        diagnostics["rejection_reasons"] = failures
        return diagnostics, None, None, None

    shapes = []
    grid = None
    for q in q_modes:
        mode, grid = _common_grid_mode_shapes(
            q, n_elements=n_elements, n_grid=n_grid
        )
        shapes.append(mode)
    return diagnostics, roots.imag * omega_ref, np.asarray(shapes), grid


def run_mesh_study(speeds, meshes, parameters, n_modes=4, n_grid=401):
    """Track modes across h-refined meshes using common-grid MAC assignment."""
    condition_rows = []
    track_rows = []
    summaries = []

    for omega in speeds:
        previous_shapes = None
        previous_frequencies = None
        previous_mesh = None
        branch_min_mac = np.ones(n_modes)
        speed_track_rows = []

        for mesh in meshes:
            diagnostics, frequencies, shapes, grid = solve_mesh_case(
                omega, mesh, parameters, n_modes=n_modes, n_grid=n_grid
            )
            condition_rows.append(diagnostics)
            if diagnostics["status"] != "accepted":
                speed_track_rows.append({
                    "omega_rad_s": float(omega),
                    "mesh_elements": int(mesh),
                    "status": "mesh_rejected",
                    "rejection_reasons": diagnostics.get("rejection_reasons", []),
                })
                continue

            if previous_shapes is None:
                assignment = np.arange(n_modes)
                transition_mac = np.ones(n_modes)
                tracked_shapes = shapes
                tracked_frequencies = frequencies
                relative_changes = [None] * n_modes
            else:
                mac = _modal_assurance_matrix(previous_shapes, shapes, grid)
                rr, cc = linear_sum_assignment(1.0 - mac)
                assignment = np.empty(n_modes, dtype=int)
                assignment[rr] = cc
                transition_mac = mac[np.arange(n_modes), assignment]
                tracked_shapes = shapes[assignment]
                tracked_frequencies = frequencies[assignment]
                branch_min_mac = np.minimum(branch_min_mac, transition_mac)
                relative_changes = (
                    np.abs(tracked_frequencies - previous_frequencies)
                    / np.maximum(np.abs(tracked_frequencies), np.finfo(float).tiny)
                ).tolist()

            for mode in range(n_modes):
                row = {
                    "omega_rad_s": float(omega),
                    "mesh_elements": int(mesh),
                    "mode_track": mode + 1,
                    "raw_frequency_order": int(assignment[mode] + 1),
                    "frequency_rad_s": float(tracked_frequencies[mode]),
                    "frequency_dimensionless": float(
                        tracked_frequencies[mode]
                        / np.sqrt(parameters.E * parameters.I
                                  / (parameters.rho * parameters.A * parameters.L**4))
                    ),
                    "transition_mac": float(transition_mac[mode]),
                    "relative_frequency_change_vs_previous_accepted_mesh": (
                        None if relative_changes[mode] is None
                        else float(relative_changes[mode])
                    ),
                    "previous_accepted_mesh_elements": previous_mesh,
                    "status": "tracked",
                }
                track_rows.append(row)
                speed_track_rows.append(row)

            previous_shapes = tracked_shapes
            previous_frequencies = tracked_frequencies
            previous_mesh = int(mesh)

        mode3_last_change = [
            row["relative_frequency_change_vs_previous_accepted_mesh"]
            for row in speed_track_rows
            if row.get("mode_track") == 3
            and row.get("relative_frequency_change_vs_previous_accepted_mesh") is not None
        ]
        mac_values = [
            row["transition_mac"] for row in speed_track_rows
            if row.get("mode_track") is not None
            and row.get("previous_accepted_mesh_elements") is not None
        ]
        summaries.append({
            "omega_rad_s": float(omega),
            "accepted_meshes": [
                row["mesh_elements"] for row in speed_track_rows
                if row.get("status") == "tracked" and row["mode_track"] == 1
            ],
            "minimum_transition_mac": (
                float(min(mac_values)) if mac_values else None
            ),
            "mode3_last_relative_change": (
                float(mode3_last_change[-1]) if mode3_last_change else None
            ),
            "mode3_last_mesh_pair": (
                [speed_track_rows[-1].get("previous_accepted_mesh_elements"),
                 speed_track_rows[-1].get("mesh_elements")]
                if mode3_last_change else None
            ),
        })

    return condition_rows, track_rows, summaries


def _write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=ROOT / "results" / "dimensionless_fem_mesh_sensitivity")
    parser.add_argument("--speeds", type=float, nargs="+",
                        default=[100.0, 250.0, 500.0])
    parser.add_argument("--meshes", type=int, nargs="+",
                        default=[32, 64, 96, 128])
    parser.add_argument("--hub-radius", type=float, default=0.0)
    parser.add_argument("--n-modes", type=int, default=4)
    parser.add_argument("--grid-points", type=int, default=401)
    args = parser.parse_args()

    if args.hub_radius < 0 or args.n_modes < 3 or args.grid_points < 51:
        parser.error("hub radius must be nonnegative, n-modes >=3 and grid-points >=51")
    if any(x < 4 for x in args.meshes) or any(x < 0 for x in args.speeds):
        parser.error("meshes must be >=4 and speeds nonnegative")
    if sorted(set(args.meshes)) != args.meshes:
        parser.error("meshes must be unique and in ascending order")

    parameters = BeamParameters(hub_radius=args.hub_radius)
    parameters.validate()
    args.output.mkdir(parents=True, exist_ok=True)
    conditions, tracks, summaries = run_mesh_study(
        args.speeds, args.meshes, parameters,
        n_modes=args.n_modes, n_grid=args.grid_points
    )
    _write_csv(args.output / "fem_mesh_conditioning.csv", conditions)
    _write_csv(args.output / "fem_mesh_mode_tracks.csv", tracks)
    result = {
        "model": "recovered coupled axial/in-plane Euler-Bernoulli Hermite FEM",
        "formulation": "dimensionless generalized-QEP pencil",
        "strict_acceptance_gate": STRICT_GATE,
        "hub_radius_m": args.hub_radius,
        "speeds_rad_s": args.speeds,
        "meshes": args.meshes,
        "n_modes": args.n_modes,
        "common_grid_points": args.grid_points,
        "conditioning_and_eigenvalue_sensitivity": conditions,
        "mesh_tracking_summaries": summaries,
        "interpretation_limits": [
            "The reported eigenvalue condition indicator uses Frobenius norms for the pencil norm factor; it is an upper-bound-style sensitivity indicator, not a calibrated physical uncertainty.",
            "Common-grid MAC compares dimensionless axial and in-plane displacement fields; it uses Hermite interpolation but does not separately compare rotation/slope fields.",
            "Mode track labels are numerical continuations from the coarsest mesh at each speed and should not be conflated with a global physical branch label across all speeds.",
            "The material, section and hub-radius defaults are illustrative; no experimental validation is available.",
        ],
    }
    (args.output / "summary.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    print(json.dumps({
        "output": str((args.output / "summary.json").resolve()),
        "mesh_cases": len(conditions),
        "accepted_cases": sum(r["status"] == "accepted" for r in conditions),
        "rejected_cases": sum(r["status"] != "accepted" for r in conditions),
        "minimum_transition_mac": min(
            (r["minimum_transition_mac"] for r in summaries
             if r["minimum_transition_mac"] is not None),
            default=None,
        ),
        "mode3_last_relative_changes": [
            {"omega_rad_s": r["omega_rad_s"],
             "mesh_pair": r["mode3_last_mesh_pair"],
             "relative_change": r["mode3_last_relative_change"]}
            for r in summaries
        ],
    }, indent=2))


if __name__ == "__main__":
    main()
