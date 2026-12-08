"""Coarse-mesh inverse-bias study using mass-whitened FEM and spectral checks."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from analysis.run_dimensionless_fem_mesh_sensitivity import (
    _common_grid_mode_shapes, _modal_assurance_matrix, dimensionless_fem_matrices,
)
from analysis.run_mass_whitened_fem_qep_comparison import _solve_mass_whitened
from reference.identifiability import (
    DimensionlessParameterization, equal_count_speed_designs,
    finite_difference_jacobian,
)
from reference.mesh_bias import (
    linearized_parameter_bias, richardson_extrapolate, richardson_sequence,
)
from reference.rotating_beam_reference import make_coupled
from reference.spectral_galerkin_reference import SpectralGalerkinRotatingBeam


def _mass_whitened_mesh_case(omega, n_elements, beam, n_modes, n_grid):
    system = make_coupled(
        float(omega), int(n_elements), hub_radius=beam.hub_radius,
        E=beam.E, A=beam.A, I=beam.I, rho=beam.rho, L=beam.L,
    )
    _, matrices, omega_ref = dimensionless_fem_matrices(system, beam)
    M, C, K = matrices
    solution = _solve_mass_whitened(M, C, K, n_modes)
    diagnostics = solution["diagnostics"]
    if not diagnostics["accepted"]:
        raise RuntimeError(
            f"Mass-whitened FEM rejected at Omega={omega}, N={n_elements}: "
            f"{diagnostics['rejection_reasons']}; "
            f"scaled_real={diagnostics['max_scaled_real_part']:.3e}; "
            f"residual={diagnostics['max_selected_qep_residual']:.3e}"
        )
    shapes, grid = [], None
    for q in solution["q_modes"]:
        shape, grid = _common_grid_mode_shapes(q, n_elements, n_grid)
        shapes.append(shape)
    return {
        "frequencies": np.asarray(solution["values"].imag * omega_ref),
        "shapes": np.asarray(shapes), "grid": grid,
        "diagnostics": diagnostics,
    }


def _spectral_case(omega, beam, order, n_modes, n_grid):
    spectral = SpectralGalerkinRotatingBeam(
        omega=float(omega), order=order, parameters=beam
    )
    roots, _ = spectral.coupled_eigenpairs(n_modes=n_modes, mass_normalize=True)
    frequencies = np.asarray(roots.imag, dtype=float)
    shapes = np.transpose(spectral.coupled_mode_shapes(
        np.linspace(0.0, beam.L, n_grid), n_modes=n_modes,
        mass_normalize=True,
    ), (2, 1, 0))
    return frequencies, shapes


def _match_spectral(fem, spectral_shapes, n_modes):
    mac = _modal_assurance_matrix(spectral_shapes, fem["shapes"], fem["grid"])
    rr, cc = linear_sum_assignment(1.0 - mac)
    assignment = np.empty(n_modes, dtype=int)
    assignment[rr] = cc
    return {
        "frequencies": fem["frequencies"][assignment],
        "shapes": fem["shapes"][assignment],
        "mac": mac[np.arange(n_modes), assignment],
        "diagnostics": fem["diagnostics"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="results/coarse_mesh_parameter_bias")
    parser.add_argument("--order", type=int, default=16)
    parser.add_argument("--modes", type=int, default=4)
    parser.add_argument("--meshes", type=int, nargs="+", default=[8, 16, 32, 64])
    parser.add_argument("--grid-points", type=int, default=401)
    parser.add_argument("--richardson-order", type=float, default=2.0)
    args = parser.parse_args()
    if args.modes < 3 or args.meshes != sorted(set(args.meshes)) or len(args.meshes) < 3:
        parser.error("modes >=3 and at least three unique ascending meshes are required")
    if args.meshes != [8, 16, 32, 64]:
        parser.error("this approved diagnostic uses meshes 8, 16, 32 and 64")

    designs = equal_count_speed_designs()
    union_speeds = sorted({round(float(s), 12) for values in designs.values() for s in values})
    speed_index = {s: i for i, s in enumerate(union_speeds)}
    noise_scenarios = (1e-4, 1e-3, 1e-2)
    mesh_rows, bias_rows, bias_summaries = [], [], []

    for alpha in (31.6, 70.0):
        for hub_ratio in (0.05, 0.1, 0.25):
            theta = np.array([0.0, hub_ratio, alpha])
            parameterization = DimensionlessParameterization.from_vector(theta)
            parameterization.validate()
            beam = parameterization.beam_parameters()
            spectral_f, spectral_j = finite_difference_jacobian(
                theta, union_speeds, subsystem="coupled",
                order=args.order, n_modes=args.modes,
            )
            spectral_f = spectral_f.reshape(len(union_speeds), args.modes)
            spectral_j = spectral_j.reshape(len(union_speeds), args.modes, 3)
            by_speed = {}

            for ratio in union_speeds:
                omega = float(ratio * parameterization.omega_b)
                ref_f, ref_shapes = _spectral_case(
                    omega, beam, args.order, args.modes, args.grid_points
                )
                records = []
                for mesh in args.meshes:
                    fem = _mass_whitened_mesh_case(
                        omega, mesh, beam, args.modes, args.grid_points
                    )
                    matched = _match_spectral(fem, ref_shapes, args.modes)
                    records.append({
                        "mesh": mesh, "frequencies": matched["frequencies"],
                        "mac": matched["mac"], "diagnostics": matched["diagnostics"],
                    })

                sequence = np.asarray([r["frequencies"] for r in records])
                observed = richardson_sequence(args.meshes, sequence)
                ref_p2, _ = richardson_extrapolate(
                    sequence[-2], sequence[-1], args.meshes[-2], args.meshes[-1],
                    order=args.richardson_order,
                )
                by_speed[ratio] = {
                    "records": records, "richardson": ref_p2,
                    "observed_order": observed["observed_order"],
                    "observed_r2": observed["fit_r_squared"],
                    "monotone": observed["monotone_increments"],
                    "spectral": ref_f,
                    "spectral_richardson_relative": (ref_f - ref_p2) / ref_p2,
                }
                for mi, record in enumerate(records):
                    for mode in range(args.modes):
                        mesh_rows.append({
                            "alpha": alpha, "hub_radius_ratio": hub_ratio,
                            "omega_bar": ratio, "mesh_elements": record["mesh"],
                            "mode": mode + 1,
                            "frequency_mass_whitened": float(record["frequencies"][mode]),
                            "richardson_reference_p2_32_64": float(ref_p2[mode]),
                            "spectral_order16_frequency": float(ref_f[mode]),
                            "relative_error_vs_richardson": float(
                                (record["frequencies"][mode] - ref_p2[mode]) / ref_p2[mode]
                            ),
                            "relative_difference_spectral_vs_richardson": float(
                                (ref_f[mode] - ref_p2[mode]) / ref_p2[mode]
                            ),
                            "observed_order_fit": float(observed["observed_order"][mode]),
                            "observed_order_fit_r2": float(observed["fit_r_squared"][mode]),
                            "monotone_mesh_increments": bool(
                                observed["monotone_increments"][mode]
                            ),
                            "spectral_to_fem_mac": float(record["mac"][mode]),
                            "max_scaled_real_part": record["diagnostics"]["max_scaled_real_part"],
                            "max_selected_qep_residual": record["diagnostics"]["max_selected_qep_residual"],
                        })

            scales = np.array([0.01, 0.01, 0.01 * alpha])
            for maximum, design_speeds in designs.items():
                indices = [speed_index[round(float(s), 12)] for s in design_speeds]
                f_ref = np.asarray([by_speed[s]["richardson"] for s in design_speeds]).reshape(-1)
                J = spectral_j[indices].reshape(-1, 3)
                for mesh_index, mesh in enumerate(args.meshes):
                    f_mesh = np.asarray([
                        by_speed[s]["records"][mesh_index]["frequencies"]
                        for s in design_speeds
                    ]).reshape(-1)
                    delta_f = f_ref - f_mesh
                    bias = linearized_parameter_bias(f_ref, J, delta_f, scales)
                    relative_J = (J / f_ref[:, None]) * scales[None, :]
                    fitted_relative_residual = relative_J @ bias["weighted_delta_z"]
                    relative_residual = delta_f / f_ref
                    base = {
                        "alpha": alpha, "hub_radius_ratio": hub_ratio,
                        "maximum_speed_ratio": float(maximum),
                        "mesh_elements": int(mesh),
                        "mesh_error_relative_rms": float(np.sqrt(np.mean(relative_residual**2))),
                        "mesh_error_relative_max_abs": float(np.max(np.abs(relative_residual))),
                        "weighted_delta_log_omega_b": float(bias["weighted_delta_theta"][0]),
                        "weighted_delta_hub_ratio": float(bias["weighted_delta_theta"][1]),
                        "weighted_delta_alpha": float(bias["weighted_delta_theta"][2]),
                        "weighted_bias_scaled_norm": float(np.linalg.norm(bias["weighted_delta_z"])),
                        "relative_jacobian_rank": int(bias["relative_jacobian_rank"]),
                        "relative_jacobian_condition": float(bias["relative_jacobian_condition"]),
                        "max_abs_spectral_vs_richardson_relative": float(max(
                            np.max(np.abs(by_speed[s]["spectral_richardson_relative"]))
                            for s in design_speeds
                        )),
                        "minimum_spectral_to_fem_mac": float(min(
                            np.min(by_speed[s]["records"][mesh_index]["mac"])
                            for s in design_speeds
                        )),
                    }
                    bias_summaries.append(base)
                    for sigma_rel in noise_scenarios:
                        bias_rows.append({
                            **base,
                            "relative_noise_scenario": sigma_rel,
                            "bias_mahalanobis_norm": float(
                                np.linalg.norm(fitted_relative_residual) / sigma_rel
                            ),
                            "conservative_residual_bound": float(
                                np.linalg.norm(relative_residual) / sigma_rel
                            ),
                        })

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    summary = {
        "model": "reconstructed coupled axial/in-plane Euler-Bernoulli beam",
        "fem_solver": "Cholesky mass-whitened standard state-space QEP",
        "parameter_vector": ["log_omega_b", "hub_radius_ratio", "alpha"],
        "mesh_counts": args.meshes,
        "richardson_order_assumed": args.richardson_order,
        "richardson_pair": [args.meshes[-2], args.meshes[-1]],
        "reference_method": (
            "Primary reference is p=2 Richardson extrapolation from 32/64 "
            "elements. The full 8/16/32/64 sequence independently reports "
            "observed order, fit R-squared and monotonicity. Order-16 spectral "
            "frequencies provide a separate cross-method check, not exact truth."
        ),
        "mode_correspondence": (
            "Every mass-whitened FEM mesh is matched to order-16 spectral mode "
            "shapes on a common grid using displacement MAC and Hungarian assignment."
        ),
        "parameter_scale_convention": {
            "log_omega_b": 0.01, "hub_radius_ratio": 0.01,
            "alpha": "0.01 * alpha", "note": "Local coordinate increments, not priors."
        },
        "bias_sign_convention": "delta_f = f_Richardson_p2_32_64 - f_mesh; delta_theta = J_plus delta_f.",
        "noise_scenarios": list(noise_scenarios),
        "noise_note": (
            "Bias Mahalanobis distance uses the fitted relative residual divided "
            "by the assumed relative-noise standard deviation. Noise values are "
            "scenarios, not measured data."
        ),
        "union_speed_grid": union_speeds,
        "parameter_bias_results": bias_summaries,
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    for name, rows in (
        ("mesh_frequency_errors.csv", mesh_rows),
        ("parameter_bias_metrics.csv", bias_rows),
    ):
        with (output / name).open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print(json.dumps({
        "parameter_configurations": 6, "union_speed_points": len(union_speeds),
        "mesh_frequency_rows": len(mesh_rows), "parameter_bias_rows": len(bias_rows),
        "mesh_counts": args.meshes, "output": str(output),
    }, indent=2))


if __name__ == "__main__":
    main()
