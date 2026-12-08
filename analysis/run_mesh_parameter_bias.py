"""Estimate Stage 4A parameter bias from matched 96/128-element FEM mesh error.

This is an exploratory coupled-subsystem study. It uses a p=2 Richardson
extrapolation from the 96- and 128-element FEM solutions, consistent with the
previously observed h^2 mode-3 trend. The extrapolation is an estimate, not a
bound, and the convergence order is not independently re-estimated here for
every parameter/speed combination.

The bias sign convention is delta_f = f_Richardson - f_128, so
delta_theta ~= J^+ delta_f is the parameter shift needed to compensate the
finite-mesh frequency error in a local linearized fit.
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
sys.path.insert(0, str(ROOT))

from analysis.run_dimensionless_fem_mesh_sensitivity import (  # noqa: E402
    _modal_assurance_matrix,
    solve_mesh_case,
)
from reference.identifiability import (  # noqa: E402
    DimensionlessParameterization,
    equal_count_speed_designs,
    finite_difference_jacobian,
)
from reference.mesh_bias import (  # noqa: E402
    linearized_parameter_bias,
    richardson_extrapolate,
)
from reference.spectral_galerkin_reference import SpectralGalerkinRotatingBeam  # noqa: E402


def _jsonable(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    return value


def _tracked_mesh_frequencies(
    omega_bar, parameters, meshes, n_modes, grid_points, spectral_order
):
    """Match each FEM mesh to the spectral reference using common-grid MAC."""
    omega = float(omega_bar * parameters.omega_b)
    beam = parameters.beam_parameters()
    spectral = SpectralGalerkinRotatingBeam(
        omega=omega, order=spectral_order, parameters=beam
    )
    spectral_shapes = spectral.coupled_mode_shapes(
        np.linspace(0.0, beam.L, grid_points),
        n_modes=n_modes,
        mass_normalize=True,
    )
    spectral_shapes = np.transpose(spectral_shapes, (2, 1, 0))

    records = []
    for mesh in meshes:
        diagnostics, frequencies, shapes, grid = solve_mesh_case(
            omega,
            mesh,
            beam,
            n_modes=n_modes,
            n_grid=grid_points,
        )
        if diagnostics["status"] != "accepted":
            raise RuntimeError(
                f"FEM mesh rejected at Omega_bar={omega_bar}, mesh={mesh}: "
                f"{diagnostics.get('rejection_reasons')}"
            )
        mac = _modal_assurance_matrix(spectral_shapes, shapes, grid)
        rr, cc = linear_sum_assignment(1.0 - mac)
        assignment = np.empty(n_modes, dtype=int)
        assignment[rr] = cc
        matched_mac = mac[np.arange(n_modes), assignment]
        records.append({
            "mesh": int(mesh),
            "frequencies": np.asarray(frequencies[assignment], dtype=float),
            "shapes": shapes[assignment],
            "minimum_spectral_to_fem_mac": float(np.min(matched_mac)),
            "spectral_to_fem_mac": matched_mac.tolist(),
            "diagnostics": diagnostics,
        })

    cross_mesh_mac = _modal_assurance_matrix(
        records[0]["shapes"], records[1]["shapes"], grid
    )
    rr, cc = linear_sum_assignment(1.0 - cross_mesh_mac)
    cross_assignment = np.empty(n_modes, dtype=int)
    cross_assignment[rr] = cc
    cross_mesh_min_mac = float(
        np.min(cross_mesh_mac[np.arange(n_modes), cross_assignment])
    )
    for record in records:
        record["minimum_cross_mesh_mac"] = cross_mesh_min_mac
    return records

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="results/mesh_parameter_bias")
    parser.add_argument("--order", type=int, default=16)
    parser.add_argument("--modes", type=int, default=4)
    parser.add_argument("--meshes", type=int, nargs="+", default=[96, 128])
    parser.add_argument("--grid-points", type=int, default=401)
    parser.add_argument("--richardson-order", type=float, default=2.0)
    args = parser.parse_args()

    if args.modes < 3 or sorted(set(args.meshes)) != args.meshes:
        parser.error("modes must be >=3 and meshes unique/ascending")
    if len(args.meshes) != 2:
        parser.error("the initial Richardson study requires exactly two meshes")

    designs = equal_count_speed_designs()
    union_speeds = sorted({
        round(float(speed), 12)
        for speed_array in designs.values()
        for speed in speed_array
    })
    speed_index = {speed: i for i, speed in enumerate(union_speeds)}
    noise_scenarios = (1e-4, 1e-3, 1e-2)
    parameter_scales_by_alpha = {
        alpha: np.array([0.01, 0.01, 0.01 * alpha], dtype=float)
        for alpha in (31.6, 70.0)
    }
    rows = []
    mesh_rows = []
    summaries = []

    for alpha in (31.6, 70.0):
        for hub_ratio in (0.05, 0.1, 0.25):
            theta = np.array([0.0, hub_ratio, alpha], dtype=float)
            parameterization = DimensionlessParameterization.from_vector(theta)
            parameterization.validate()

            spectral_f, spectral_j = finite_difference_jacobian(
                theta,
                union_speeds,
                subsystem="coupled",
                order=args.order,
                n_modes=args.modes,
            )
            spectral_f = spectral_f.reshape(len(union_speeds), args.modes)
            spectral_j = spectral_j.reshape(len(union_speeds), args.modes, 3)

            fem_by_speed = {}
            for ratio in union_speeds:
                tracked = _tracked_mesh_frequencies(
                    ratio,
                    parameterization,
                    args.meshes,
                    args.modes,
                    args.grid_points,
                    args.order,
                )
                coarse = tracked[0]
                fine = tracked[1]
                extrapolated, fine_error = richardson_extrapolate(
                    coarse["frequencies"],
                    fine["frequencies"],
                    coarse["mesh"],
                    fine["mesh"],
                    order=args.richardson_order,
                )
                fem_by_speed[ratio] = {
                    "coarse": coarse["frequencies"],
                    "fine": fine["frequencies"],
                    "extrapolated": extrapolated,
                    "fine_error": fine_error,
                    "minimum_spectral_to_fem_mac": min(
                        item["minimum_spectral_to_fem_mac"] for item in tracked
                    ),
                    "minimum_cross_mesh_mac": min(
                        item["minimum_cross_mesh_mac"] for item in tracked
                    ),
                }
                for mode in range(args.modes):
                    mesh_rows.append({
                        "alpha": alpha,
                        "hub_radius_ratio": hub_ratio,
                        "omega_bar": ratio,
                        "mode": mode + 1,
                        "frequency_96": float(coarse["frequencies"][mode]),
                        "frequency_128": float(fine["frequencies"][mode]),
                        "richardson_limit_p2": float(extrapolated[mode]),
                        "estimated_128_mesh_error": float(fine_error[mode]),
                        "estimated_128_relative_mesh_error": float(
                            fine_error[mode] / extrapolated[mode]
                        ),
                        "minimum_spectral_to_fem_mac": fem_by_speed[ratio][
                            "minimum_spectral_to_fem_mac"
                        ],
                        "minimum_cross_mesh_mac": fem_by_speed[ratio][
                            "minimum_cross_mesh_mac"
                        ],
                    })

            for maximum, design_speeds in designs.items():
                indices = [speed_index[round(float(x), 12)] for x in design_speeds]
                f = spectral_f[indices].reshape(-1)
                J = spectral_j[indices].reshape(-1, 3)
                f_inf = np.asarray([
                    fem_by_speed[ratio]["extrapolated"]
                    for ratio in design_speeds
                ]).reshape(-1)
                f_128 = np.asarray([
                    fem_by_speed[ratio]["fine"]
                    for ratio in design_speeds
                ]).reshape(-1)
                delta_f = f_inf - f_128
                scales = parameter_scales_by_alpha[alpha]

                for sigma_rel in noise_scenarios:
                    bias = linearized_parameter_bias(
                        f, J, delta_f, scales
                    )
                    item = {
                        "alpha": alpha,
                        "hub_radius_ratio": hub_ratio,
                        "maximum_speed_ratio": float(maximum),
                        "speed_ratios": design_speeds.tolist(),
                        "subsystem": "coupled",
                        "relative_noise_scenario": sigma_rel,
                        "noise_weighting_note": (
                            "Uniform relative-noise multiplier cancels from "
                            "the weighted least-squares bias; reported for "
                            "scenario traceability."
                        ),
                        "parameter_scales": scales.tolist(),
                        "number_of_frequency_observations": int(f.size),
                        "minimum_spectral_to_fem_mac": min(
                            fem_by_speed[ratio]["minimum_spectral_to_fem_mac"]
                            for ratio in design_speeds
                        ),
                        "minimum_cross_mesh_mac": min(
                            fem_by_speed[ratio]["minimum_cross_mesh_mac"]
                            for ratio in design_speeds
                        ),
                        "mesh_error_relative_rms": float(
                            np.sqrt(np.mean((delta_f / f) ** 2))
                        ),
                        "mesh_error_relative_max_abs": float(
                            np.max(np.abs(delta_f / f))
                        ),
                        "weighted_delta_z": _jsonable(
                            bias["weighted_delta_z"]
                        ),
                        "weighted_delta_theta": _jsonable(
                            bias["weighted_delta_theta"]
                        ),
                        "unweighted_delta_z": _jsonable(
                            bias["unweighted_delta_z"]
                        ),
                        "unweighted_delta_theta": _jsonable(
                            bias["unweighted_delta_theta"]
                        ),
                        "relative_jacobian_singular_values": _jsonable(
                            bias["relative_jacobian_singular_values"]
                        ),
                        "relative_jacobian_rank": bias[
                            "relative_jacobian_rank"
                        ],
                        "relative_jacobian_condition": bias[
                            "relative_jacobian_condition"
                        ],
                        "weighted_bias_scaled_norm": float(
                            np.linalg.norm(bias["weighted_delta_z"])
                        ),
                        "weighted_bias_scaled_components": _jsonable(
                            bias["weighted_delta_z"]
                        ),
                    }
                    summaries.append(item)
                    rows.append({
                        "alpha": alpha,
                        "hub_radius_ratio": hub_ratio,
                        "maximum_speed_ratio": float(maximum),
                        "relative_noise_scenario": sigma_rel,
                        "mesh_error_relative_rms": item[
                            "mesh_error_relative_rms"
                        ],
                        "mesh_error_relative_max_abs": item[
                            "mesh_error_relative_max_abs"
                        ],
                        "weighted_delta_log_omega_b": item[
                            "weighted_delta_theta"
                        ][0],
                        "weighted_delta_hub_ratio": item[
                            "weighted_delta_theta"
                        ][1],
                        "weighted_delta_alpha": item[
                            "weighted_delta_theta"
                        ][2],
                        "weighted_bias_scaled_norm": item[
                            "weighted_bias_scaled_norm"
                        ],
                        "relative_jacobian_rank": item[
                            "relative_jacobian_rank"
                        ],
                        "relative_jacobian_condition": item[
                            "relative_jacobian_condition"
                        ],
                    })

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "summary.json").write_text(
        json.dumps({
            "model": "reconstructed coupled axial/in-plane Euler-Bernoulli beam",
            "parameter_vector": ["log_omega_b", "hub_radius_ratio", "alpha"],
            "dimensionless_speed_convention": (
                "Fixed Omega_bar; omega_b is set to 1 for numerical realization. "
                "Bias in dimensionless parameters is invariant to this common "
                "frequency scale."
            ),
            "mesh_counts": args.meshes,
            "richardson_order_assumed": args.richardson_order,
            "richardson_method": (
                "Two-mesh extrapolation from 96 and 128 elements. The h^2 "
                "mode-3 trend was observed in the earlier baseline study; "
                "the rate is not re-estimated for every case here."
            ),
            "mode_correspondence": (
                "FEM modes at each speed and mesh are matched to the spectral "
                "order-16 mode shapes on a common grid using displacement MAC "
                "and Hungarian assignment; cross-mesh MAC is also reported. "
                "The frequency Jacobian uses the spectral frequency ordering."
            ),
            "parameter_scale_convention": {
                "log_omega_b": 0.01,
                "hub_radius_ratio": 0.01,
                "alpha": "0.01 * alpha",
                "note": "Local coordinate increments, not a prior."
            },
            "bias_sign_convention": (
                "delta_f = f_Richardson - f_128; delta_theta = J_plus delta_f "
                "is the local parameter shift needed to compensate the "
                "finite-mesh frequency error."
            ),
            "noise_scenarios": list(noise_scenarios),
            "union_speed_grid": union_speeds,
            "mesh_frequency_rows": mesh_rows,
            "bias_results": summaries,
        }, indent=2),
        encoding="utf-8",
    )
    with (output / "parameter_bias_metrics.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with (output / "mesh_frequency_errors.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(mesh_rows[0]))
        writer.writeheader()
        writer.writerows(mesh_rows)

    print(json.dumps({
        "parameter_configurations": 6,
        "union_speed_points": len(union_speeds),
        "mesh_frequency_rows": len(mesh_rows),
        "bias_rows": len(rows),
        "design_maxima": list(designs),
        "output": str(output),
    }, indent=2))


if __name__ == "__main__":
    main()
