"""Numerical checks for compliant-root stiffness and Kelvin-Voigt support damping."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from reference.compliant_root_rotating_beam import DimensionlessCompliantRootBeam
from reference.dimensionless_rotating_beam import DimensionlessRotatingBeam
from reference.identifiability import DimensionlessParameterization


def _qep_residuals(result):
    matrices = result["matrices"]
    M, C, K = matrices["M"], matrices["C"], matrices["K"]
    norms = (
        np.linalg.norm(M, ord="fro"),
        np.linalg.norm(C, ord="fro"),
        np.linalg.norm(K, ord="fro"),
    )
    residuals = []
    for value, mode in zip(result["eigenvalues"], result["modes"].T):
        residual = (value**2 * M + value * C + K) @ mode
        denominator = (
            abs(value)**2 * norms[0]
            + abs(value) * norms[1]
            + norms[2]
        ) * np.linalg.norm(mode)
        residuals.append(float(np.linalg.norm(residual) / max(denominator, 1e-30)))
    return residuals


def run_configuration(alpha, hub_ratio, order):
    theta = np.array([0.0, hub_ratio, alpha])
    parameters = DimensionlessParameterization.from_vector(theta).beam_parameters()
    stiffness_rows = []
    for ratio in (10.0, 100.0, 1e3, 1e4, 1e5, 1e6, 1e7):
        model = DimensionlessCompliantRootBeam(
            theta, omega_bar=0.0, order=order,
            root_axial_ratio=ratio,
            root_transverse_ratio=ratio,
            root_rotation_ratio=ratio,
            root_relaxation_time=0.0,
        )
        result = model.eigenpairs(n_modes=6)
        reference = DimensionlessRotatingBeam(
            omega=0.0, order=order, parameters=parameters
        ).coupled_dimensionless_frequencies(n_modes=6)
        relative = np.abs(result["frequencies"] - reference) / reference
        stiffness_rows.append({
            "root_stiffness_ratio": ratio,
            "frequencies": result["frequencies"].tolist(),
            "relative_error_vs_clamped": relative.tolist(),
            "max_relative_error_vs_clamped": float(np.max(relative)),
            "max_qep_residual": max(_qep_residuals(result)),
        })

    compliance_rows = []
    for speed in (0.0, 0.25, 0.5, 1.0):
        clamped = DimensionlessRotatingBeam(
            omega=speed * np.exp(theta[0]),
            order=order,
            parameters=parameters,
        ).coupled_dimensionless_frequencies(n_modes=6)
        for ratio in (10.0, 100.0, 1e3):
            result = DimensionlessCompliantRootBeam(
                theta, omega_bar=speed, order=order,
                root_axial_ratio=ratio,
                root_transverse_ratio=ratio,
                root_rotation_ratio=ratio,
                root_relaxation_time=0.0,
            ).eigenpairs(n_modes=6)
            relative = (result["frequencies"] - clamped) / clamped
            compliance_rows.append({
                "dimensionless_speed": speed,
                "root_stiffness_ratio": ratio,
                "relative_frequency_shift_vs_clamped": relative.tolist(),
                "max_abs_relative_frequency_shift": float(np.max(np.abs(relative))),
                "max_qep_residual": max(_qep_residuals(result)),
            })

    damping_rows = []
    for relaxation_time in (0.0, 1e-4, 1e-3, 1e-2):
        result = DimensionlessCompliantRootBeam(
            theta, omega_bar=0.5, order=order,
            root_axial_ratio=100.0,
            root_transverse_ratio=100.0,
            root_rotation_ratio=100.0,
            root_relaxation_time=relaxation_time,
        ).eigenpairs(n_modes=6)
        damping_rows.append({
            "physical_support_relaxation_time_seconds": relaxation_time,
            "frequencies": result["frequencies"].tolist(),
            "decay_rates": result["decay_rates"].tolist(),
            "damping_ratios": result["damping_ratios"].tolist(),
            "max_qep_residual": max(_qep_residuals(result)),
        })
    out_of_plane_stiffness_rows = []
    for ratio in (10.0, 100.0, 1e3, 1e4, 1e5, 1e6, 1e7):
        model = DimensionlessCompliantRootBeam(
            theta, omega_bar=0.0, order=order,
            root_axial_ratio=ratio,
            root_transverse_ratio=ratio,
            root_rotation_ratio=ratio,
            root_relaxation_time=0.0,
        )
        result = model.out_of_plane_eigenpairs(n_modes=6)
        reference = DimensionlessRotatingBeam(
            omega=0.0, order=order, parameters=parameters
        ).out_of_plane_dimensionless_frequencies(n_modes=6)
        relative = np.abs(result["frequencies"] - reference) / reference
        out_of_plane_stiffness_rows.append({
            "root_stiffness_ratio": ratio,
            "relative_error_vs_clamped": relative.tolist(),
            "max_relative_error_vs_clamped": float(np.max(relative)),
            "max_qep_residual": max(_qep_residuals(result)),
        })

    out_of_plane_compliance_rows = []
    for speed in (0.0, 0.25, 0.5, 1.0):
        clamped = DimensionlessRotatingBeam(
            omega=speed * np.exp(theta[0]),
            order=order,
            parameters=parameters,
        ).out_of_plane_dimensionless_frequencies(n_modes=6)
        for ratio in (10.0, 100.0, 1e3):
            result = DimensionlessCompliantRootBeam(
                theta, omega_bar=speed, order=order,
                root_axial_ratio=ratio,
                root_transverse_ratio=ratio,
                root_rotation_ratio=ratio,
                root_relaxation_time=0.0,
            ).out_of_plane_eigenpairs(n_modes=6)
            relative = (result["frequencies"] - clamped) / clamped
            out_of_plane_compliance_rows.append({
                "dimensionless_speed": speed,
                "root_stiffness_ratio": ratio,
                "relative_frequency_shift_vs_clamped": relative.tolist(),
                "max_abs_relative_frequency_shift": float(np.max(np.abs(relative))),
                "max_qep_residual": max(_qep_residuals(result)),
            })

    out_of_plane_damping_rows = []
    for relaxation_time in (0.0, 1e-4, 1e-3, 1e-2):
        result = DimensionlessCompliantRootBeam(
            theta, omega_bar=0.5, order=order,
            root_axial_ratio=100.0,
            root_transverse_ratio=100.0,
            root_rotation_ratio=100.0,
            root_relaxation_time=relaxation_time,
        ).out_of_plane_eigenpairs(n_modes=6)
        out_of_plane_damping_rows.append({
            "physical_support_relaxation_time_seconds": relaxation_time,
            "frequencies": result["frequencies"].tolist(),
            "decay_rates": result["decay_rates"].tolist(),
            "damping_ratios": result["damping_ratios"].tolist(),
            "max_qep_residual": max(_qep_residuals(result)),
        })

    return {
        "alpha": alpha,
        "hub_radius_ratio": hub_ratio,
        "order": order,
        "rigid_root_limit": stiffness_rows,
        "finite_compliance_speed_sweep": compliance_rows,
        "kelvin_voigt_damping_sweep": damping_rows,
        "out_of_plane_rigid_root_limit": out_of_plane_stiffness_rows,
        "out_of_plane_finite_compliance_speed_sweep": out_of_plane_compliance_rows,
        "out_of_plane_kelvin_voigt_damping_sweep": out_of_plane_damping_rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="results/compliant_root_damping")
    parser.add_argument("--order", type=int, default=16)
    args = parser.parse_args()
    if args.order < 6:
        parser.error("order must be at least 6")
    results = [
        run_configuration(alpha, hub, args.order)
        for alpha in (31.6, 70.0)
        for hub in (0.05, 0.1, 0.25)
    ]
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "compliant_root_damping_checks.json").write_text(
        json.dumps({
            "model": "dimensionless coupled axial/in-plane and separate out-of-plane Euler-Bernoulli beam",
            "root_model": "finite axial/transverse/rotational springs with common Kelvin-Voigt support relaxation time",
            "damping_parameter_units": "physical seconds, c_i/k_i",
            "configurations": results,
            "limitations": [
                "illustrative dimensionless configurations, not calibrated physical supports",
                "support damping only; no distributed material damping",
                "shared isotropic transverse/rotational root support assumed across the two bending planes",
                "numerical convergence checks do not constitute experimental validation",
                "frequency-order comparisons are preliminary; no branch MAC assignment is used in this diagnostic",
            ],
        }, indent=2),
        encoding="utf-8",
    )
    print(json.dumps({"configurations": len(results), "output": str(output)}, indent=2))


if __name__ == "__main__":
    main()
