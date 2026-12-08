"""Forward-solver uncertainty probes for the coupled rotating-beam model.

This script adds two diagnostics beyond residual checks:
1. Structured perturbations of M, C and K, preserving symmetric M/K and
   skew-symmetric C, with first-order generalized-eigenvalue predictions.
2. Cross-method comparison of spectral mode 3 against h-refined Hermite FEM.

These are numerical diagnostics for the recovered Euler-Bernoulli model.
Neither method is experimental validation or a different beam theory.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.linalg import eig
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "reference"))

from rotating_beam_reference import make_coupled  # noqa: E402
from spectral_galerkin_reference import (  # noqa: E402
    BeamParameters,
    SpectralGalerkinRotatingBeam,
)


def _normalized_symmetric(rng, shape, target_norm):
    raw = rng.standard_normal(shape)
    raw = 0.5 * (raw + raw.T)
    return raw * (target_norm / max(np.linalg.norm(raw, 2), np.finfo(float).tiny))


def _normalized_skew(rng, shape, target_norm):
    raw = rng.standard_normal(shape)
    raw = raw - raw.T
    return raw * (target_norm / max(np.linalg.norm(raw, 2), np.finfo(float).tiny))


def structured_perturbation_probe(
    omega, order, basis_family, parameters, epsilons, n_modes=3, seed=20261208
):
    """Perturb physical QEP matrices and compare actual vs first-order root shifts."""
    model = SpectralGalerkinRotatingBeam(
        omega, order, parameters, basis_family=basis_family
    )
    M, C, K = model.coupled_matrices()
    n = M.shape[0]
    zero = np.zeros((n, n))
    eye = np.eye(n)
    A = np.block([[zero, eye], [-K, -C]])
    B = np.block([[eye, zero], [zero, M]])

    values, left_vectors, right_vectors = eig(A, B, left=True, right=True)
    positive = np.flatnonzero(np.isfinite(values) & (values.imag > 1e-7))
    positive = positive[np.argsort(values[positive].imag)][:n_modes]
    if len(positive) != n_modes:
        raise ValueError("Insufficient positive-frequency baseline eigenvalues")

    rng = np.random.default_rng(seed + order + int(omega) + (0 if basis_family == "legendre" else 1000))
    dM = _normalized_symmetric(rng, M.shape, np.linalg.norm(M, 2))
    dK = _normalized_symmetric(rng, K.shape, np.linalg.norm(K, 2))
    dC = _normalized_skew(rng, C.shape, np.linalg.norm(C, 2))
    dA = np.block([[zero, zero], [-dK, -dC]])
    dB = np.block([[zero, zero], [zero, dM]])

    rows = []
    for epsilon in epsilons:
        perturbed_values = eig(A + epsilon * dA, B + epsilon * dB, right=False)
        base_all = values
        cost = np.abs(base_all[:, None] - perturbed_values[None, :])
        base_idx, pert_idx = linear_sum_assignment(cost)
        mapping = np.empty(len(values), dtype=int)
        mapping[base_idx] = pert_idx

        for mode_number, idx in enumerate(positive, start=1):
            lam = values[idx]
            x = right_vectors[:, idx]
            y = left_vectors[:, idx]
            denominator = np.vdot(y, B @ x)
            derivative = np.vdot(y, (dA - lam * dB) @ x) / denominator
            predicted = epsilon * derivative
            actual = perturbed_values[mapping[idx]] - lam
            relative_predicted = abs(predicted) / max(abs(lam), np.finfo(float).tiny)
            relative_actual = abs(actual) / max(abs(lam), np.finfo(float).tiny)
            rows.append({
                "omega_rad_s": float(omega),
                "spectral_order": int(order),
                "basis_family": basis_family,
                "perturbation_seed": int(seed),
                "epsilon": float(epsilon),
                "mode": mode_number,
                "baseline_frequency_rad_s": float(lam.imag),
                "relative_first_order_predicted_shift": float(relative_predicted),
                "relative_observed_shift": float(relative_actual),
                "prediction_to_observation_ratio": float(
                    relative_predicted / max(relative_actual, np.finfo(float).tiny)
                ),
                "observed_scaled_real_part": float(
                    abs(perturbed_values[mapping[idx]].real)
                    / max(1.0, abs(perturbed_values[mapping[idx]]))
                ),
                "linear_regime_candidate": bool(relative_actual < 1e-3),
            })
    return rows


def fem_generalized_spectrum(system, n_modes):
    """Solve the FEM QEP as a generalized pencil without explicitly forming M^-1."""
    M, G, K = system.assemble()
    M, G, K = system.apply_bc(M, G, K)
    n = M.shape[0]
    zero = np.zeros((n, n))
    eye = np.eye(n)
    A = np.block([[zero, eye], [-K, -G]])
    B = np.block([[eye, zero], [zero, M]])
    values, vectors = eig(A, B, right=True)
    scaled_real = np.abs(values.real) / np.maximum(1.0, np.abs(values))
    scaled_imag = np.abs(values.imag) / np.maximum(1.0, np.abs(values))
    positive = np.flatnonzero(np.isfinite(values) & (values.imag > 1e-7))
    positive = positive[np.argsort(values[positive].imag)]
    if len(positive) < n_modes:
        raise ValueError("Insufficient positive-frequency FEM eigenvalues")
    residuals = []
    for idx in positive[:n_modes]:
        lam = values[idx]
        q = vectors[:n, idx]
        residual = (lam**2 * M + lam * G + K) @ q
        scale = (
            np.linalg.norm(M, 2) * abs(lam)**2
            + np.linalg.norm(G, 2) * abs(lam)
            + np.linalg.norm(K, 2)
        ) * np.linalg.norm(q)
        residuals.append(
            np.linalg.norm(residual) / max(scale, np.finfo(float).tiny)
        )
    pair_error = max(
        np.min(np.abs(values - np.conjugate(lam))) / max(1.0, abs(lam))
        for lam in values
    )
    if np.max(scaled_real) > 1e-8:
        raise ValueError(
            "Generalized FEM pencil contains materially nonzero real parts: "
            f"{np.max(scaled_real):.3e}"
        )
    if np.any(scaled_imag <= 1e-8):
        raise ValueError("Generalized FEM pencil contains non-oscillatory eigenvalues")
    if max(residuals) > 1e-8 or pair_error > 1e-8:
        raise ValueError(
            "Generalized FEM QEP residual or conjugate-pair check failed: "
            f"residual={max(residuals):.3e}, pair={pair_error:.3e}"
        )
    return {
        "frequencies": np.sort(values[positive[:n_modes]].imag).tolist(),
        "max_scaled_real_part": float(np.max(scaled_real)),
        "max_selected_qep_residual": float(max(residuals)),
        "max_conjugate_pair_error": float(pair_error),
    }


def fem_spectral_crosscheck(
    speeds, orders, meshes, basis_families, parameters, n_modes=3
):
    """Compare spectral frequencies with h-refined Hermite FEM using two solvers."""
    rows = []
    fem_cache = {}
    for omega in speeds:
        for ne in meshes:
            system = make_coupled(
                float(omega), int(ne), hub_radius=parameters.hub_radius,
                E=parameters.E, A=parameters.A, I=parameters.I,
                rho=parameters.rho, L=parameters.L,
            )
            try:
                generalized = fem_generalized_spectrum(system, n_modes)
            except Exception as exc:
                generalized = {"error": str(exc)}
            try:
                state_space = system.frequencies(n_modes).tolist()
            except Exception as exc:
                state_space = {"error": str(exc)}
            fem_cache[(float(omega), int(ne))] = {
                "generalized": generalized,
                "state_space": state_space,
            }

    ordered_meshes = sorted(meshes)
    for omega in speeds:
        # Prefer the production state-space FEM solver when it passes its gate;
        # otherwise use the generalized QEP result if that solver passes.
        selected = None
        for ne in reversed(ordered_meshes):
            entry = fem_cache[(float(omega), int(ne))]
            if isinstance(entry["state_space"], list):
                selected = (ne, "state-space", entry["state_space"])
                break
            if "frequencies" in entry["generalized"]:
                selected = (
                    ne, "generalized-QEP", entry["generalized"]["frequencies"]
                )
                break

        for family in basis_families:
            for order in orders:
                for mass_normalize in (False, True):
                    row = {
                        "omega_rad_s": float(omega),
                        "basis_family": family,
                        "spectral_order": int(order),
                        "mass_normalize": bool(mass_normalize),
                    }
                    try:
                        model = SpectralGalerkinRotatingBeam(
                            float(omega), int(order), parameters,
                            basis_family=family,
                        )
                        values, _ = model.coupled_eigenpairs(
                            n_modes, mass_normalize=mass_normalize
                        )
                        spectral = np.sort(values.imag)
                        row["status"] = "compared"
                        row["spectral_mode3_rad_s"] = float(spectral[2])
                        if selected is None:
                            row["fem_status"] = "all_meshes_rejected"
                        else:
                            ref_mesh, ref_solver, ref_freq = selected
                            row["fem_status"] = "available"
                            row["fem_reference_mesh"] = int(ref_mesh)
                            row["fem_solver"] = ref_solver
                            row["fem_mode3_rad_s"] = float(ref_freq[2])
                            row["relative_error_vs_fem"] = float(
                                abs(spectral[2] - ref_freq[2]) / abs(ref_freq[2])
                            )
                            lower_meshes = [
                                ne for ne in ordered_meshes if ne < ref_mesh
                            ]
                            if lower_meshes:
                                lower_mesh = max(lower_meshes)
                                lower_entry = fem_cache[(float(omega), lower_mesh)]
                                if ref_solver == "state-space":
                                    lower_freq = lower_entry["state_space"]
                                else:
                                    lower_freq = lower_entry["generalized"].get("frequencies")
                                if isinstance(lower_freq, list):
                                    row["fem_mesh_change"] = float(
                                        abs(ref_freq[2] - lower_freq[2]) / abs(ref_freq[2])
                                    )
                                else:
                                    row["fem_mesh_change"] = None
                            else:
                                row["fem_mesh_change"] = None

                            ref_entry = fem_cache[(float(omega), int(ref_mesh))]
                            generalized = ref_entry["generalized"]
                            state_space = ref_entry["state_space"]
                            if (
                                "frequencies" in generalized
                                and isinstance(state_space, list)
                            ):
                                row["fem_solver_relative_difference"] = float(
                                    abs(
                                        generalized["frequencies"][2]
                                        - state_space[2]
                                    ) / abs(state_space[2])
                                )
                                row["fem_generalized_qep_residual"] = (
                                    generalized["max_selected_qep_residual"]
                                )
                            else:
                                row["fem_solver_relative_difference"] = None
                                row["fem_generalized_status"] = (
                                    generalized.get("error")
                                    if isinstance(generalized, dict) else None
                                )
                            row["fem_state_space_status"] = (
                                "accepted" if isinstance(state_space, list) else "rejected"
                            )
                    except Exception as exc:
                        row["status"] = "spectral_rejected"
                        row["failure_reason"] = str(exc)
                    rows.append(row)
    return rows, fem_cache

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=ROOT / "results" / "forward_uncertainty")
    parser.add_argument("--hub-radius", type=float, default=0.0)
    parser.add_argument("--perturbation-speeds", type=float, nargs="+",
                        default=[500.0])
    parser.add_argument("--perturbation-orders", type=int, nargs="+",
                        default=[8, 16, 32])
    parser.add_argument("--perturbation-epsilons", type=float, nargs="+",
                        default=[1e-8, 1e-6, 1e-4])
    parser.add_argument("--perturbation-repeats", type=int, default=3)
    parser.add_argument("--crosscheck-speeds", type=float, nargs="+",
                        default=[100.0, 250.0, 500.0])
    parser.add_argument("--crosscheck-orders", type=int, nargs="+",
                        default=[16, 24, 32])
    parser.add_argument("--meshes", type=int, nargs="+", default=[32, 64, 128])
    parser.add_argument("--n-modes", type=int, default=3)
    args = parser.parse_args()

    if args.hub_radius < 0 or args.n_modes < 3:
        parser.error("hub radius must be nonnegative and n-modes must be >= 3")
    if any(e <= 0 for e in args.perturbation_epsilons):
        parser.error("perturbation epsilons must be positive")
    if any(m < 4 for m in args.meshes):
        parser.error("all FEM meshes must have at least four elements")

    parameters = BeamParameters(hub_radius=args.hub_radius)
    parameters.validate()
    args.output.mkdir(parents=True, exist_ok=True)

    if args.perturbation_repeats < 1:
        parser.error("perturbation-repeats must be at least one")
    perturbation_rows = []
    for family in ("legendre", "jacobi"):
        for omega in args.perturbation_speeds:
            for order in args.perturbation_orders:
                for repeat in range(args.perturbation_repeats):
                    perturbation_rows.extend(structured_perturbation_probe(
                        omega, order, family, parameters,
                        args.perturbation_epsilons, args.n_modes,
                        seed=20261208 + 1000 * repeat,
                    ))

    crosscheck_rows, fem_cache = fem_spectral_crosscheck(
        args.crosscheck_speeds, args.crosscheck_orders, args.meshes,
        ("legendre", "jacobi"), parameters, args.n_modes,
    )

    summary = {
        "scope": (
            "Structured numerical perturbation and independent-discretization "
            "cross-checks for the recovered Euler-Bernoulli model only."
        ),
        "hub_radius_m": args.hub_radius,
        "perturbation_cases": len(perturbation_rows),
        "perturbation_repeats": args.perturbation_repeats,
        "perturbation_seed_policy": "20261208 + 1000 * repeat index",
        "crosscheck_cases": len(crosscheck_rows),
        "perturbation_rows": perturbation_rows,
        "crosscheck_rows": crosscheck_rows,
        "fem_mesh_frequency_data": {
            f"{omega:g}_{ne}": (
                value
            )
            for (omega, ne), value in fem_cache.items()
        },
    }
    output_dir = args.output.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / "forward_uncertainty_summary.json"
    output.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({
        "output": str(output.relative_to(ROOT)),
        "perturbation_cases": len(perturbation_rows),
        "crosscheck_cases": len(crosscheck_rows),
        "spectral_rejections": sum(r["status"] != "compared" for r in crosscheck_rows),
        "fem_generalized_rejections": sum("error" in v["generalized"] for v in fem_cache.values()),
        "fem_state_space_rejections": sum(isinstance(v["state_space"], dict) for v in fem_cache.values()),
        "max_observed_perturbation_shift": max(
            r["relative_observed_shift"] for r in perturbation_rows
        ),
        "max_spectral_vs_fem_error": max(
            (r["relative_error_vs_fem"] for r in crosscheck_rows
             if r.get("relative_error_vs_fem") is not None),
            default=None,
        ),
        "max_fem_mesh_change": max(
            (r["fem_mesh_change"] for r in crosscheck_rows
             if r.get("fem_mesh_change") is not None),
            default=None,
        ),
        "summary_file": str(output),
    }, indent=2))


if __name__ == "__main__":
    main()
