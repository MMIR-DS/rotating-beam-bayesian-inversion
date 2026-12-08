"""Dimensionless conditioning study for the Hermite FEM coupled QEP.

The physical FEM matrices are transformed using q_phys = D q_bar, with
D=diag(L,L,1,...) for nodal [u,v,theta] DOFs. The resulting dimensionless
matrices are compared with the unscaled matrices using identical strict
spectral gates. This is a diagnostic, not a change to the physical model.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.linalg import eig

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from reference.rotating_beam_reference import make_coupled  # noqa: E402
from reference.spectral_galerkin_reference import BeamParameters  # noqa: E402


def dimensionless_fem_matrices(system, parameters):
    """Return dimensionless M,C,K and the coordinate transform D."""
    M, C, K = system.assemble()
    M, C, K = system.apply_bc(M, C, K)
    n = M.shape[0]
    # The clamped root has been removed. Remaining nodal ordering is
    # [u_1,v_1,theta_1,u_2,v_2,theta_2,...].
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
    return Mbar, Cbar, Kbar, omega_ref, D


def _solve_qep(M, C, K, solver):
    n = M.shape[0]
    zero = np.zeros((n, n))
    eye = np.eye(n)
    if solver == "generalized-qep":
        A = np.block([[zero, eye], [-K, -C]])
        B = np.block([[eye, zero], [zero, M]])
        values = eig(A, B, right=False)
    elif solver == "state-space":
        A = np.block([[zero, eye], [-np.linalg.solve(M, K), -np.linalg.solve(M, C)]])
        values = eig(A, right=False)
    else:
        raise ValueError(f"unknown solver: {solver}")

    finite = values[np.isfinite(values)]
    if len(finite) != 2 * n:
        raise ValueError("unexpected non-finite or missing eigenvalues")
    scaled_real = np.abs(finite.real) / np.maximum(1.0, np.abs(finite))
    scaled_imag = np.abs(finite.imag) / np.maximum(1.0, np.abs(finite))
    pair_error = max(
        np.min(np.abs(finite - np.conjugate(root))) / max(1.0, abs(root))
        for root in finite
    )
    positive = finite[finite.imag > 1e-8]
    positive = positive[np.argsort(positive.imag)]
    if len(positive) < 3:
        raise ValueError("fewer than three positive-frequency roots")

    residuals = []
    for root in positive[:3]:
        # Recover a right eigenvector independently for a consistent residual.
        if solver == "generalized-qep":
            A = np.block([[zero, eye], [-K, -C]])
            B = np.block([[eye, zero], [zero, M]])
            _, vecs = eig(A, B, right=True)
        else:
            A = np.block([[zero, eye], [-np.linalg.solve(M, K), -np.linalg.solve(M, C)]])
            _, vecs = eig(A, right=True)
        idx = int(np.argmin(np.abs(_last_roots - root))) if False else None
        # Re-solve with eigenvalues and vectors together, then match this root.
        if solver == "generalized-qep":
            vals2, vecs2 = eig(A, B, right=True)
        else:
            vals2, vecs2 = eig(A, right=True)
        j = int(np.argmin(np.abs(vals2 - root)))
        q = vecs2[:n, j]
        residual = (root**2 * M + root * C + K) @ q
        denom = (
            abs(root)**2 * np.linalg.norm(M, 2)
            + abs(root) * np.linalg.norm(C, 2)
            + np.linalg.norm(K, 2)
        ) * np.linalg.norm(q)
        residuals.append(
            np.linalg.norm(residual) / max(denom, np.finfo(float).tiny)
        )

    diagnostics = {
        "max_scaled_real_part": float(np.max(scaled_real)),
        "max_selected_qep_residual": float(max(residuals)),
        "max_conjugate_pair_error": float(pair_error),
        "n_positive_roots": int(len(positive)),
    }
    if diagnostics["max_scaled_real_part"] > 1e-8:
        raise ValueError(
            "real-part gate failed: "
            f"{diagnostics['max_scaled_real_part']:.3e}"
        )
    if diagnostics["max_selected_qep_residual"] > 1e-8:
        raise ValueError(
            "QEP residual gate failed: "
            f"{diagnostics['max_selected_qep_residual']:.3e}"
        )
    if diagnostics["max_conjugate_pair_error"] > 1e-8:
        raise ValueError(
            "conjugate-pair gate failed: "
            f"{diagnostics['max_conjugate_pair_error']:.3e}"
        )
    diagnostics["frequencies"] = positive[:3].imag.tolist()
    return diagnostics


def run_case(omega, mesh, parameters):
    system = make_coupled(
        float(omega), int(mesh), hub_radius=parameters.hub_radius,
        E=parameters.E, A=parameters.A, I=parameters.I,
        rho=parameters.rho, L=parameters.L,
    )
    M, C, K = system.assemble()
    M, C, K = system.apply_bc(M, C, K)
    Mbar, Cbar, Kbar, omega_ref, _ = dimensionless_fem_matrices(
        system, parameters
    )
    rows = []
    for solver in ("generalized-qep", "state-space"):
        for scaling, matrices in (
            ("dimensional", (M, C, K)),
            ("dimensionless", (Mbar, Cbar, Kbar)),
        ):
            row = {
                "omega_rad_s": float(omega),
                "omega_dimensionless": float(omega / omega_ref),
                "mesh_elements": int(mesh),
                "solver": solver,
                "scaling": scaling,
                "status": "rejected",
            }
            try:
                result = _solve_qep(*matrices, solver)
                row.update(result)
                row["status"] = "accepted"
                if scaling == "dimensionless":
                    row["frequencies_rad_s"] = (
                        np.asarray(result["frequencies"]) * omega_ref
                    ).tolist()
                else:
                    row["frequencies_rad_s"] = result["frequencies"]
            except Exception as exc:
                row["error"] = str(exc)
            rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "dimensionless_fem_conditioning")
    parser.add_argument("--speeds", type=float, nargs="+", default=[100.0, 250.0, 500.0])
    parser.add_argument("--meshes", type=int, nargs="+", default=[32, 64, 96, 128])
    parser.add_argument("--hub-radius", type=float, default=0.0)
    args = parser.parse_args()
    if args.hub_radius < 0 or any(x < 4 for x in args.meshes):
        parser.error("hub radius must be nonnegative and meshes must be >=4")
    parameters = BeamParameters(hub_radius=args.hub_radius)
    parameters.validate()
    rows = []
    for omega in args.speeds:
        for mesh in args.meshes:
            rows.extend(run_case(omega, mesh, parameters))
    args.output.mkdir(parents=True, exist_ok=True)
    output = args.output / "dimensionless_fem_conditioning.json"
    output.write_text(json.dumps({
        "scope": "dimensionless coordinate and time scaling diagnostic for the recovered Euler-Bernoulli Hermite FEM",
        "strict_gates": {
            "scaled_real_part": 1e-8,
            "selected_qep_residual": 1e-8,
            "conjugate_pair_error": 1e-8,
        },
        "rows": rows,
    }, indent=2), encoding="utf-8")
    print(json.dumps({
        "output": str(output.relative_to(ROOT)),
        "cases": len(rows),
        "accepted": sum(r["status"] == "accepted" for r in rows),
        "rejected": sum(r["status"] != "accepted" for r in rows),
        "rejections": [
            {k: r.get(k) for k in ("omega_rad_s", "mesh_elements", "solver", "scaling", "error")}
            for r in rows if r["status"] != "accepted"
        ],
    }, indent=2))


if __name__ == "__main__":
    main()
