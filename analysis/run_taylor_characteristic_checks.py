"""Cross-check the Taylor determinant against the spectral-Galerkin reference."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import brentq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from reference.spectral_galerkin_reference import BeamParameters
from reference.dimensionless_rotating_beam import DimensionlessRotatingBeam
from reference.taylor_characteristic import characteristic_determinant


def _root_near(reference, alpha, omega_bar, hub_ratio, n_terms):
    determinant = lambda nu: characteristic_determinant(
        nu, omega_bar, alpha, hub_ratio, n_terms=n_terms
    )
    return brentq(
        determinant,
        reference * (1.0 - 1e-3),
        reference * (1.0 + 1e-3),
        xtol=1e-13,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="results/taylor_characteristic")
    parser.add_argument("--order", type=int, default=16)
    parser.add_argument("--n-modes", type=int, default=4)
    parser.add_argument("--truncations", type=int, nargs="+", default=[30, 40, 50, 60])
    args = parser.parse_args()
    if args.order < 6 or args.n_modes < 1 or any(n < 12 for n in args.truncations):
        parser.error("order must be >=6, n-modes >=1, and truncations >=12")

    parameters = BeamParameters(hub_radius=0.1)
    omega_ref = np.sqrt(
        parameters.E * parameters.I
        / (parameters.rho * parameters.A * parameters.L**4)
    )
    omega_bar = 5.0
    reference_model = DimensionlessRotatingBeam(
        omega=omega_bar * omega_ref,
        order=args.order,
        parameters=parameters,
    )
    reference = reference_model.coupled_dimensionless_frequencies(
        n_modes=args.n_modes
    )
    alpha = np.sqrt(parameters.A * parameters.L**2 / parameters.I)
    hub_ratio = parameters.hub_radius / parameters.L

    roots = {}
    for n_terms in args.truncations:
        roots[str(n_terms)] = [
            _root_near(value, alpha, omega_bar, hub_ratio, n_terms)
            for value in reference
        ]
    finest = np.asarray(roots[str(max(args.truncations))], dtype=float)
    comparisons = []
    for n_terms in args.truncations:
        values = np.asarray(roots[str(n_terms)], dtype=float)
        comparisons.append({
            "taylor_terms": n_terms,
            "roots": values.tolist(),
            "relative_error_vs_spectral_galerkin": (
                np.abs(values - reference) / reference
            ).tolist(),
            "relative_change_vs_finest_taylor": (
                np.abs(values - finest) / reference
            ).tolist(),
        })

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    report = {
        "model": "uniform rotating Euler-Bernoulli hub-beam, coupled axial/in-plane subsystem",
        "parameters": {
            "alpha": float(alpha),
            "hub_radius_ratio": float(hub_ratio),
            "dimensionless_speed": omega_bar,
            "spectral_galerkin_order": args.order,
            "modes": args.n_modes,
        },
        "method": "3x3 clamped-root/free-tip characteristic determinant evaluated by Taylor series",
        "reference_frequencies": reference.tolist(),
        "truncation_comparison": comparisons,
        "interpretation": [
            "Taylor truncation is a numerical evaluation of the convergent analytic-series determinant.",
            "The spectral-Galerkin reference is an independent weak-form discretization, not exact truth.",
            "This is not a finite elementary closed-form spectrum.",
            "Banerjee and Kennedy (2014) provide close prior work; no novelty claim is made.",
        ],
    }
    (output / "taylor_characteristic_checks.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps({
        "modes": args.n_modes,
        "truncation_comparison": comparisons,
        "output": str(output),
    }, indent=2))


if __name__ == "__main__":
    main()
