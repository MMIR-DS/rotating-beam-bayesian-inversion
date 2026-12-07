"""Run a bounded Euler-Bernoulli vs Timoshenko model-form sensitivity study.

This script compares only the out-of-plane fundamental frequency. The
Timoshenko extension includes shear deformation, rotary inertia, and the
recovered centrifugal tension geometric stiffness. It is not a complete
rotating Timoshenko rotor theory.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from reference.spectral_galerkin_reference import (  # noqa: E402
    BeamParameters,
    SpectralGalerkinRotatingBeam,
)
from reference.timoshenko_spectral_reference import (  # noqa: E402
    TimoshenkoParameters,
    TimoshenkoSpectralBeam,
)


def compare(length, omega, hub_radius=0.0, order=18):
    eb_parameters = BeamParameters(L=length, hub_radius=hub_radius)
    timo_parameters = TimoshenkoParameters(L=length, hub_radius=hub_radius)
    eb = SpectralGalerkinRotatingBeam(
        omega, order=order, parameters=eb_parameters
    ).out_of_plane_frequencies(1)[0]
    timo = TimoshenkoSpectralBeam(
        omega, order=order, parameters=timo_parameters
    ).frequencies(1)[0]
    return {
        "length_m": length,
        "omega_rad_s": omega,
        "hub_radius_m": hub_radius,
        "eb_frequency_rad_s": float(eb),
        "timoshenko_frequency_rad_s": float(timo),
        "relative_eb_minus_timoshenko": float((eb - timo) / timo),
    }


def main():
    cases = []
    for length in (0.5, 1.0, 2.0):
        for omega in (0.0, 100.0, 300.0):
            cases.append(compare(length, omega))
    cases.extend([
        compare(1.0, 200.0, hub_radius=0.1),
        compare(1.0, 200.0, hub_radius=0.25),
    ])
    output = {
        "scope": (
            "Out-of-plane fundamental mode only; Euler-Bernoulli versus a "
            "simplified Timoshenko spectral-Galerkin model."
        ),
        "assumptions": {
            "E_Pa": 200e9,
            "A_m2": 1e-3,
            "I_m4": 1e-6,
            "rho_kg_m3": 7850.0,
            "poisson_ratio": 0.3,
            "shear_correction": 5.0 / 6.0,
            "spectral_order": 18,
            "Timoshenko_terms": [
                "transverse shear deformation",
                "rotary inertia",
                "centrifugal tension geometric stiffness",
            ],
            "limitations": [
                "not a complete rotating Timoshenko rotor formulation",
                "no experimental validation",
                "illustrative geometry/material values, not user-measured inputs",
            ],
        },
        "cases": cases,
    }
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
