"""Tests for the Stage 3E forward uncertainty diagnostics."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))

from run_forward_uncertainty_checks import (  # noqa: E402
    fem_spectral_crosscheck,
    structured_perturbation_probe,
)
from spectral_galerkin_reference import BeamParameters  # noqa: E402


def test_structured_perturbation_probe_returns_finite_shift_diagnostics():
    import numpy as np

    rows = structured_perturbation_probe(
        omega=100.0,
        order=8,
        basis_family="jacobi",
        parameters=BeamParameters(),
        epsilons=[1e-8, 1e-6],
        n_modes=3,
    )
    assert len(rows) == 6
    for row in rows:
        assert row["relative_first_order_predicted_shift"] >= 0.0
        assert row["relative_observed_shift"] >= 0.0
        assert np.isfinite(row["prediction_to_observation_ratio"])


def test_spectral_fem_crosscheck_keeps_comparison_and_rejection_statuses():
    import numpy as np

    rows, fem = fem_spectral_crosscheck(
        speeds=[100.0],
        orders=[8],
        meshes=[8, 12],
        basis_families=["jacobi"],
        parameters=BeamParameters(),
        n_modes=3,
    )
    assert len(rows) == 2
    assert all(row["status"] in {"compared", "spectral_rejected"} for row in rows)
    accepted = [row for row in rows if row["status"] == "compared"]
    if accepted:
        assert np.isfinite(accepted[0]["spectral_mode3_rad_s"])
        assert accepted[0]["fem_status"] in {"available", "finest_mesh_rejected"}
    assert (100.0, 8) in fem and (100.0, 12) in fem
