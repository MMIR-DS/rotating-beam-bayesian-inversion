"""Tests for spectral p-refinement diagnostics."""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
from run_spectral_refinement import (  # noqa: E402
    compare_orders,
    displacement_mac,
)
from spectral_galerkin_reference import BeamParameters  # noqa: E402


def test_complex_displacement_mac_is_phase_invariant():
    reference = np.array([[1.0 + 1.0j], [2.0 - 0.5j]])
    candidate = reference * np.exp(1.2j)
    np.testing.assert_allclose(displacement_mac(reference, candidate), [[1.0]])


def test_p_refinement_compares_both_subsystems_on_common_grid():
    params = BeamParameters(L=1.0, hub_radius=0.0)
    grid = np.linspace(0.0, 1.0, 101)
    for kind in ("coupled", "out_of_plane"):
        rows = compare_orders(kind, 100.0, [8, 10], 3, params, grid, "jacobi", False)
        assert len(rows) == 3
        assert all(row["relative_frequency_change"] >= 0.0 for row in rows)
        assert all(0.0 <= row["displacement_shape_mac"] <= 1.0 + 1e-10
                   for row in rows)
        assert min(row["displacement_shape_mac"] for row in rows) > 0.90


def test_rejected_order_is_reported_and_does_not_break_later_comparison(monkeypatch):
    import run_spectral_refinement as refinement

    def synthetic_data(kind, omega, order, n_modes, parameters, grid, basis_family, mass_normalize):
        if order == 10:
            raise ValueError("synthetic stability-gate rejection")
        return np.array([1.0, 2.0, 3.0]), np.eye(3, dtype=complex)

    monkeypatch.setattr(refinement, "subsystem_data", synthetic_data)
    rows = refinement.compare_orders(
        "coupled", 100.0, [8, 10, 12], 3,
        BeamParameters(), np.linspace(0.0, 1.0, 11), "jacobi", False
    )
    rejected = [row for row in rows if row["status"] == "solver_rejected"]
    compared = [row for row in rows if row["status"] == "compared"]
    assert len(rejected) == 1
    assert all(row["basis_family"] == "jacobi" for row in rows)
    assert rejected[0]["higher_order"] == 10
    assert "synthetic stability-gate rejection" in rejected[0]["failure_reason"]
    assert len(compared) == 3
    assert all(row["lower_order"] == 8 and row["higher_order"] == 12
               for row in compared)
