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
        rows = compare_orders(kind, 100.0, [8, 10], 3, params, grid)
        assert len(rows) == 3
        assert all(row["relative_frequency_change"] >= 0.0 for row in rows)
        assert all(0.0 <= row["displacement_shape_mac"] <= 1.0 + 1e-10
                   for row in rows)
        assert min(row["displacement_shape_mac"] for row in rows) > 0.90
