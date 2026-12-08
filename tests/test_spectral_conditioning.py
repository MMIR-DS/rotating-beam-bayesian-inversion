"""Tests for coupled spectral conditioning diagnostics."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
from run_spectral_conditioning import diagnose_case  # noqa: E402
from spectral_galerkin_reference import BeamParameters  # noqa: E402


def test_conditioning_diagnostic_reports_gate_and_residual_metrics():
    row = diagnose_case(
        omega=100.0,
        order=8,
        n_modes=3,
        parameters=BeamParameters(),
    )
    assert row["max_scaled_real_part"] >= 0.0
    assert row["max_normalized_qep_residual"] >= 0.0
    assert row["mass_condition_raw"] >= 1.0
    assert row["mass_condition_diagonally_scaled"] >= 1.0
    assert row["max_relative_frequency_change_on_quadrature_doubling"] >= 0.0
