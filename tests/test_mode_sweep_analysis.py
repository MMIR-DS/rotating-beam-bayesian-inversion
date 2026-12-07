"""Tests for reproducible speed-sweep diagnostics."""
import numpy as np
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
from run_mode_sweep import (
    minimum_relative_frequency_gap,
    assignment_margin_rows,
    run_speed_sweep,
    run_mesh_convergence,
)
from mode_tracking import track_mode_sequence


def test_minimum_relative_frequency_gap_reports_closest_pair():
    frequencies = np.array([
        [100.0, 200.0, 400.0],
        [110.0, 150.0, 400.0],
    ])
    gap, step, mode_a, mode_b = minimum_relative_frequency_gap(frequencies)
    assert step == 1
    assert {mode_a, mode_b} == {1, 2}
    np.testing.assert_allclose(gap, 40.0 / 110.0)


def test_assignment_margin_diagnostics_are_high_for_unambiguous_modes():
    q = np.eye(4, dtype=complex)
    data = [
        (np.array([10., 20., 30., 40.]), q, np.eye(4)),
        (np.array([11., 21., 31., 41.]), q, np.eye(4)),
    ]
    tracked = track_mode_sequence(data)
    rows = assignment_margin_rows(data, tracked)
    assert len(rows) == 4
    assert min(row["assigned_mac"] for row in rows) > 0.999999
    assert min(row["best_vs_second_mac_margin"] for row in rows) > 0.999999


def test_coupled_and_out_of_plane_speed_sweep_analysis_smoke():
    speeds = [0.0, 25.0, 50.0]
    for subsystem in ("coupled", "out_of_plane"):
        rows, summary = run_speed_sweep(subsystem, speeds, 6, 3, 0.0)
        assert len(rows) == len(speeds) * 3
        assert summary["n_speed_points"] == 3
        assert summary["minimum_transition_mac"] > 0.5
        assert summary["minimum_best_vs_second_mac_margin"] > 0.0


def test_mesh_convergence_analysis_smoke_for_both_subsystems():
    for subsystem in ("coupled", "out_of_plane"):
        rows = run_mesh_convergence(subsystem, [0.0], [4, 8], 3, 0.0)
        assert len(rows) == 2 * 3
        fine_rows = [row for row in rows if row["n_elements"] == 8]
        assert all(row["relative_frequency_error_vs_reference"] == 0.0 for row in fine_rows)
        coarse_rows = [row for row in rows if row["n_elements"] == 4]
        assert all(row["displacement_shape_mac_vs_reference"] > 0.9 for row in coarse_rows)
