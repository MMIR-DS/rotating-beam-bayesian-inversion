"""Tests for reproducible speed-sweep diagnostics."""
import numpy as np
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
from run_mode_sweep import minimum_relative_frequency_gap, assignment_margin_rows
from mode_tracking import track_mode_sequence


def test_minimum_relative_frequency_gap_reports_closest_pair():
    frequencies = np.array([
        [100.0, 200.0, 400.0],
        [110.0, 150.0, 400.0],
    ])
    gap, step, mode_a, mode_b = minimum_relative_frequency_gap(frequencies)
    assert step == 1
    assert {mode_a, mode_b} == {2, 3}
    np.testing.assert_allclose(gap, 250.0 / 150.0)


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
