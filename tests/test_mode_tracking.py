"""Stage 3D tests for full-vector mode tracking and mesh comparison."""
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "reference"))
from mode_tracking import (
    modal_assurance_matrix, assign_modes, align_mode_phase,
    coupled_modal_data, out_of_plane_modal_data,
    expand_coupled_modes, expand_out_of_plane_modes,
    interpolate_mode_shapes,
)
from rotating_beam_reference import make_coupled, make_oop


def test_complex_mac_is_invariant_to_modal_phase():
    reference = np.array([[1.0, 0.0], [0.0, 1.0], [0.2, 0.3]], dtype=complex)
    phase = np.exp(1j * np.array([0.7, -1.2]))
    current = reference[:, ::-1] * phase
    mac = modal_assurance_matrix(reference, current)
    np.testing.assert_allclose(np.max(mac, axis=1), 1.0, atol=1e-12)
    result = assign_modes(reference, current)
    np.testing.assert_array_equal(result["indices"], [1, 0])
    np.testing.assert_allclose(result["scores"], 1.0, atol=1e-12)


def test_mass_weighted_mac_uses_full_vector_and_positive_definite_weight():
    modes = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]])
    weight = np.diag([1.0, 3.0, 2.0])
    mac = modal_assurance_matrix(modes, modes, weight)
    np.testing.assert_allclose(mac, np.eye(2), atol=1e-12)
    # A difference isolated in the axial component must affect the MAC.
    altered = modes.copy()
    altered[2, 0] = 2.0
    assert modal_assurance_matrix(modes, altered, weight)[0, 0] < 1.0


def test_hungarian_assignment_returns_one_to_one_global_matching():
    reference = np.eye(4, dtype=complex)
    current = reference[:, [2, 0, 3, 1]] * np.exp(1j * np.array([0.2, 0.4, -0.8, 1.1]))
    result = assign_modes(reference, current)
    np.testing.assert_array_equal(result["indices"], [1, 3, 0, 2])
    assert len(set(result["indices"])) == 4
    assert np.min(result["scores"]) > 0.999999


def test_phase_alignment_makes_reference_inner_product_real_positive():
    ref = np.array([1.0 + 0j, 0.2 + 0.1j])
    cur = ref * np.exp(1.4j)
    aligned = align_mode_phase(ref, cur)
    assert np.real(np.vdot(ref, aligned)) > 0
    assert abs(np.imag(np.vdot(ref, aligned))) < 1e-12


def test_coupled_modes_include_axial_transverse_and_slope_dofs():
    system = make_coupled(100.0, 10)
    freq, modes, mass = coupled_modal_data(system, 4)
    assert modes.shape == (system.n_dofs - 3, 4)
    assert mass.shape == (system.n_dofs - 3, system.n_dofs - 3)
    expanded = expand_coupled_modes(system, modes)
    assert expanded.shape == (system.n_nodes, 3, 4)
    np.testing.assert_allclose(expanded[0], 0.0)
    assert np.all(np.isfinite(freq))


def test_out_of_plane_modes_include_displacement_and_slope_dofs():
    system = make_oop(100.0, 10)
    freq, modes, mass = out_of_plane_modal_data(system, 4)
    assert modes.shape == (system.n_dofs - 2, 4)
    assert mass.shape == (system.n_dofs - 2, system.n_dofs - 2)
    expanded = expand_out_of_plane_modes(system, modes)
    assert expanded.shape == (system.n_nodes, 2, 4)
    np.testing.assert_allclose(expanded[0], 0.0)
    assert np.all(np.isfinite(freq))


def test_coupled_mode_assignment_tracks_shapes_across_rotation_speed():
    base = make_coupled(0.0, 12)
    rotated = make_coupled(100.0, 12)
    f0, q0, M = coupled_modal_data(base, 5)
    f1, q1, _ = coupled_modal_data(rotated, 5)
    result = assign_modes(q0, q1, weight=M, reference_frequencies=f0,
                          current_frequencies=f1, frequency_weight=0.01)
    assert len(set(result["indices"])) == 5
    assert np.all(result["scores"] > 0.5)


def test_out_of_plane_mode_assignment_tracks_shapes_across_rotation_speed():
    base = make_oop(0.0, 12)
    rotated = make_oop(100.0, 12)
    f0, q0, M = out_of_plane_modal_data(base, 5)
    f1, q1, _ = out_of_plane_modal_data(rotated, 5)
    result = assign_modes(q0, q1, weight=M, reference_frequencies=f0,
                          current_frequencies=f1, frequency_weight=0.01)
    assert len(set(result["indices"])) == 5
    assert np.all(result["scores"] > 0.5)


def test_mesh_interpolation_compares_modes_on_common_physical_grid():
    coarse = make_coupled(100.0, 8)
    fine = make_coupled(100.0, 16)
    _, qc, _ = coupled_modal_data(coarse, 3)
    _, qf, _ = coupled_modal_data(fine, 3)
    xc = np.linspace(0.0, coarse.L, coarse.n_nodes)
    xf = np.linspace(0.0, fine.L, fine.n_nodes)
    target = np.linspace(0.0, coarse.L, 101)
    mc = interpolate_mode_shapes(xc, expand_coupled_modes(coarse, qc), target)
    mf = interpolate_mode_shapes(xf, expand_coupled_modes(fine, qf), target)
    mac = modal_assurance_matrix(mc, mf)
    assert np.all(np.max(mac, axis=1) > 0.98)


def test_oop_mesh_interpolation_compares_modes_on_common_physical_grid():
    coarse = make_oop(100.0, 8)
    fine = make_oop(100.0, 16)
    _, qc, _ = out_of_plane_modal_data(coarse, 3)
    _, qf, _ = out_of_plane_modal_data(fine, 3)
    xc = np.linspace(0.0, coarse.L, coarse.n_nodes)
    xf = np.linspace(0.0, fine.L, fine.n_nodes)
    target = np.linspace(0.0, coarse.L, 101)
    mc = interpolate_mode_shapes(xc, expand_out_of_plane_modes(coarse, qc), target)
    mf = interpolate_mode_shapes(xf, expand_out_of_plane_modes(fine, qf), target)
    mac = modal_assurance_matrix(mc, mf)
    assert np.all(np.max(mac, axis=1) > 0.98)


def test_sequential_coupled_mode_tracking_across_rotation_speed_sweep():
    from mode_tracking import track_mode_sequence
    data = [
        coupled_modal_data(make_coupled(omega, 10), 5)
        for omega in (0.0, 50.0, 100.0, 150.0, 200.0, 300.0)
    ]
    tracked = track_mode_sequence(data)
    assert tracked["frequencies"].shape == (6, 5)
    assert tracked["mac_scores"].shape == (6, 5)
    assert np.all(np.isfinite(tracked["frequencies"]))
    assert np.all(np.isfinite(tracked["mac_scores"]))
    for assignment in tracked["assignments"]:
        assert len(set(assignment)) == 5


def test_sequential_out_of_plane_tracking_across_rotation_speed_sweep():
    from mode_tracking import track_mode_sequence
    data = [
        out_of_plane_modal_data(make_oop(omega, 10), 5)
        for omega in (0.0, 50.0, 100.0, 150.0, 200.0, 300.0)
    ]
    tracked = track_mode_sequence(data)
    assert tracked["frequencies"].shape == (6, 5)
    assert tracked["mac_scores"].shape == (6, 5)
    assert np.all(np.isfinite(tracked["frequencies"]))
    assert np.all(np.isfinite(tracked["mac_scores"]))
    for assignment in tracked["assignments"]:
        assert len(set(assignment)) == 5
