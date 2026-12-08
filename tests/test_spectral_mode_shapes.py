"""Independent spectral mode-shape comparisons against Hermite FEM."""
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "reference"))

from spectral_galerkin_reference import SpectralGalerkinRotatingBeam
from rotating_beam_reference import make_coupled, make_oop
from mode_tracking import (
    assign_modes,
    coupled_modal_data,
    out_of_plane_modal_data,
    expand_coupled_modes,
    expand_out_of_plane_modes,
    interpolate_mode_shapes,
)


def test_coupled_spectral_and_fem_displacement_shapes_match_on_common_grid():
    omega = 100.0
    n_modes = 4
    target = np.linspace(0.0, 1.0, 401)
    spectral = SpectralGalerkinRotatingBeam(omega, order=18)
    spectral_shapes = spectral.coupled_mode_shapes(target, n_modes)
    spectral_matrix = spectral_shapes.reshape(len(target) * 2, n_modes)

    fem = make_coupled(omega, 64)
    _, free_modes, _ = coupled_modal_data(fem, n_modes)
    full = expand_coupled_modes(fem, free_modes)
    x_source = np.linspace(0.0, fem.L, fem.n_nodes)
    fem_fields = interpolate_mode_shapes(x_source, full, target)
    fem_matrix = fem_fields.reshape(len(target), 3, n_modes)[:, :2, :].reshape(
        len(target) * 2, n_modes
    )

    result = assign_modes(spectral_matrix, fem_matrix)
    assert np.all(result["scores"] > 0.98)


def test_out_of_plane_spectral_and_fem_displacement_shapes_match_on_common_grid():
    omega = 100.0
    n_modes = 4
    target = np.linspace(0.0, 1.0, 401)
    spectral = SpectralGalerkinRotatingBeam(omega, order=18)
    spectral_shapes = spectral.out_of_plane_mode_shapes(target, n_modes)
    spectral_matrix = spectral_shapes.reshape(len(target), n_modes)

    fem = make_oop(omega, 64)
    _, free_modes, _ = out_of_plane_modal_data(fem, n_modes)
    full = expand_out_of_plane_modes(fem, free_modes)
    x_source = np.linspace(0.0, fem.L, fem.n_nodes)
    fem_fields = interpolate_mode_shapes(x_source, full, target)
    fem_matrix = fem_fields.reshape(len(target), 2, n_modes)[:, 0, :]

    result = assign_modes(spectral_matrix, fem_matrix)
    assert np.all(result["scores"] > 0.98)
def test_evaluate_supplied_coupled_coefficients_preserves_mode_columns():
    model = SpectralGalerkinRotatingBeam(omega=100.0, order=12)
    target = np.linspace(0.0, 1.0, 31)
    _, coefficients = model.coupled_eigenpairs(n_modes=4, mass_normalize=True)
    expected = model.coupled_mode_shapes(target, n_modes=4, mass_normalize=True)
    actual = model.evaluate_coupled_mode_coefficients(target, coefficients)
    assert actual.shape == expected.shape
    np.testing.assert_allclose(actual, expected, rtol=1e-11, atol=1e-12)
