import numpy as np
from scipy.optimize import brentq

from reference.spectral_galerkin_reference import BeamParameters
from reference.dimensionless_rotating_beam import DimensionlessRotatingBeam
from reference.taylor_characteristic import (
    characteristic_determinant,
    characteristic_matrix,
)


def _reference_case():
    parameters = BeamParameters(hub_radius=0.1)
    omega_ref = np.sqrt(
        parameters.E * parameters.I
        / (parameters.rho * parameters.A * parameters.L**4)
    )
    omega_bar = 5.0
    model = DimensionlessRotatingBeam(
        omega=omega_bar * omega_ref,
        order=16,
        parameters=parameters,
    )
    frequencies = model.coupled_dimensionless_frequencies(n_modes=4)
    alpha = np.sqrt(parameters.A * parameters.L**2 / parameters.I)
    hub_ratio = parameters.hub_radius / parameters.L
    return frequencies, alpha, omega_bar, hub_ratio


def _root_near(reference, alpha, omega_bar, hub_ratio, n_terms):
    function = lambda nu: characteristic_determinant(
        nu, omega_bar, alpha, hub_ratio, n_terms=n_terms
    )
    lower = reference * (1.0 - 1e-3)
    upper = reference * (1.0 + 1e-3)
    return brentq(function, lower, upper, xtol=1e-13)


def test_characteristic_boundary_matrix_is_three_by_three():
    frequencies, alpha, omega_bar, hub_ratio = _reference_case()
    matrix = characteristic_matrix(
        frequencies[0], omega_bar, alpha, hub_ratio, n_terms=50
    )
    assert matrix.shape == (3, 3)
    assert np.all(np.isfinite(matrix))


def test_taylor_determinant_roots_match_independent_spectral_galerkin():
    frequencies, alpha, omega_bar, hub_ratio = _reference_case()
    roots = np.array([
        _root_near(reference, alpha, omega_bar, hub_ratio, n_terms=50)
        for reference in frequencies
    ])
    np.testing.assert_allclose(roots, frequencies, rtol=2e-9, atol=1e-9)


def test_taylor_truncation_converges_for_first_four_coupled_modes():
    frequencies, alpha, omega_bar, hub_ratio = _reference_case()
    roots = {
        n_terms: np.array([
            _root_near(reference, alpha, omega_bar, hub_ratio, n_terms)
            for reference in frequencies
        ])
        for n_terms in (40, 50, 60)
    }
    relative_50_to_60 = np.abs(roots[50] - roots[60]) / frequencies
    relative_40_to_50 = np.abs(roots[40] - roots[50]) / frequencies
    assert np.max(relative_50_to_60) < 1e-9
    assert np.max(relative_40_to_50) < 1e-8
