"""Tests for dimensionless formulation and exact polynomial quadrature."""
import numpy as np
import pytest

from reference.spectral_galerkin_reference import (
    BeamParameters,
    SpectralGalerkinRotatingBeam,
)
from reference.dimensionless_rotating_beam import (
    DimensionlessRotatingBeam,
    DimensionlessScales,
)


@pytest.mark.parametrize("basis", ["legendre", "jacobi"])
@pytest.mark.parametrize("order", [8, 12, 16, 20])
def test_polynomial_matrices_are_invariant_to_quadrature_increase(basis, order):
    # p+3 Gauss points exactly integrate the polynomial products in these
    # weak-form matrices; the larger rule is an independent assembly check.
    n_low = order + 3
    n_high = 2 * order + 6
    low = DimensionlessRotatingBeam(
        0.65, order, quadrature_order=n_low, basis_family=basis
    )
    high = DimensionlessRotatingBeam(
        0.65, order, quadrature_order=n_high, basis_family=basis
    )
    for low_matrix, high_matrix in zip(
        (*low.coupled_matrices(), *low.out_of_plane_matrices()),
        (*high.coupled_matrices(), *high.out_of_plane_matrices()),
    ):
        np.testing.assert_allclose(low_matrix, high_matrix, rtol=2e-12, atol=2e-12)


@pytest.mark.parametrize("omega", [0.0, 100.0, 300.0])
@pytest.mark.parametrize("basis", ["legendre", "jacobi"])
def test_dimensionless_matrices_match_scaled_dimensional_matrices(omega, basis):
    parameters = BeamParameters(hub_radius=0.08)
    dimensional = SpectralGalerkinRotatingBeam(
        omega, order=12, parameters=parameters, basis_family=basis
    )
    dimensionless = DimensionlessRotatingBeam(
        omega, order=12, parameters=parameters, basis_family=basis
    )
    rho_a = parameters.rho * parameters.A
    length = parameters.L
    omega_ref = DimensionlessScales.from_parameters(parameters).omega_ref

    Md, Cd, Kd = dimensional.coupled_matrices()
    Mb, Cb, Kb = dimensionless.coupled_matrices()
    np.testing.assert_allclose(Md / (rho_a * length), Mb, rtol=3e-12, atol=3e-12)
    np.testing.assert_allclose(
        Cd / (rho_a * length * omega_ref), Cb, rtol=3e-12, atol=3e-12
    )
    np.testing.assert_allclose(
        Kd / (rho_a * length * omega_ref**2), Kb, rtol=3e-12, atol=3e-12
    )

    Mwd, Kwd = dimensional.out_of_plane_matrices()
    Mwb, Kwb = dimensionless.out_of_plane_matrices()
    np.testing.assert_allclose(Mwd / (rho_a * length), Mwb, rtol=3e-12, atol=3e-12)
    np.testing.assert_allclose(
        Kwd / (rho_a * length * omega_ref**2), Kwb, rtol=3e-12, atol=3e-12
    )


def test_common_scaling_of_youngs_modulus_and_density_preserves_frequencies():
    base = BeamParameters()
    scaled = BeamParameters(
        E=7.0 * base.E, A=base.A, I=base.I,
        rho=7.0 * base.rho, L=base.L, hub_radius=base.hub_radius,
    )
    base_scales = DimensionlessScales.from_parameters(base)
    scaled_scales = DimensionlessScales.from_parameters(scaled)
    assert base_scales.omega_ref == pytest.approx(scaled_scales.omega_ref)
    assert base_scales.axial_to_bending == pytest.approx(
        scaled_scales.axial_to_bending
    )
    for omega in (0.0, 100.0, 300.0):
        f0 = DimensionlessRotatingBeam(omega, 12, base)
        f1 = DimensionlessRotatingBeam(omega, 12, scaled)
        np.testing.assert_allclose(f0.coupled_frequencies(4), f1.coupled_frequencies(4))
        np.testing.assert_allclose(f0.out_of_plane_frequencies(4), f1.out_of_plane_frequencies(4))
