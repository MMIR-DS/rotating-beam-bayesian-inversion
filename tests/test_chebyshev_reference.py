"""Independent Chebyshev reference tests against analytical and FEM benchmarks."""
import numpy as np
import pytest

from reference.chebyshev_reference import (
    BeamParameters,
    ChebyshevRotatingBeam,
    chebyshev_differentiation,
)
from reference.rotating_beam_reference import (
    exact_cantilever_frequency,
    make_coupled,
    make_oop,
)


def test_chebyshev_nodes_are_ascending_and_derivative_is_exact_for_cubics():
    x, d1, d2, d3, d4 = chebyshev_differentiation(12, 2.0)
    assert np.all(np.diff(x) > 0)
    np.testing.assert_allclose(d1 @ x**3, 3*x**2, atol=2e-11)
    np.testing.assert_allclose(d2 @ x**3, 6*x, atol=2e-10)
    np.testing.assert_allclose(d3 @ x**3, 6.0, atol=2e-9)
    np.testing.assert_allclose(d4 @ x**3, 0.0, atol=2e-8)


@pytest.mark.parametrize("omega", [0.0, 100.0, 300.0])
def test_chebyshev_stationary_and_rotating_frequencies_agree_with_refined_fem(omega):
    spec = ChebyshevRotatingBeam(omega, order=24)
    f_c = spec.coupled_frequencies(4)
    f_w = spec.out_of_plane_frequencies(4)
    fem_c = make_coupled(omega, 64).frequencies(4)
    fem_w = make_oop(omega, 64).frequencies(4)
    np.testing.assert_allclose(f_c, fem_c, rtol=3e-5, atol=2e-5)
    np.testing.assert_allclose(f_w, fem_w, rtol=3e-5, atol=2e-5)


def test_chebyshev_stationary_first_mode_matches_exact_euler_bernoulli():
    p = BeamParameters()
    exact = exact_cantilever_frequency(1, p.E, p.I, p.rho, p.A, p.L)
    spec = ChebyshevRotatingBeam(0.0, order=24, parameters=p)
    np.testing.assert_allclose(spec.coupled_frequencies(1)[0], exact, rtol=2e-8)
    np.testing.assert_allclose(spec.out_of_plane_frequencies(1)[0], exact, rtol=2e-8)


def test_chebyshev_positive_hub_radius_matches_fem():
    p = BeamParameters(hub_radius=0.1)
    spec = ChebyshevRotatingBeam(200.0, order=28, parameters=p)
    fem_c = make_coupled(200.0, 64, hub_radius=0.1).frequencies(4)
    fem_w = make_oop(200.0, 64, hub_radius=0.1).frequencies(4)
    np.testing.assert_allclose(spec.coupled_frequencies(4), fem_c, rtol=5e-5)
    np.testing.assert_allclose(spec.out_of_plane_frequencies(4), fem_w, rtol=5e-5)


def test_chebyshev_rejects_invalid_physical_parameters():
    with pytest.raises(ValueError, match="hub_radius"):
        ChebyshevRotatingBeam(0.0, parameters=BeamParameters(hub_radius=-0.1))
