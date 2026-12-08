"""Tests for the dimensionless Hermite-FEM conditioning diagnostic."""
import numpy as np

from analysis.run_dimensionless_fem_solver_diagnostics import (
    dimensionless_fem_matrices,
    _solve_qep,
)
from reference.rotating_beam_reference import make_coupled
from reference.spectral_galerkin_reference import BeamParameters


def test_dimensionless_fem_coordinate_scaling_preserves_generalized_spectrum():
    p = BeamParameters()
    system = make_coupled(
        100.0, 8, hub_radius=p.hub_radius,
        E=p.E, A=p.A, I=p.I, rho=p.rho, L=p.L,
    )
    M, C, K = system.assemble()
    M, C, K = system.apply_bc(M, C, K)
    Mb, Cb, Kb, omega_ref, _ = dimensionless_fem_matrices(system, p)

    dimensional = _solve_qep(M, C, K, "generalized-qep")
    dimensionless = _solve_qep(Mb, Cb, Kb, "generalized-qep")
    f_dimensional = np.asarray(dimensional["frequencies"])
    f_scaled = np.asarray(dimensionless["frequencies"]) * omega_ref
    assert np.allclose(f_dimensional, f_scaled, rtol=2e-7, atol=1e-7)


def test_dimensionless_state_space_and_generalized_qep_agree_on_small_mesh():
    p = BeamParameters()
    system = make_coupled(
        100.0, 6, hub_radius=p.hub_radius,
        E=p.E, A=p.A, I=p.I, rho=p.rho, L=p.L,
    )
    Mb, Cb, Kb, omega_ref, _ = dimensionless_fem_matrices(system, p)
    qep = _solve_qep(Mb, Cb, Kb, "generalized-qep")
    state = _solve_qep(Mb, Cb, Kb, "state-space")
    assert np.allclose(qep["frequencies"], state["frequencies"], rtol=1e-8, atol=1e-9)
    assert np.isfinite(omega_ref)
