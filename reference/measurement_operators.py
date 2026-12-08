"""Point-displacement measurement operators for branch-tracked mode shapes.

This module evaluates mass-normalized coupled [u,v] modal fields at candidate
beam locations. Each field component is normalized by its own spatial L2 norm,
removing arbitrary modal amplitude while preserving complex phase. It is a
theoretical modal-shape observation model, not a calibrated sensor model.
"""
from __future__ import annotations

import numpy as np
from scipy.integrate import trapezoid

from reference.branch_identifiability import (
    _mass_polarization,
    _match_parameter_family,
    track_coupled_branches,
)
from reference.identifiability import DimensionlessParameterization
from reference.mode_tracking import align_mode_phase
from reference.spectral_galerkin_reference import SpectralGalerkinRotatingBeam


def align_parameter_tracks(baseline, candidate):
    """Reorder candidate tracks to baseline branch labels and align global phase."""
    mapping, _, _ = _match_parameter_family(baseline, candidate)
    aligned_modes = candidate["modes"][:, :, mapping].copy()
    mass = baseline["mass_matrix"]
    for branch in range(aligned_modes.shape[2]):
        reference = baseline["modes"][0, :, branch]
        current = aligned_modes[0, :, branch]
        inner = np.vdot(reference, mass @ current)
        phase = 1.0 + 0.0j if abs(inner) == 0 else np.exp(-1j * np.angle(inner))
        aligned_modes[:, :, branch] *= phase
    result = dict(candidate)
    result["modes"] = aligned_modes
    return result


def evaluate_branch_shape_observations(
    theta,
    target_speeds,
    tracking_grid,
    sensor_positions,
    order=16,
    n_modes=6,
    tracks=None,
):
    """Evaluate normalized complex u/v shapes for persistent branches.

    Returns shape values with dimensions (target_speed, sensor, component,
    branch), where component 0 is axial u and component 1 is in-plane bending v.
    Sensor positions and tracking speeds are dimensionless x/L and Omega_bar.
    """
    x = np.asarray(sensor_positions, dtype=float)
    targets = np.asarray(target_speeds, dtype=float)
    grid = np.asarray(tracking_grid, dtype=float)
    if x.ndim != 1 or x.size == 0 or np.any(~np.isfinite(x)):
        raise ValueError("sensor_positions must be a nonempty finite vector")
    if np.any(x <= 0.0) or np.any(x >= 1.0):
        raise ValueError("sensor positions must lie strictly inside (0,1)")
    if targets.ndim != 1 or np.any(targets < 0) or np.any(~np.isfinite(targets)):
        raise ValueError("target_speeds must be a finite nonnegative vector")
    if grid.ndim != 1 or grid.size < 2 or np.any(np.diff(grid) <= 0):
        raise ValueError("tracking_grid must be strictly increasing")
    if not np.isclose(grid[0], 0.0):
        raise ValueError("tracking_grid must start at zero")
    indices = []
    for speed in targets:
        matches = np.flatnonzero(np.isclose(grid, speed, atol=1e-10, rtol=0.0))
        if matches.size != 1:
            raise ValueError(f"target speed {speed} must occur once in tracking_grid")
        indices.append(int(matches[0]))

    parameters = DimensionlessParameterization.from_vector(theta)
    parameters.validate()
    if tracks is None:
        tracks = track_coupled_branches(
            theta, grid, order=order, n_modes=n_modes, basis_family="legendre"
        )
    dense_x = np.linspace(0.0, 1.0, 401)
    dense_values = np.empty((len(targets), len(dense_x), 2, n_modes), dtype=complex)
    sensor_values = np.empty((len(targets), len(x), 2, n_modes), dtype=complex)

    for row, (speed, grid_index) in enumerate(zip(targets, indices)):
        model = SpectralGalerkinRotatingBeam(
            omega=float(speed * parameters.omega_b),
            order=order,
            parameters=parameters.beam_parameters(),
            basis_family="legendre",
        )
        coefficients = tracks["modes"][grid_index]
        dense = model.evaluate_coupled_mode_coefficients(dense_x, coefficients)
        sampled = model.evaluate_coupled_mode_coefficients(x, coefficients)
        for component in range(2):
            norms = np.sqrt(trapezoid(np.abs(dense[:, component, :])**2,
                                   dense_x, axis=0))
            valid = norms > 1e-12
            dense_values[row, :, component, :] = 0.0
            sensor_values[row, :, component, :] = 0.0
            dense_values[row, :, component, :][:, valid] = (
                dense[:, component, :][:, valid] / norms[None, valid]
            )
            sensor_values[row, :, component, :][:, valid] = (
                sampled[:, component, :][:, valid] / norms[None, valid]
            )

    axial_fraction, bending_fraction = _mass_polarization(
        tracks["modes"][indices], tracks["mass_matrix"]
    )
    return {
        "tracks": tracks,
        "sensor_values": sensor_values,
        "dense_values": dense_values,
        "axial_mass_fraction": axial_fraction,
        "bending_mass_fraction": bending_fraction,
    }


def shape_feature_vector(shape_values, branches, component_by_branch):
    """Flatten selected complex sensor samples as real then imaginary features."""
    selected = []
    for branch in branches:
        component = int(component_by_branch[branch])
        selected.append(shape_values[:, :, component, branch].reshape(-1))
    if not selected:
        return np.empty(0, dtype=float)
    values = np.concatenate(selected)
    return np.concatenate((values.real, values.imag))
