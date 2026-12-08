"""Low-speed Southwell coefficient extraction with explicit mode tracking."""
from __future__ import annotations

import numpy as np
from scipy.linalg import eig
from scipy.optimize import linear_sum_assignment

from reference.dimensionless_rotating_beam import DimensionlessRotatingBeam


def _coupled_spectrum(model, include_gyro=True, include_softening=True, n_modes=6):
    M, C, K = model.coupled_matrices()
    if not include_gyro:
        C = np.zeros_like(C)
    if not include_softening:
        # The recovered coupled stiffness contains -Omega_bar**2 * M.
        # Add it back to construct the controlled no-softening variant.
        K = K + model.omega_bar**2 * M
    left, right = model._state_pencil(M, C, K)
    values, vectors = eig(left, right, right=True)
    selected = np.flatnonzero(np.isfinite(values) & (values.imag > 1e-10))
    selected = selected[np.argsort(values[selected].imag)][:n_modes]
    if len(selected) < n_modes:
        raise ValueError("Insufficient positive-frequency coupled modes")
    roots = values[selected]
    scaled_real = np.abs(roots.real) / np.maximum(1.0, np.abs(roots))
    if np.max(scaled_real) > 2e-7:
        raise ValueError("Coupled Southwell solve failed the real-part gate")
    q = vectors[:M.shape[0], selected]
    return roots.imag, q, M


def _mass_normalize_modes(q, M):
    norms = np.real(np.einsum("ij,ij->j", q.conj(), M @ q))
    if np.any(norms <= 0):
        raise ValueError("Nonpositive modal mass encountered")
    return q / np.sqrt(norms)[None, :]


def _bending_participation(q, M):
    n = q.shape[0] // 2
    Mv = M[n:, n:]
    axial_energy = np.real(np.einsum("ij,ij->j", q[:n].conj(), M[:n, :n] @ q[:n]))
    bending_energy = np.real(np.einsum("ij,ij->j", q[n:].conj(), Mv @ q[n:]))
    return bending_energy / np.maximum(
        axial_energy + bending_energy, np.finfo(float).tiny
    )


def track_first_inplane_bending_branch(
    speed_ratios, order=16, basis_family="legendre",
    parameters=None, include_gyro=True, include_softening=True, n_modes=6,
):
    """Track the lowest in-plane bending-dominated branch by mass-weighted MAC."""
    frequencies = []
    previous_q = None
    branch_index = None
    for ratio in speed_ratios:
        # omega_physical is set so that the dimensionless speed is exactly ratio.
        probe = DimensionlessRotatingBeam(
            0.0, order=order, parameters=parameters, basis_family=basis_family
        )
        omega = float(ratio) * probe.scales.omega_ref
        model = DimensionlessRotatingBeam(
            omega, order=order, parameters=parameters, basis_family=basis_family
        )
        current_f, current_q, M = _coupled_spectrum(
            model, include_gyro, include_softening, n_modes
        )
        current_q = _mass_normalize_modes(current_q, M)
        if previous_q is None:
            participation = _bending_participation(current_q, M)
            candidates = np.flatnonzero(participation > 0.5)
            if len(candidates) == 0:
                branch_index = int(np.argmax(participation))
            else:
                branch_index = int(candidates[np.argmin(current_f[candidates])])
            ordered_q = current_q
            ordered_f = current_f
        else:
            mac = np.abs(previous_q.conj().T @ M @ current_q) ** 2
            mac = np.clip(mac, 0.0, 1.0)
            row, col = linear_sum_assignment(1.0 - mac)
            mapping = np.empty(n_modes, dtype=int)
            mapping[row] = col
            ordered_q = current_q[:, mapping]
            ordered_f = current_f[mapping]
        frequencies.append(float(ordered_f[branch_index]))
        previous_q = ordered_q
    return np.asarray(frequencies)


def fit_southwell(speed_ratios, dimensionless_frequencies, max_speed_ratio):
    """Fit omega_bar**2 = intercept + S*Omega_bar**2 over a low-speed window."""
    x_all = np.asarray(speed_ratios, dtype=float) ** 2
    y_all = np.asarray(dimensionless_frequencies, dtype=float) ** 2
    mask = x_all <= float(max_speed_ratio) ** 2 + 1e-15
    x, y = x_all[mask], y_all[mask]
    if len(x) < 3:
        raise ValueError("At least three points are required for a Southwell fit")
    slope, intercept = np.polyfit(x, y, 1)
    predicted = intercept + slope * x
    ss_res = float(np.sum((y - predicted) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r_squared = 1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0
    return {
        "southwell_coefficient": float(slope),
        "intercept_dimensionless_frequency_squared": float(intercept),
        "r_squared": float(r_squared),
        "fit_points": int(len(x)),
        "fit_max_dimensionless_speed": float(max_speed_ratio),
    }


def run_southwell_study(
    order=16,
    basis_family="legendre",
    speed_ratios=None,
    parameters=None,
    fit_windows=(0.05, 0.1, 0.2),
):
    if speed_ratios is None:
        speed_ratios = (0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.075, 0.1, 0.15, 0.2)
    speed_ratios = np.asarray(speed_ratios, dtype=float)
    if speed_ratios.ndim != 1 or len(speed_ratios) < 3:
        raise ValueError("speed_ratios must contain at least three values")
    if np.any(speed_ratios < 0) or np.any(np.diff(speed_ratios) <= 0):
        raise ValueError("speed_ratios must be nonnegative and strictly increasing")

    base = DimensionlessRotatingBeam(
        0.0, order=order, parameters=parameters, basis_family=basis_family
    )
    omega_ref = base.scales.omega_ref
    physical_speeds = speed_ratios * omega_ref

    flap_frequencies = []
    for ratio in speed_ratios:
        model = DimensionlessRotatingBeam(
            ratio * omega_ref, order, parameters, basis_family=basis_family
        )
        flap_frequencies.append(model.out_of_plane_dimensionless_frequencies(1)[0])
    flap_frequencies = np.asarray(flap_frequencies)

    branches = {
        "out_of_plane_flap_first": flap_frequencies,
        "inplane_bending_without_gyro": track_first_inplane_bending_branch(
            speed_ratios, order, basis_family, parameters,
            include_gyro=False, include_softening=True,
        ),
        "coupled_inplane_with_minus_omega2M": track_first_inplane_bending_branch(
            speed_ratios, order, basis_family, parameters,
            include_gyro=True, include_softening=True,
        ),
        "coupled_inplane_without_minus_omega2M": track_first_inplane_bending_branch(
            speed_ratios, order, basis_family, parameters,
            include_gyro=True, include_softening=False,
        ),
    }

    fits = []
    for branch, values in branches.items():
        for window in fit_windows:
            fit = fit_southwell(speed_ratios, values, window)
            fits.append({
                "basis_family": basis_family,
                "spectral_order": int(order),
                "branch": branch,
                **fit,
            })

    sweep_rows = []
    for i, ratio in enumerate(speed_ratios):
        row = {
            "dimensionless_speed": float(ratio),
            "physical_speed_rad_s": float(physical_speeds[i]),
        }
        row.update({name: float(values[i]) for name, values in branches.items()})
        sweep_rows.append(row)
    return {
        "basis_family": basis_family,
        "spectral_order": int(order),
        "reference_frequency_rad_s": float(omega_ref),
        "hub_radius_ratio": float(base.scales.hub_radius_ratio),
        "axial_to_bending_stiffness_ratio": float(base.scales.axial_to_bending),
        "speed_ratios": speed_ratios.tolist(),
        "sweep": sweep_rows,
        "fits": fits,
        "interpretation": (
            "Southwell coefficients are low-speed slopes of dimensionless "
            "frequency squared against dimensionless rotation speed squared. "
            "Coupled and uncoupled in-plane branches and the -Omega_bar^2*M "
            "softening term are reported separately. A fitted coefficient is "
            "configuration- and branch-specific, not a universal constant."
        ),
    }
