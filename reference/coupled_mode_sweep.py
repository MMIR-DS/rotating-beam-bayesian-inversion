"""Mass-weighted MAC tracking for the dimensionless coupled axial/chordwise QEP."""
from __future__ import annotations

import numpy as np
from scipy.linalg import eig
from scipy.optimize import linear_sum_assignment

from reference.dimensionless_rotating_beam import DimensionlessRotatingBeam
from reference.mode_tracking import modal_assurance_matrix


def _spectrum(model, n_modes):
    M, C, K = model.coupled_matrices()
    left, right = model._state_pencil(M, C, K)
    values, vectors = eig(left, right, right=True)
    positive = np.flatnonzero(np.isfinite(values) & (values.imag > 1e-10))
    positive = positive[np.argsort(values[positive].imag)]
    if len(positive) < n_modes:
        raise ValueError("Insufficient positive-frequency modes")
    positive = positive[:n_modes]
    roots = values[positive]
    scaled_real = np.abs(roots.real) / np.maximum(1.0, np.abs(roots))
    if np.max(scaled_real) > 2e-7:
        raise ValueError(
            f"Coupled QEP real-part gate failed: {np.max(scaled_real):.3e}"
        )
    q = vectors[:M.shape[0], positive]
    modal_mass = np.real(np.diag(q.conj().T @ M @ q))
    if np.any(modal_mass <= 0):
        raise ValueError("Nonpositive modal mass")
    q = q / np.sqrt(modal_mass)[None, :]
    return roots.imag, q, M, scaled_real


def _polarization(q, M):
    n = q.shape[0] // 2
    Mu, Mv = M[:n, :n], M[n:, n:]
    axial = np.real(np.einsum("ij,ij->j", q[:n].conj(), Mu @ q[:n]))
    bending = np.real(np.einsum("ij,ij->j", q[n:].conj(), Mv @ q[n:]))
    total = np.maximum(axial + bending, np.finfo(float).tiny)
    return axial / total, bending / total


def run_dimensionless_coupled_sweep(
    alpha,
    hub_radius_ratio,
    max_speed_ratio=30.0,
    speed_step=0.5,
    order=16,
    basis_family="legendre",
    n_modes=6,
):
    """Track modes from zero speed; stop and report the first rejected QEP point."""
    if alpha <= 0 or hub_radius_ratio < 0:
        raise ValueError("alpha must be positive and hub-radius ratio nonnegative")
    if max_speed_ratio <= 0 or speed_step <= 0:
        raise ValueError("speed range and step must be positive")
    if n_modes < 4:
        raise ValueError("at least four modes are required for the veering comparison")

    # alpha = sqrt(A*L**2/I), matching the common rotating-beam slenderness.
    from reference.spectral_galerkin_reference import BeamParameters
    base = BeamParameters()
    parameters = BeamParameters(
        E=base.E,
        A=base.A,
        I=base.A * base.L**2 / float(alpha)**2,
        rho=base.rho,
        L=base.L,
        hub_radius=float(hub_radius_ratio) * base.L,
    )
    reference_model = DimensionlessRotatingBeam(
        0.0, order, parameters, basis_family=basis_family
    )
    omega_ref = reference_model.scales.omega_ref
    ratios = np.arange(0.0, max_speed_ratio + 0.5 * speed_step, speed_step)

    rows = []
    previous_modes = None
    previous_mass = None
    min_gap = (float("inf"), None)
    min_mac = 1.0
    accepted = 0
    rejected = None

    for ratio in ratios:
        omega = float(ratio) * omega_ref
        model = DimensionlessRotatingBeam(
            omega, order, parameters, basis_family=basis_family
        )
        try:
            frequencies, raw_modes, M, scaled_real = _spectrum(model, n_modes)
        except ValueError as exc:
            rejected = {
                "dimensionless_speed": float(ratio),
                "physical_speed_rad_s": float(omega),
                "reason": str(exc),
            }
            break

        if previous_modes is None:
            tracked_modes = raw_modes
            tracked_frequencies = frequencies
            mac_scores = np.ones(n_modes)
            raw_assignment = np.arange(n_modes)
        else:
            mac = modal_assurance_matrix(previous_modes, raw_modes, weight=previous_mass)
            rr, cc = linear_sum_assignment(1.0 - mac)
            raw_assignment = np.empty(n_modes, dtype=int)
            raw_assignment[rr] = cc
            mac_scores = mac[np.arange(n_modes), raw_assignment]
            tracked_modes = raw_modes[:, raw_assignment]
            tracked_frequencies = frequencies[raw_assignment]
            min_mac = min(min_mac, float(np.min(mac_scores)))

        axial_fraction, bending_fraction = _polarization(tracked_modes, M)
        gap_34 = abs(tracked_frequencies[2] - tracked_frequencies[3]) / min(
            tracked_frequencies[2], tracked_frequencies[3]
        )
        if gap_34 < min_gap[0]:
            min_gap = (float(gap_34), float(ratio))

        for j in range(n_modes):
            rows.append({
                "dimensionless_speed": float(ratio),
                "physical_speed_rad_s": float(omega),
                "mode_track": j + 1,
                "raw_frequency_order": int(raw_assignment[j] + 1),
                "frequency_dimensionless": float(tracked_frequencies[j]),
                "frequency_rad_s": float(tracked_frequencies[j] * omega_ref),
                "axial_mass_fraction": float(axial_fraction[j]),
                "bending_mass_fraction": float(bending_fraction[j]),
                "transition_mac": float(mac_scores[j]),
                "relative_gap_track3_track4": float(gap_34),
                "max_scaled_real_part_selected": float(np.max(scaled_real)),
            })
        previous_modes = tracked_modes
        previous_mass = M
        accepted += 1

    summary = {
        "alpha_slenderness": float(alpha),
        "hub_radius_ratio": float(hub_radius_ratio),
        "spectral_order": int(order),
        "basis_family": basis_family,
        "reference_frequency_rad_s": float(omega_ref),
        "requested_max_dimensionless_speed": float(max_speed_ratio),
        "speed_step": float(speed_step),
        "n_modes": int(n_modes),
        "accepted_speed_points": accepted,
        "last_accepted_dimensionless_speed": float(ratios[accepted - 1]) if accepted else None,
        "minimum_transition_mac": float(min_mac) if accepted > 1 else None,
        "minimum_relative_gap_tracks_3_4": min_gap[0] if min_gap[1] is not None else None,
        "minimum_gap_at_dimensionless_speed": min_gap[1],
        "rejected_point": rejected,
        "interpretation": (
            "Modes are tracked by mass-weighted complex MAC, not by sorting frequencies "
            "at every speed. Tracks 3 and 4 are monitored because the Yoo–Shin benchmark "
            "reports a stretching/chordwise veering interaction. The exact veering speed "
            "depends on slenderness and hub-radius ratio. A rejected point is retained; "
            "no stability gate is relaxed."
        ),
    }
    return rows, summary
