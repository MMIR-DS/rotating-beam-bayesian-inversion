"""Mode-shape comparison and assignment for rotating-beam modal data.

The coupled system retains complete axial, transverse and slope DOFs.
MAC is invariant to arbitrary complex modal phase. Hungarian assignment
maximizes total MAC, avoiding order-dependent greedy matching.
"""
from __future__ import annotations
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.linalg import eig, eigh

def modal_assurance_matrix(reference_modes, current_modes, weight=None):
    """Return complex, optionally mass-weighted MAC for column-wise modes."""
    ref = np.asarray(reference_modes, dtype=complex)
    cur = np.asarray(current_modes, dtype=complex)
    if ref.ndim != 2 or cur.ndim != 2 or ref.shape[0] != cur.shape[0]:
        raise ValueError("Mode matrices must be 2-D with equal DOF dimensions.")
    if weight is None:
        cross = ref.conj().T @ cur
        norm_ref = np.sum(ref.conj() * ref, axis=0).real
        norm_cur = np.sum(cur.conj() * cur, axis=0).real
    else:
        W = np.asarray(weight)
        if W.shape != (ref.shape[0], ref.shape[0]):
            raise ValueError("Weight matrix shape must match modal DOF dimension.")
        cross = ref.conj().T @ W @ cur
        norm_ref = np.diag(ref.conj().T @ W @ ref).real
        norm_cur = np.diag(cur.conj().T @ W @ cur).real
    denom = np.outer(norm_ref, norm_cur)
    mac = np.zeros_like(np.abs(cross) ** 2, dtype=float)
    valid = denom > np.finfo(float).tiny
    mac[valid] = np.abs(cross[valid]) ** 2 / denom[valid]
    return np.clip(mac, 0.0, 1.0)

def assign_modes(reference_modes, current_modes, weight=None,
                 reference_frequencies=None, current_frequencies=None,
                 frequency_weight=0.0):
    """Assign current modes to reference modes by global maximum MAC."""
    mac = modal_assurance_matrix(reference_modes, current_modes, weight)
    cost = 1.0 - mac
    if frequency_weight:
        if reference_frequencies is None or current_frequencies is None:
            raise ValueError("Both frequency arrays are required for frequency weighting.")
        fr = np.asarray(reference_frequencies, dtype=float)
        fc = np.asarray(current_frequencies, dtype=float)
        if len(fr) != mac.shape[0] or len(fc) != mac.shape[1] or np.any(fr <= 0) or np.any(fc <= 0):
            raise ValueError("Frequency arrays must be positive and match mode counts.")
        cost = cost + float(frequency_weight) * np.abs(np.log(fr[:, None] / fc[None, :]))
    rows, cols = linear_sum_assignment(cost)
    indices = np.full(mac.shape[0], -1, dtype=int)
    scores = np.zeros(mac.shape[0], dtype=float)
    indices[rows] = cols
    scores[rows] = mac[rows, cols]
    return {"indices": indices, "scores": scores, "mac_matrix": mac}

def align_mode_phase(reference_mode, current_mode, weight=None):
    """Rotate a complex mode's arbitrary phase to align with a reference."""
    ref = np.asarray(reference_mode, dtype=complex)
    cur = np.asarray(current_mode, dtype=complex)
    inner = np.vdot(ref, cur) if weight is None else np.vdot(ref, np.asarray(weight) @ cur)
    if abs(inner) <= np.finfo(float).tiny:
        return cur.copy()
    return cur * np.exp(-1j * np.angle(inner))

def coupled_modal_data(system, n_modes=6):
    """Extract positive-frequency coupled modes using all free axial/transverse/slope DOFs."""
    system.eigenvalues()  # enforce solver spectral-quality gates
    M, G, K = system.assemble()
    M, G, K = system.apply_bc(M, G, K)
    n = M.shape[0]
    Z = np.zeros((n, n))
    I = np.eye(n)
    state = np.block([[Z, I], [-np.linalg.solve(M, K), -np.linalg.solve(M, G)]])
    values, vectors = eig(state, right=True)
    positive = np.flatnonzero(values.imag > 0)
    order = positive[np.argsort(values.imag[positive])][:n_modes]
    return values[order].imag, vectors[:n, order], M

def out_of_plane_modal_data(system, n_modes=6):
    """Extract out-of-plane modes using all free displacement/slope DOFs."""
    M, K = system.assemble()
    M, K = system.apply_bc(M, K)
    values, vectors = eigh(K, M)
    scale = max(1.0, float(np.max(np.abs(values))))
    if np.min(values) < -1e-10 * scale:
        raise ValueError("Out-of-plane stiffness has materially negative eigenvalues.")
    order = np.argsort(values)[:n_modes]
    return np.sqrt(np.maximum(values[order], 0.0)), vectors[:, order], M

def expand_coupled_modes(system, free_modes):
    """Restore clamped-root zeros; output shape (nodes, 3, modes)."""
    modes = np.asarray(free_modes)
    if modes.shape[0] != system.n_dofs - 3:
        raise ValueError("Coupled mode DOF count does not match system.")
    full = np.zeros((system.n_nodes, 3, modes.shape[1]), dtype=modes.dtype)
    full[1:, :, :] = modes.reshape(system.n_nodes - 1, 3, modes.shape[1])
    return full

def expand_out_of_plane_modes(system, free_modes):
    """Restore clamped-root zeros; output shape (nodes, 2, modes)."""
    modes = np.asarray(free_modes)
    if modes.shape[0] != system.n_dofs - 2:
        raise ValueError("Out-of-plane mode DOF count does not match system.")
    full = np.zeros((system.n_nodes, 2, modes.shape[1]), dtype=modes.dtype)
    full[1:, :, :] = modes.reshape(system.n_nodes - 1, 2, modes.shape[1])
    return full

def interpolate_mode_shapes(x_source, full_modes, x_target):
    """Evaluate FE mode fields on a common grid using their actual shape functions.

    Three-component coupled fields are [u, v, theta]: axial displacement is
    linearly interpolated; v and theta are reconstructed with cubic Hermite
    interpolation. Two-component out-of-plane fields [w, phi] use cubic
    Hermite interpolation. Output rows are point-major/component-minor.
    """
    from rotating_beam_reference import hermite_shape

    x_source = np.asarray(x_source, dtype=float)
    x_target = np.asarray(x_target, dtype=float)
    modes = np.asarray(full_modes, dtype=complex)
    if modes.ndim != 3 or modes.shape[0] != len(x_source):
        raise ValueError("full_modes must have shape (source_nodes, components, modes).")
    if modes.shape[1] not in (2, 3) or np.any(np.diff(x_source) <= 0):
        raise ValueError("Expected 2 or 3 field components and increasing source coordinates.")
    if np.any(x_target < x_source[0]) or np.any(x_target > x_source[-1]):
        raise ValueError("Target coordinates must lie within the source mesh.")

    components, n_modes = modes.shape[1], modes.shape[2]
    out = np.empty((len(x_target), components, n_modes), dtype=complex)
    for k, x in enumerate(x_target):
        e = min(np.searchsorted(x_source, x, side="right") - 1, len(x_source) - 2)
        e = max(e, 0)
        h = x_source[e + 1] - x_source[e]
        s = x - x_source[e]
        r = s / h
        H, dH, _ = hermite_shape(s, h)
        if components == 3:
            out[k, 0, :] = (1.0 - r) * modes[e, 0, :] + r * modes[e + 1, 0, :]
            nodal = np.stack(
                [modes[e, 1, :], modes[e, 2, :],
                 modes[e + 1, 1, :], modes[e + 1, 2, :]], axis=0
            )
            out[k, 1, :] = H @ nodal
            out[k, 2, :] = dH @ nodal
        else:
            nodal = np.stack(
                [modes[e, 0, :], modes[e, 1, :],
                 modes[e + 1, 0, :], modes[e + 1, 1, :]], axis=0
            )
            out[k, 0, :] = H @ nodal
            out[k, 1, :] = dH @ nodal
    return out.reshape(len(x_target) * components, n_modes)


def track_mode_sequence(modal_data_sequence, frequency_weight=0.01):
    """Track mode identities through an ordered sequence of modal solutions.

    Each item is (frequencies, mode_matrix, mass_matrix). Modes are assigned
    from one operating point to the next and reordered into persistent track
    order. All points must share the same FE DOF basis.
    """
    if not modal_data_sequence:
        raise ValueError("At least one modal solution is required.")
    frequencies, modes, mass = modal_data_sequence[0]
    frequencies = np.asarray(frequencies, dtype=float)
    modes = np.asarray(modes, dtype=complex)
    mass = np.asarray(mass)
    tracked_frequencies = [frequencies.copy()]
    tracked_modes = [modes.copy()]
    scores = [np.ones(len(frequencies), dtype=float)]
    assignments = [np.arange(len(frequencies), dtype=int)]

    for current_frequencies, current_modes, current_mass in modal_data_sequence[1:]:
        current_frequencies = np.asarray(current_frequencies, dtype=float)
        current_modes = np.asarray(current_modes, dtype=complex)
        current_mass = np.asarray(current_mass)
        if current_mass.shape != mass.shape or current_modes.shape[0] != modes.shape[0]:
            raise ValueError("All sequence points must use the same FE DOF basis.")
        result = assign_modes(
            modes, current_modes, weight=mass,
            reference_frequencies=frequencies,
            current_frequencies=current_frequencies,
            frequency_weight=frequency_weight,
        )
        order = result["indices"]
        frequencies = current_frequencies[order]
        modes = current_modes[:, order]
        mass = current_mass
        tracked_frequencies.append(frequencies.copy())
        tracked_modes.append(modes.copy())
        scores.append(result["scores"].copy())
        assignments.append(order.copy())

    return {
        "frequencies": np.vstack(tracked_frequencies),
        "modes": tracked_modes,
        "mac_scores": np.vstack(scores),
        "assignments": assignments,
    }
