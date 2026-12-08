"""Richardson mesh-error estimates and linearized inverse-parameter bias."""
from __future__ import annotations

import numpy as np


def richardson_extrapolate(
    coarse_values,
    fine_values,
    coarse_elements: int,
    fine_elements: int,
    order: float = 2.0,
):
    """Extrapolate a quantity to zero mesh size under an assumed h**order law.

    The inputs must refer to the same tracked modes and operating condition.
    Returns (limit_estimate, fine_mesh_error), where fine_mesh_error is
    fine_values - limit_estimate. This is an asymptotic estimate, not a bound.
    """
    coarse = np.asarray(coarse_values, dtype=float)
    fine = np.asarray(fine_values, dtype=float)
    if coarse.shape != fine.shape or coarse.size == 0:
        raise ValueError("coarse and fine values must have the same non-empty shape")
    if np.any(~np.isfinite(coarse)) or np.any(~np.isfinite(fine)):
        raise ValueError("mesh values must be finite")
    if coarse_elements <= 0 or fine_elements <= coarse_elements:
        raise ValueError("element counts must be positive and strictly increasing")
    if not np.isfinite(order) or order <= 0:
        raise ValueError("Richardson order must be finite and positive")
    ratio = fine_elements / coarse_elements
    denominator = ratio**order - 1.0
    limit = fine + (fine - coarse) / denominator
    return limit, fine - limit


def linearized_parameter_bias(
    frequencies,
    jacobian,
    reference_minus_mesh,
    parameter_scales,
):
    """Estimate local parameter shift in scaled coordinates.

    Primary estimate uses relative-frequency weighted least squares:
        delta_z = pinv(W J D) W (f_reference - f_mesh)
    where W = diag(1/f_reference), D contains declared parameter increments,
    and delta_theta = D delta_z.

    An unweighted scaled-coordinate estimate is also returned. The result is
    local and depends on the chosen parameter scales and observation metric.
    """
    f = np.asarray(frequencies, dtype=float)
    J = np.asarray(jacobian, dtype=float)
    residual = np.asarray(reference_minus_mesh, dtype=float)
    scales = np.asarray(parameter_scales, dtype=float)
    if f.ndim != 1 or J.shape != (f.size, 3) or residual.shape != f.shape:
        raise ValueError("expected frequencies (n,), Jacobian (n,3), residual (n,)")
    if scales.shape != (3,) or np.any(scales <= 0):
        raise ValueError("parameter_scales must contain three positive values")
    if np.any(f <= 0) or np.any(~np.isfinite(f)) or np.any(~np.isfinite(J)):
        raise ValueError("frequencies and Jacobian must be finite; frequencies positive")
    if np.any(~np.isfinite(residual)):
        raise ValueError("mesh residual must be finite")

    scaled_jacobian = J * scales[None, :]
    raw_z = np.linalg.pinv(scaled_jacobian) @ residual
    raw_theta = scales * raw_z

    relative_jacobian = (J / f[:, None]) * scales[None, :]
    relative_residual = residual / f
    weighted_z = np.linalg.pinv(relative_jacobian) @ relative_residual
    weighted_theta = scales * weighted_z
    singular_values = np.linalg.svd(relative_jacobian, compute_uv=False)
    tolerance = (
        max(relative_jacobian.shape) * np.finfo(float).eps * singular_values[0]
        if singular_values.size and singular_values[0] > 0 else 0.0
    )
    rank = int(np.count_nonzero(singular_values > tolerance))
    return {
        "weighted_delta_z": weighted_z,
        "weighted_delta_theta": weighted_theta,
        "unweighted_delta_z": raw_z,
        "unweighted_delta_theta": raw_theta,
        "relative_jacobian_singular_values": singular_values,
        "relative_jacobian_rank": rank,
        "relative_jacobian_condition": (
            float(singular_values[0] / singular_values[rank - 1])
            if rank else float("inf")
        ),
        "relative_residual_norm": float(np.linalg.norm(relative_residual)),
    }
