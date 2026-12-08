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


def richardson_sequence(
    mesh_elements,
    values,
    extrapolation_pair: tuple[int, int] | None = None,
):
    """Estimate convergence order from a mesh sequence and extrapolate.

    The first axis of values corresponds to ascending element counts.
    A log-linear fit is made to successive absolute mesh increments:
        |f_N - f_2N| ~ C * N**(-p).
    The fitted order is used with the final two meshes to estimate the
    zero-mesh-size limit. Component-wise monotonicity and fit R-squared are
    returned as diagnostics; the extrapolation remains an estimate, not a
    bound. No convergence order is silently imposed.
    """
    meshes = np.asarray(mesh_elements, dtype=float)
    data = np.asarray(values, dtype=float)
    if meshes.ndim != 1 or meshes.size < 3:
        raise ValueError("at least three one-dimensional mesh counts are required")
    if np.any(~np.isfinite(meshes)) or np.any(meshes <= 0) or np.any(np.diff(meshes) <= 0):
        raise ValueError("mesh counts must be finite, positive and strictly ascending")
    if data.ndim < 1 or data.shape[0] != meshes.size or np.any(~np.isfinite(data)):
        raise ValueError("values must be finite and have mesh count on axis zero")

    increments = data[:-1] - data[1:]
    flat = increments.reshape(increments.shape[0], -1)
    output_shape = data.shape[1:]
    p_values = np.full(flat.shape[1], np.nan)
    r2_values = np.full(flat.shape[1], np.nan)
    monotone = np.ones(flat.shape[1], dtype=bool)

    x = np.log(meshes[:-1])
    for j in range(flat.shape[1]):
        column = flat[:, j]
        nonzero = np.abs(column) > np.finfo(float).tiny
        signs = np.sign(column[nonzero])
        monotone[j] = bool(signs.size == column.size and
                           (np.all(signs > 0) or np.all(signs < 0)))
        if np.count_nonzero(nonzero) < 2:
            continue
        xx = x[nonzero]
        yy = np.log(np.abs(column[nonzero]))
        slope, intercept = np.polyfit(xx, yy, 1)
        prediction = slope * xx + intercept
        ss_res = float(np.sum((yy - prediction) ** 2))
        ss_tot = float(np.sum((yy - np.mean(yy)) ** 2))
        p_values[j] = -float(slope)
        r2_values[j] = 1.0 if ss_tot <= np.finfo(float).tiny else 1.0 - ss_res / ss_tot

    if extrapolation_pair is None:
        coarse_index, fine_index = meshes.size - 2, meshes.size - 1
    else:
        coarse_index, fine_index = map(int, extrapolation_pair)
        if not (0 <= coarse_index < fine_index < meshes.size):
            raise ValueError("extrapolation_pair indices must select ascending meshes")

    coarse_n, fine_n = meshes[coarse_index], meshes[fine_index]
    coarse = data[coarse_index]
    fine = data[fine_index]
    p_shaped = p_values.reshape(output_shape)
    r2_shaped = r2_values.reshape(output_shape)
    monotone_shaped = monotone.reshape(output_shape)
    ratio = fine_n / coarse_n
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        limit = fine + (fine - coarse) / (ratio**p_shaped - 1.0)
    valid = (
        monotone_shaped
        & np.isfinite(p_shaped)
        & (p_shaped > 0.0)
        & np.isfinite(r2_shaped)
    )
    return {
        "limit": limit,
        "observed_order": p_shaped,
        "fit_r_squared": r2_shaped,
        "monotone_increments": monotone_shaped,
        "valid": valid,
        "coarse_mesh_elements": int(coarse_n),
        "fine_mesh_elements": int(fine_n),
    }
