"""Dimensionless frequency observations and local identifiability sensitivities.

Inferred coordinates: theta = [log(omega_b), hub_radius_ratio, alpha].
Physical E, rho, A, I and L are only a numerical realization of these
dimensionless coordinates; E and rho are not separately inferred.

Observations are evaluated at fixed dimensionless speed Omega_bar. The
coupled QEP uses mass whitening. The flapwise subsystem is evaluated
independently and contains no axial displacement parameter alpha.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from reference.dimensionless_rotating_beam import DimensionlessRotatingBeam
from reference.spectral_galerkin_reference import (
    BeamParameters,
    SpectralGalerkinRotatingBeam,
)

Subsystem = Literal["flapwise", "coupled", "combined"]
PARAMETER_NAMES = ("log_omega_b", "hub_radius_ratio", "alpha")


@dataclass(frozen=True)
class DimensionlessParameterization:
    """Numerical realization of (omega_b, a/L, sqrt(A L^2/I))."""

    log_omega_b: float
    hub_radius_ratio: float
    alpha: float
    area: float = 1.0e-3
    length: float = 1.0
    density: float = 7850.0

    def validate(self) -> None:
        if not np.isfinite(self.log_omega_b):
            raise ValueError("log_omega_b must be finite")
        if not np.isfinite(self.hub_radius_ratio) or self.hub_radius_ratio <= 0:
            raise ValueError("hub_radius_ratio must be finite and strictly positive")
        if not np.isfinite(self.alpha) or self.alpha <= 0:
            raise ValueError("alpha must be finite and positive")
        if min(self.area, self.length, self.density) <= 0:
            raise ValueError("area, length and density must be positive")

    @property
    def omega_b(self) -> float:
        return float(np.exp(self.log_omega_b))

    def beam_parameters(self) -> BeamParameters:
        """Build a dimensional realization of the requested dimensionless groups.

        I = A L^2 / alpha^2 and E is selected so that omega_b has the
        requested value. This is a coordinate realization, not an assertion
        about separately known E or rho.
        """
        self.validate()
        inertia = self.area * self.length**2 / self.alpha**2
        youngs_modulus = (
            self.omega_b**2
            * self.density
            * self.area
            * self.length**4
            / inertia
        )
        return BeamParameters(
            E=float(youngs_modulus),
            A=float(self.area),
            I=float(inertia),
            rho=float(self.density),
            L=float(self.length),
            hub_radius=float(self.hub_radius_ratio * self.length),
        )

    @classmethod
    def from_vector(cls, theta, **geometry) -> "DimensionlessParameterization":
        values = np.asarray(theta, dtype=float)
        if values.shape != (3,):
            raise ValueError("theta must have [log_omega_b, hub_ratio, alpha]")
        return cls(
            log_omega_b=float(values[0]),
            hub_radius_ratio=float(values[1]),
            alpha=float(values[2]),
            **geometry,
        )

    def as_vector(self) -> np.ndarray:
        return np.array(
            [self.log_omega_b, self.hub_radius_ratio, self.alpha], dtype=float
        )


def frequency_observations(
    theta,
    omega_bar,
    subsystem: Subsystem = "combined",
    order: int = 16,
    n_modes: int = 6,
    basis_family: str = "legendre",
    **geometry,
) -> np.ndarray:
    """Return physical modal frequencies at fixed dimensionless speeds.

    Ordering is speed-major. Within each speed, modes are sorted by increasing
    positive frequency. For the combined subset, flapwise frequencies precede
    coupled axial/in-plane frequencies at each speed.
    """
    parameters = DimensionlessParameterization.from_vector(theta, **geometry)
    parameters.validate()
    speeds = np.asarray(omega_bar, dtype=float)
    if speeds.ndim != 1 or speeds.size == 0:
        raise ValueError("omega_bar must be a non-empty one-dimensional sequence")
    if np.any(~np.isfinite(speeds)) or np.any(speeds < 0):
        raise ValueError("dimensionless speeds must be finite and nonnegative")
    if order < 4 or n_modes < 1:
        raise ValueError("order must be >= 4 and n_modes must be positive")
    if subsystem not in {"flapwise", "coupled", "combined"}:
        raise ValueError(f"unsupported subsystem: {subsystem}")

    beam = parameters.beam_parameters()
    omega_b = parameters.omega_b
    observations = []

    for ratio in speeds:
        omega_physical = float(ratio * omega_b)
        at_speed = []

        if subsystem in {"flapwise", "combined"}:
            flap_model = DimensionlessRotatingBeam(
                omega=omega_physical,
                order=order,
                parameters=beam,
                basis_family=basis_family,
            )
            flap_bar = flap_model.out_of_plane_dimensionless_frequencies(
                n_modes=n_modes
            )
            at_speed.extend((omega_b * flap_bar).tolist())

        if subsystem in {"coupled", "combined"}:
            coupled_model = SpectralGalerkinRotatingBeam(
                omega=omega_physical,
                order=order,
                parameters=beam,
                basis_family=basis_family,
            )
            roots, _ = coupled_model.coupled_eigenpairs(
                n_modes=n_modes, mass_normalize=True
            )
            frequencies = np.sort(np.asarray(roots).imag)
            if frequencies.size != n_modes or np.any(frequencies <= 0):
                raise RuntimeError("coupled QEP returned an invalid positive spectrum")
            at_speed.extend(frequencies.tolist())

        observations.extend(at_speed)

    result = np.asarray(observations, dtype=float)
    if np.any(~np.isfinite(result)) or np.any(result <= 0):
        raise RuntimeError("frequency observation vector is non-finite or nonpositive")
    return result


def finite_difference_jacobian(
    theta,
    omega_bar,
    subsystem: Subsystem = "combined",
    order: int = 16,
    n_modes: int = 6,
    basis_family: str = "legendre",
    steps=None,
    **geometry,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (f(theta), J) using an exact scale derivative and central differences.

    At fixed dimensionless speed, every physical frequency is proportional
    to omega_b. Therefore d f / d log(omega_b) = f exactly; using this analytic
    column avoids differencing eigensolver noise. The hub-ratio and alpha
    columns use central differences with default steps 1e-5 absolute in the
    hub ratio and 1e-4 relative in alpha.
    """
    x = np.asarray(theta, dtype=float)
    if x.shape != (3,):
        raise ValueError("theta must have [log_omega_b, hub_ratio, alpha]")
    DimensionlessParameterization.from_vector(x, **geometry).validate()

    if steps is None:
        h = np.array(
            [1.0e-5, min(1.0e-5, 0.1 * x[1]), 1.0e-4 * x[2]],
            dtype=float,
        )
    else:
        h = np.asarray(steps, dtype=float)
        if h.shape != (3,) or np.any(h <= 0) or np.any(~np.isfinite(h)):
            raise ValueError("steps must contain three finite positive values")
        if h[1] >= x[1]:
            raise ValueError("hub-ratio finite-difference step must stay interior")

    def forward(value):
        return frequency_observations(
            value,
            omega_bar,
            subsystem=subsystem,
            order=order,
            n_modes=n_modes,
            basis_family=basis_family,
            **geometry,
        )

    baseline = forward(x)
    jacobian = np.empty((baseline.size, 3), dtype=float)
    jacobian[:, 0] = baseline
    for column in (1, 2):
        plus = x.copy()
        minus = x.copy()
        plus[column] += h[column]
        minus[column] -= h[column]
        jacobian[:, column] = (forward(plus) - forward(minus)) / (2.0 * h[column])
    return baseline, jacobian



def dimensionless_speed_derivative(
    theta,
    omega_bar,
    subsystem: Subsystem = "combined",
    order: int = 16,
    n_modes: int = 6,
    basis_family: str = "legendre",
    step: float = 3.0e-4,
    **geometry,
) -> np.ndarray:
    """Differentiate each frequency with respect to dimensionless speed.

    Frequencies are even in the signed rotation speed for this conservative
    rotating-beam model, so the derivative at zero is exactly zero. At
    positive speeds a central difference is used, with a step capped at one
    quarter of the speed to remain inside the nonnegative-speed domain.
    Observation ordering follows frequency_observations.
    """
    x = np.asarray(theta, dtype=float)
    speeds = np.asarray(omega_bar, dtype=float)
    if x.shape != (3,):
        raise ValueError("theta must have [log_omega_b, hub_ratio, alpha]")
    DimensionlessParameterization.from_vector(x, **geometry).validate()
    if speeds.ndim != 1 or speeds.size == 0:
        raise ValueError("omega_bar must be a non-empty one-dimensional sequence")
    if np.any(~np.isfinite(speeds)) or np.any(speeds < 0):
        raise ValueError("dimensionless speeds must be finite and nonnegative")
    if not np.isfinite(step) or step <= 0:
        raise ValueError("speed derivative step must be finite and positive")

    observations_per_speed = n_modes * (
        2 if subsystem == "combined" else 1
    )
    if subsystem not in {"flapwise", "coupled", "combined"}:
        raise ValueError(f"unsupported subsystem: {subsystem}")
    derivative = np.zeros(speeds.size * observations_per_speed, dtype=float)
    for index, speed in enumerate(speeds):
        if speed == 0.0:
            # The spectrum is invariant under reversal of rotation direction.
            continue
        h = min(float(step), 0.25 * float(speed))
        plus = frequency_observations(
            x, [speed + h], subsystem=subsystem, order=order,
            n_modes=n_modes, basis_family=basis_family, **geometry,
        )
        minus = frequency_observations(
            x, [speed - h], subsystem=subsystem, order=order,
            n_modes=n_modes, basis_family=basis_family, **geometry,
        )
        start = index * observations_per_speed
        derivative[start:start + observations_per_speed] = (
            plus - minus
        ) / (2.0 * h)
    return derivative


def fixed_physical_speed_jacobian(
    theta,
    omega_bar,
    subsystem: Subsystem = "combined",
    order: int = 16,
    n_modes: int = 6,
    basis_family: str = "legendre",
    parameter_steps=None,
    speed_step: float = 3.0e-4,
    **geometry,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the Jacobian for experiments at fixed physical shaft speeds.

    The supplied dimensionless speeds define the baseline physical speeds
    Omega_i = omega_bar_i * omega_b. When log(omega_b) changes while Omega_i
    is held fixed, omega_bar changes inversely. The chain rule gives

        d f / d log(omega_b) | Omega
          = f - omega_bar * d f / d omega_bar | omega_b.

    Hub-ratio and alpha derivatives are unchanged because omega_b, and hence
    the dimensionless speed, is fixed when either of those parameters varies.
    """
    x = np.asarray(theta, dtype=float)
    speeds = np.asarray(omega_bar, dtype=float)
    if x.shape != (3,):
        raise ValueError("theta must have [log_omega_b, hub_ratio, alpha]")
    if speeds.ndim != 1 or speeds.size == 0:
        raise ValueError("omega_bar must be a non-empty one-dimensional sequence")
    if np.any(~np.isfinite(speeds)) or np.any(speeds < 0):
        raise ValueError("dimensionless speeds must be finite and nonnegative")

    frequencies, jacobian = finite_difference_jacobian(
        x, speeds, subsystem=subsystem, order=order, n_modes=n_modes,
        basis_family=basis_family, steps=parameter_steps, **geometry,
    )
    speed_derivative = dimensionless_speed_derivative(
        x, speeds, subsystem=subsystem, order=order, n_modes=n_modes,
        basis_family=basis_family, step=speed_step, **geometry,
    )
    observations_per_speed = n_modes * (
        2 if subsystem == "combined" else 1
    )
    repeated_speeds = np.repeat(speeds, observations_per_speed)
    jacobian = jacobian.copy()
    jacobian[:, 0] = frequencies - repeated_speeds * speed_derivative
    return frequencies, jacobian


def fisher_information(
    frequencies,
    jacobian,
    relative_noise: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (FIM, whitened_J) for independent relative-frequency noise.

    Observation i has assumed standard deviation sigma_rel * f_i. This is
    a scenario model, not measured noise.
    """
    f = np.asarray(frequencies, dtype=float)
    J = np.asarray(jacobian, dtype=float)
    if f.ndim != 1 or J.shape != (f.size, 3):
        raise ValueError("expected frequencies (n,) and Jacobian (n,3)")
    if np.any(f <= 0) or np.any(~np.isfinite(f)) or relative_noise <= 0:
        raise ValueError("frequencies and relative_noise must be positive")
    sigma = relative_noise * f
    whitened = J / sigma[:, None]
    return whitened.T @ whitened, whitened



def equal_count_speed_designs(
    maximum_speeds=(0.5, 1.0, 2.0, 3.0, 5.0),
    n_points: int = 5,
) -> dict[float, np.ndarray]:
    """Create equal-count dimensionless speed designs, each including zero."""
    maxima = np.asarray(maximum_speeds, dtype=float)
    if maxima.ndim != 1 or maxima.size == 0:
        raise ValueError("maximum_speeds must be a non-empty one-dimensional sequence")
    if np.any(~np.isfinite(maxima)) or np.any(maxima <= 0):
        raise ValueError("maximum speeds must be finite and positive")
    if len(np.unique(maxima)) != maxima.size:
        raise ValueError("maximum speeds must be unique")
    if n_points < 2:
        raise ValueError("n_points must be at least two")
    return {
        float(maximum): np.linspace(0.0, float(maximum), int(n_points))
        for maximum in maxima
    }


def standardized_fisher_metrics(
    frequencies,
    jacobian,
    relative_noise: float,
    parameter_scales,
) -> dict:
    """Compute FIM diagnostics in explicitly scaled local parameter coordinates.

    If delta_theta = diag(parameter_scales) * delta_z, the standardized
    whitened Jacobian is W J diag(parameter_scales). This makes the reported
    singular spectrum interpretable relative to the declared local parameter
    increments. It does not define a prior distribution.
    """
    fim, whitened = fisher_information(frequencies, jacobian, relative_noise)
    scales = np.asarray(parameter_scales, dtype=float)
    if scales.shape != (3,) or np.any(~np.isfinite(scales)) or np.any(scales <= 0):
        raise ValueError("parameter_scales must contain three finite positive values")
    standardized_jacobian = whitened * scales[None, :]
    standardized_fim = standardized_jacobian.T @ standardized_jacobian
    singular_values = np.linalg.svd(standardized_jacobian, compute_uv=False)
    if singular_values.size == 0 or singular_values[0] == 0:
        rank = 0
    else:
        tolerance = max(standardized_jacobian.shape) * np.finfo(float).eps * singular_values[0]
        rank = int(np.count_nonzero(singular_values > tolerance))
    positive = singular_values[:rank]
    log_pseudodeterminant = (
        float(2.0 * np.sum(np.log(positive))) if rank else float("-inf")
    )
    condition = (
        float(positive[0] / positive[-1]) if rank > 1 else 1.0
    )

    correlation = None
    standard_deviation_proxy = None
    if rank == 3:
        covariance = np.linalg.inv(standardized_fim)
        standard_deviation_proxy = np.sqrt(np.diag(covariance))
        denominator = np.outer(standard_deviation_proxy, standard_deviation_proxy)
        correlation = covariance / denominator

    return {
        "fim": fim,
        "standardized_fim": standardized_fim,
        "singular_values": singular_values,
        "rank": rank,
        "log_pseudodeterminant": log_pseudodeterminant,
        "condition_identifiable_subspace": condition,
        "correlation_matrix": correlation,
        "standard_deviation_proxy": standard_deviation_proxy,
        "parameter_scales": scales,
    }
