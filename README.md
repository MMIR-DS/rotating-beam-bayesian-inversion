# Rotating Beam — Independent Reconstruction & Bayesian Inverse Research

Research code for independently reconstructing the rotating cantilever-beam formulation recovered from the supplied report, validating numerical implementations, and preparing an error-aware inverse-identification study.

## Current status

| Stage | Status |
|---|---|
| Stage 1 — Recover reported mathematical formulation | Complete |
| Stage 2 — Audit legacy Python implementation | First-pass complete |
| Stage 3A–3D — Independent FEM, spectral checks, mode tracking and baseline sweeps | Implemented; baseline studies complete |
| Stage 3E — Independent discretization and model-form assessment | In progress; nondimensional and quadrature verification added |
| Stage 4 — Multi-speed parameter identifiability | Not started |
| Stage 5 — Bayesian inverse identification | Deferred |
| Stage 6 — Research synthesis and publication | Not started |

## Model scope

- Radially mounted cantilever beam attached to a rotating hub.
- Retains axial displacement, in-plane bending and a separate out-of-plane bending subsystem.
- Recovered coupled equation: (M_{uv}\ddot q + 2\Omega G_{uv}\dot q + [K_{uv}+\Omega^2(S_{uv}-M_{uv})]q=0).
- Recovered out-of-plane equation: (M_w\ddot w+[K_w+\Omega^2S_w]w=0).
- Hub radius is represented explicitly in the independent FEM and spectral reference.
- The original thesis and MATLAB source are unavailable. This is an independent reconstruction from the supplied report and Python artefact, not a claim of exact thesis reproduction.
- The study is currently simulation-only; no experimental dataset is available.

## Main implementations

- `original/rotating_blade_fem_updated.py` — supplied legacy implementation, preserved unchanged.
- `reference/rotating_beam_reference.py` — independent Hermite FEM reconstruction of both recovered subsystems.
- `reference/spectral_galerkin_reference.py` — independent Legendre/Jacobi spectral-Galerkin discretizations assembled from the weak forms.
- `reference/dimensionless_rotating_beam.py` — dimensionless spectral formulation using reference frequency sqrt(EI/(rho*A*L^4)), coordinate x/L and time scaled by that frequency.
- `reference/timoshenko_spectral_reference.py` — simplified out-of-plane Timoshenko model-form probe; not a complete rotating coupled Timoshenko rotor model.
- `reference/mode_tracking.py` — complex MAC, global assignment, phase alignment and common-grid mode interpolation.
- `analysis/run_mode_sweep.py` — operating-speed tracking diagnostics and h-refinement comparisons.
- `analysis/run_model_form_comparison.py` — Euler–Bernoulli/Timoshenko out-of-plane comparison under explicitly illustrative assumptions.
- `analysis/run_spectral_refinement.py` — p-refinement of both subsystems over multiple speeds and both Legendre/Jacobi basis families.
- `analysis/run_spectral_conditioning.py` — mass/stiffness conditioning, normalized QEP residuals, eigenvalue sensitivity and quadrature-frequency sensitivity diagnostics.
- `analysis/run_dimensionless_quadrature_checks.py` — matrix-level comparison of p+3 and higher Gauss rules, plus a scaled dimensional/dimensionless matrix equivalence check.
- `analysis/run_forward_uncertainty_checks.py` — structured perturbations of physical QEP matrices and FEM mesh/solver cross-checks.

## Dimensionless formulation

Let

$$
\omega_b=\sqrt{\frac{EI}{\rho A L^4}},\quad
\xi=\frac{x}{L},\quad
\tau=\omega_b t,\quad
\bar\Omega=\frac{\Omega}{\omega_b},\quad
\bar a=\frac{a}{L}.
$$

With displacement scaled by L, the dimensionless axial-to-bending stiffness ratio is AL^2/I. The dimensionless centrifugal tension shape is

$$
\bar T(\xi)=\bar a(1-\xi)+\frac{1-\xi^2}{2}.
$$

The implementation assembles the dimensionless weak-form matrices directly; it does not merely rescale the final dimensional eigenvalues. The dimensional solver remains available as an independent algebraic cross-check.

For polynomial trial spaces of order p, the largest matrix integrand degree is 2p+2 (from centrifugal geometric stiffness). A Gauss–Legendre rule with p+3 points is therefore sufficient for exact polynomial integration in exact arithmetic. The diagnostic compares those matrices directly with a rule using 2p+6 points. Matrix differences are reported separately from the frequency differences produced by the two eigenvalue formulations. The latter can expose eigenvalue sensitivity even when the assembled matrices are algebraically equivalent.

## Current verification evidence

- Stationary Euler–Bernoulli fundamental frequency matches the analytical cantilever benchmark to relative tolerance 2e-8.
- Independent spectral and Hermite FEM displacement mode shapes were compared on a 401-point common grid.
- Baseline speed sweep: 51 speeds from 0 to 500 rad/s, first eight modes, illustrative a=0.
- The out-of-plane spectral subsystem settles strongly after order 16 in the tested cases. Coupled mode 3 remains more sensitive to basis, order and solver coordinates.
- Legendre mass-matrix conditioning degrades at high order; Jacobi improves mass conditioning but does not alone remove coupled eigenvalue sensitivity.
- Quadrature doubling previously changed some high-order coupled eigenfrequencies. Those results were eigenvalue comparisons only; the new diagnostic separately checks the assembled matrices to determine whether integration itself is responsible.
- A 64-element Hermite FEM comparison showed close agreement between two eigenvalue formulations; some 128-element cases remain rejected by existing quality gates.
- The dimensionless implementation and scaled matrix-equivalence tests are newly added. The first CI run exposed coupled mode-3 frequency differences between dimensionless and dimensional eigenvalue solves (up to roughly 7e-6 relative in the tested cases), while matrix-level quadrature checks passed. The frequency discrepancy is retained as a solver-sensitivity diagnostic, not hidden by loosening tolerances.
- The new verification workflow is being rerun after replacing the overstrict eigenfrequency equality assertion with direct matrix-equivalence tests.

## Important interpretation limits

- The Hermite FEM and spectral solvers discretize the same recovered Euler–Bernoulli weak forms. Agreement checks implementation/discretization consistency, not beam-theory model-form error.
- The Timoshenko comparison currently covers only out-of-plane bending and uses illustrative geometry/material values. It is not a complete rotating Timoshenko model and should not support quantitative model-form conclusions until independently benchmarked.
- A zero hub radius is a mathematical baseline, not a measured value for the original apparatus.
- Same-formulation mesh convergence does not establish physical accuracy.
- High-order eigenvalue-gate rejections must remain visible. Do not relax numerical stability gates merely to produce a complete table.
- Bayesian inversion must wait until forward-model conditioning, model-form discrepancy and multi-speed identifiability are defensible.

## Run locally

Python 3.10+:

```bash
python -m pip install -r requirements.txt
python -m pytest -q
python analysis/run_mode_sweep.py --output results/mode_sweep
python analysis/run_model_form_comparison.py
python analysis/run_spectral_refinement.py --output results/spectral_refinement
python analysis/run_spectral_refinement.py --mass-normalize --output results/spectral_refinement_mass_normalized
python analysis/run_spectral_conditioning.py --output results/spectral_conditioning
python analysis/run_dimensionless_quadrature_checks.py --output results/dimensionless_quadrature
python analysis/run_forward_uncertainty_checks.py --output results/forward_uncertainty
```

The p-refinement and conditioning scripts compare Legendre and Jacobi bases by default. The default hub radius is zero unless explicitly supplied. Replace it with a sourced physical value before interpreting results as representative of a particular rotor.

## Research integrity

- Preserve the supplied legacy source as a historical artefact.
- Separate transcription/implementation errors, numerical discretization error, eigen-solver conditioning, and beam-theory model-form error.
- Do not generate and identify synthetic observations using the same discretization and assumptions without an independent reference (avoid the inverse crime).
- Test parameter identifiability across rotation speeds and mode selections before choosing Bayesian inversion parameters.
- Add PINNs, DeepONets, Gaussian processes or other advanced methods only when a demonstrated research question justifies them.
