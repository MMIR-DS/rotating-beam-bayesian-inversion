# Rotating Beam — Independent Reconstruction & Bayesian Inverse Research

Research code for independently reconstructing the rotating cantilever-beam formulation recovered from the supplied report, validating numerical implementations, and preparing an error-aware inverse-identification study.

## Current status

| Stage | Status |
|---|---|
| Stage 1 — Recover reported mathematical formulation | Complete |
| Stage 2 — Audit legacy Python implementation | First-pass complete |
| Stage 3A–3D — Independent FEM, spectral checks, mode tracking and baseline sweeps | Implemented; baseline studies complete |
| Stage 3E — Independent discretization and model-form assessment | In progress |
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
- `reference/spectral_galerkin_reference.py` — independent Legendre/Jacobi spectral-Galerkin discretizations assembled from the weak forms; the Jacobi family is mass-orthogonal within each field and spans the same polynomial trial space.
- `reference/timoshenko_spectral_reference.py` — simplified out-of-plane Timoshenko model-form probe; not a complete rotating coupled Timoshenko rotor model.
- `reference/mode_tracking.py` — complex MAC, global assignment, phase alignment and common-grid mode interpolation.
- `analysis/run_mode_sweep.py` — operating-speed tracking diagnostics and h-refinement comparisons.
- `analysis/run_model_form_comparison.py` — Euler–Bernoulli/Timoshenko out-of-plane comparison under explicitly illustrative assumptions.
- `analysis/run_spectral_refinement.py` — p-refinement of both subsystems over multiple speeds and both Legendre/Jacobi basis families, with optional Cholesky mass-normalized coordinates and explicit recording of rejected solves.
- `analysis/run_spectral_conditioning.py` — mass/stiffness conditioning, normalized QEP residuals, quadrature sensitivity, existing eigenvalue-gate diagnostics, and norm-dependent generalized left/right eigenvalue condition estimates.
- `analysis/run_forward_uncertainty_checks.py` — repeated structured perturbations of the physical QEP matrices and mode-3 cross-checks against 32/64/128-element Hermite FEM, using both generalized-QEP and state-space FEM eigensolvers and recording rejected meshes.

## Current verification evidence

- Stationary Euler–Bernoulli fundamental frequency matches the analytical cantilever benchmark to relative tolerance (2\times10^{-8}).
- Independent spectral and Hermite FEM displacement mode shapes were compared on a 401-point common grid; first-four-mode MAC checks pass for both subsystems.
- Baseline speed sweep: 51 speeds from 0 to 500 rad/s, first eight modes, illustrative (a=0). No crossing/ambiguous assignment was detected in that bounded sweep.
- Mesh comparison: 8, 16, 32 and 64 Hermite elements at selected speeds; frequencies and displacement shapes converge toward the 64-element same-formulation comparator. This is not an independent physical truth benchmark.
- P-refinement uses orders 12, 16, 20, 24, 28 and 32; speeds 0, 100, 250 and 500 rad/s; first six modes. The out-of-plane subsystem settles strongly after order 16. Coupled mode 3 remains sensitive to order, basis and solver coordinates.
- Legendre basis: mass-matrix condition number reaches approximately (1.45\times10^{10}); selected order-32 coupled solves are rejected at some speeds by the existing real-part gate.
- Jacobi basis: mass-matrix condition number falls to approximately 22.3, with no rejected cases in the tested matrix. However, stiffness conditioning remains high and generalized eigenvalue condition estimates reach approximately (5.69\times10^{18}).
- Quadrature doubling changes selected coupled frequencies by up to 0.1301% (Legendre) and 0.2528% (Jacobi), with the largest cases in order-32 mode 3. These are eigenvalue-sensitivity diagnostics, not simply integration-error estimates.
- The Cholesky mass-normalized QEP is mathematically equivalent and returns eigenvectors in original coordinates. Its residual tests pass, but mass-normalized p-refinement still shows substantial coupled mode-3 drift: up to 1.66% (Legendre) and 2.43% (Jacobi) between tested orders. This confirms that mass-matrix conditioning alone does not resolve the coupled eigenvalue problem.
- GitHub Actions run 71: successful on Python 3.10, 3.11 and 3.12; 73 tests passed per version. It executed the model-form, ordinary and mass-normalized p-refinement, and conditioning workflows. [View run 71](https://github.com/MMIR-DS/rotating-beam-bayesian-inversion/actions/runs/47997153799).
## Important interpretation limits

- The Hermite FEM and Legendre spectral solver discretize the same recovered Euler–Bernoulli weak forms. Agreement between them checks implementation/discretization consistency, not beam-theory model-form error.
- The Timoshenko comparison currently covers only out-of-plane bending and uses illustrative geometry/material values. It is not a complete coupled rotating Timoshenko model.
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
python analysis/run_forward_uncertainty_checks.py --output results/forward_uncertainty
```

The p-refinement and conditioning scripts compare Legendre and Jacobi bases by default. The default hub radius is zero for the mode-sweep and p-refinement scripts unless explicitly supplied. Replace it with a sourced physical value before interpreting results as representative of a particular rotor.

## Research integrity

- Preserve the supplied legacy source as a historical artefact.
- Separate transcription/implementation errors, numerical discretization error, eigen-solver conditioning, and beam-theory model-form error.
- Do not generate and identify synthetic observations using the same discretization and assumptions without an independent reference (avoid the inverse crime).
- Test parameter identifiability across rotation speeds and mode selections before choosing Bayesian inversion parameters.
- Add PINNs, DeepONets, Gaussian processes or other advanced methods only when a demonstrated research question justifies them.
