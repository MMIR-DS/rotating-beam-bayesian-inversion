# Rotating Beam — Independent Reconstruction & Bayesian Inverse Research

Research code for independently reconstructing the rotating cantilever-beam formulation recovered from the supplied report, validating numerical implementations, and preparing an error-aware inverse-identification study.

## Current status

| Stage | Status |
|---|---|
| Stage 1 — Recover reported mathematical formulation | Complete |
| Stage 2 — Audit legacy Python implementation | First-pass complete |
| Stage 3A–3D — Independent FEM, spectral checks, mode tracking and baseline sweeps | Implemented; baseline studies complete |
| Stage 3E — Independent discretization and model-form assessment | In progress; dimensionless, Southwell and mode-veering checks added |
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
- `reference/southwell.py` — low-speed Southwell coefficient extraction with mass-weighted MAC mode tracking and controlled coupled/uncoupled model variants.
- `reference/coupled_mode_sweep.py` — dimensionless QEP modal extraction, mass-weighted MAC tracking and axial/bending polarization through operating-speed sweeps.
- `reference/timoshenko_spectral_reference.py` — simplified out-of-plane Timoshenko model-form probe; not a complete rotating coupled Timoshenko rotor model.
- `reference/mode_tracking.py` — complex MAC, global assignment, phase alignment and common-grid mode interpolation.
- `analysis/run_mode_sweep.py` — operating-speed tracking diagnostics and h-refinement comparisons.
- `analysis/run_model_form_comparison.py` — Euler–Bernoulli/Timoshenko out-of-plane comparison under explicitly illustrative assumptions.
- `analysis/run_spectral_refinement.py` — p-refinement of both subsystems over multiple speeds and both Legendre/Jacobi basis families.
- `analysis/run_spectral_conditioning.py` — mass/stiffness conditioning, normalized QEP residuals, eigenvalue sensitivity and quadrature-frequency sensitivity diagnostics.
- `analysis/run_dimensionless_quadrature_checks.py` — matrix-level comparison of p+3 and higher Gauss rules, plus a scaled dimensional/dimensionless matrix equivalence check.
- `analysis/run_southwell_checks.py` — multi-speed Southwell coefficient fits for flapwise, uncoupled chordwise, coupled chordwise and a controlled no-softening variant.
- `analysis/run_dimensionless_veering.py` — high-speed coupled-mode tracking for the reconstructed baseline and a Yoo–Shin comparison configuration.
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

For polynomial trial spaces of order p, the largest matrix integrand degree is 2p+2 (from centrifugal geometric stiffness). A Gauss–Legendre rule with p+3 points is therefore sufficient for exact polynomial integration in exact arithmetic. The diagnostic compares those matrices directly with a rule using 2p+6 points. Matrix differences are reported separately from the frequency differences produced by the two eigenvalue formulations.

## Southwell benchmark

The Southwell relation is fitted in dimensionless variables:

$$
\bar\omega^2=\bar\omega_0^2+S\bar\Omega^2.
$$

The workflow uses low-speed sweeps and mass-weighted MAC tracking. It reports four distinct cases: out-of-plane flapwise, in-plane bending with gyroscopic coupling suppressed, the recovered coupled in-plane formulation with the -Omega²M term, and a controlled variant without that term. The coefficients are configuration- and branch-specific.

For the illustrative baseline (E=200 GPa, rho=7850 kg/m³, A=10⁻³ m², I=10⁻⁶ m⁴, L=1 m, a=0; slenderness 31.62), the low-speed fits at max dimensionless speed 0.05 give:

| Branch | Southwell S |
|---|---:|
| Out-of-plane flapwise | 1.19333 |
| In-plane bending, gyroscopic coupling suppressed | 0.19333 |
| Coupled in-plane with -Omega²M | 0.17465 |
| Coupled in-plane without -Omega²M | 1.17465 |

The coefficients remain stable across fit windows 0.05, 0.1 and 0.2, Legendre/Jacobi bases and orders 16/20. The -Omega²M term changes the low-speed coefficient by approximately one. The classical uniform-cantilever flapwise benchmark is approximately 1.193. Coupled coefficients must be compared with literature under matching hub-radius, slenderness, mode and coupling assumptions; they are not universal constants.

## Coupled mode-veering benchmark

The dimensionless speed sweep uses mass-weighted complex MAC to preserve mode identity instead of re-sorting frequencies at every speed. It records each tracked mode's frequency, axial/bending mass participation, raw frequency rank, transition MAC and the relative gap between tracks 3 and 4.

Two configurations were examined over dimensionless speed 0–30 in increments of 0.5:
- Reconstructed illustrative baseline: alpha=sqrt(A L²/I)=31.62, a/L=0.
- Literature comparison setting: alpha=70, a/L=0.1, corresponding to the parameter labels used in Yoo and Shin (1998), *Vibration Analysis of Rotating Cantilever Beams*, DOI 10.1006/jsvi.1997.1469.

For the alpha=70, a/L=0.1 comparison case, tracks 3 and 4 show a clear veering interaction: minimum relative frequency gap 0.01114 (1.11%) at dimensionless speed 23.5. The bending mass fractions exchange from approximately 0.868/0.241 at speed 23.0 to 0.242/0.872 at speed 24.0, while the two frequencies avoid crossing. This is close to the approximately 23.8 veering point discussed by Yoo and Shin. The reconstructed alpha=31.62, a/L=0 baseline shows no comparable tracks-3/4 veering through speed 30. All 61 points in both configurations passed the selected QEP real-part gate.

The match is qualitative corroboration, not proof of exact equation-level equivalence. A finer speed sweep around 23.5–24.0 is needed before quoting a more precise veering speed. The comparison parameters are not measured properties of the original apparatus.

## Current verification evidence

- Stationary Euler–Bernoulli fundamental frequency matches the analytical cantilever benchmark to relative tolerance 2e-8.
- Independent spectral and Hermite FEM displacement mode shapes were compared on a 401-point common grid.
- Baseline speed sweep: 51 speeds from 0 to 500 rad/s, first eight modes, illustrative a=0.
- The out-of-plane spectral subsystem settles strongly after order 16 in the tested cases. Coupled mode 3 remains more sensitive to basis, order and solver coordinates.
- Legendre mass-matrix conditioning degrades at high order; Jacobi improves mass conditioning but does not alone remove coupled eigenvalue sensitivity.
- Matrix-level quadrature differences are below 3.2e-13 across p=8,12,16,20, both bases and tested speeds.
- GitHub Actions run 104 passed on Python 3.10, 3.11 and 3.12 with 93 tests per version. The dimensionless verification, Southwell benchmark, high-speed mode-veering sweep and existing forward-uncertainty checks all completed successfully. [Run 104](https://github.com/MMIR-DS/rotating-beam-bayesian-inversion/actions/runs/48004574053).
- The dimensionless and dimensional coupled eigenvalue calculations still differ for sensitive coupled branches even though their scaled matrices agree. This remains a solver-sensitivity diagnostic, not a reason to relax acceptance gates.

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
python analysis/run_southwell_checks.py --output results/southwell
python analysis/run_dimensionless_veering.py --output results/dimensionless_veering
python analysis/run_forward_uncertainty_checks.py --output results/forward_uncertainty
```

The p-refinement and conditioning scripts compare Legendre and Jacobi bases by default. The default hub radius is zero unless explicitly supplied. Replace it with a sourced physical value before interpreting results as representative of a particular rotor.

## Research integrity

- Preserve the supplied legacy source as a historical artefact.
- Separate transcription/implementation errors, numerical discretization error, eigen-solver conditioning, and beam-theory model-form error.
- Do not generate and identify synthetic observations using the same discretization and assumptions without an independent reference (avoid the inverse crime).
- Test parameter identifiability across rotation speeds and mode selections before choosing Bayesian inversion parameters.
- Add PINNs, DeepONets, Gaussian processes or other advanced methods only when a demonstrated research question justifies them.
