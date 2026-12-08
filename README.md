# Rotating Beam — Independent Reconstruction & Bayesian Inverse Research

Research code for independently reconstructing the rotating cantilever-beam formulation recovered from the supplied report, validating numerical implementations, and preparing an error-aware inverse-identification study.

## Current status

| Stage | Status |
|---|---|
| Stage 1 — Recover reported mathematical formulation | Complete |
| Stage 2 — Audit legacy Python implementation | First-pass complete |
| Stage 3A–3D — Independent FEM, spectral checks, mode tracking and baseline sweeps | Implemented; baseline studies complete |
| Stage 3E — Independent discretization and model-form assessment | Complete for illustrative reconstructed Euler–Bernoulli numerical checks; no physical validation |
| Stage 4A — Dimensionless forward observations and Jacobian checks | Speed-design, FEM mesh-bias and fixed-physical-speed Jacobian checks implemented; physical operating envelope and measurement calibration remain open |
| Stage 4B — Branch-aware frequency and mode-shape observations | Implemented and numerically checked at fixed dimensionless and fixed physical speeds; idealized measurement assumptions remain |
| Pre-Bayesian nuisance-model robustness — compliant root and support damping | Forward model and numerical checks validated; inverse identifiability pending |
| Stage 5 — Bayesian inverse identification | Deferred until nuisance effects and discrepancy are assessed |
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
- `reference/coupled_mode_sweep.py` — dimensionless QEP modal extraction, mass-weighted MAC tracking and axial/bending polarization through operating-speed sweeps.\n- `reference/identifiability.py` — dimensionless frequency observations, parameter Jacobians and relative-noise Fisher information for Stage 4A.
- `reference/timoshenko_spectral_reference.py` — simplified out-of-plane Timoshenko model-form probe; not a complete rotating coupled Timoshenko rotor model.
- `reference/mode_tracking.py` — complex MAC, global assignment, phase alignment and common-grid mode interpolation.
- `analysis/run_mode_sweep.py` — operating-speed tracking diagnostics and h-refinement comparisons.
- `analysis/run_model_form_comparison.py` — Euler–Bernoulli/Timoshenko out-of-plane comparison under explicitly illustrative assumptions.
- `analysis/run_spectral_refinement.py` — p-refinement of both subsystems over multiple speeds and both Legendre/Jacobi basis families.
- `analysis/run_spectral_conditioning.py` — mass/stiffness conditioning, normalized QEP residuals, eigenvalue sensitivity and quadrature-frequency sensitivity diagnostics.
- `analysis/run_dimensionless_quadrature_checks.py` — matrix-level comparison of p+3 and higher Gauss rules, plus a scaled dimensional/dimensionless matrix equivalence check.
- `analysis/run_southwell_checks.py` — multi-speed Southwell coefficient fits for flapwise, uncoupled chordwise, coupled chordwise and a controlled no-softening variant.
- `analysis/run_dimensionless_veering.py` — high-speed coupled-mode tracking for the reconstructed baseline and a Yoo–Shin comparison configuration, including a targeted fine-sweep mode.
- `analysis/run_dimensionless_fem_solver_diagnostics.py` — dimensional versus dimensionless Hermite-FEM generalized-QEP and state-space conditioning comparison under unchanged numerical gates.
- `analysis/run_dimensionless_fem_mesh_sensitivity.py` — mass/stiffness conditioning, generalized-eigenvalue sensitivity indicators and common-grid MAC mode tracking across h-refined FEM meshes.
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

For the alpha=70, a/L=0.1 comparison case, tracks 3 and 4 show a clear veering interaction. A targeted sweep of 491 points from dimensionless speed 0 to 24.5 in increments of 0.05 gives a minimum relative frequency gap of 0.0111416 (1.114%) at speed 23.50. The minimum transition MAC is 0.9970, indicating stable local branch tracking. The two modes exchange bending/axial character across the veering region while their frequencies avoid crossing. Yoo and Shin report the corresponding third/fourth-locus veering at approximately 23.8 for the same labelled comparison parameters (δ=0.1, α=70). The reconstructed result is close but not identical. The reconstructed alpha=31.62, a/L=0 baseline shows no comparable tracks-3/4 veering through speed 30.

This is qualitative corroboration, not proof of exact equation-level equivalence: Yoo and Shin use a hybrid stretch variable and their own assumed-mode formulation, whereas this project reconstructs the supplied report's axial/in-plane weak forms. The comparison parameters are not measured properties of the original apparatus.


## Dimensionless FEM solver-conditioning study

The new diagnostic applies a consistent coordinate and time transformation to the Hermite FEM matrices before solving the coupled quadratic eigenvalue problem. For nodal DOFs [u, v, theta], the displacement transform uses D=diag(L,L,1,...) and the reference scales are rho*A*L^3 and omega_b=sqrt(EI/(rho*A*L^4)). It compares dimensional and dimensionless matrices with both the generalized-QEP pencil and the state-space linearization.

The study covers 100, 250 and 500 rad/s, and 32, 64, 96 and 128 elements (12 cases per solver/scaling combination). The real-part, selected QEP residual and conjugate-pair gates remain at 1e-8; no gate was relaxed.

| Solver | Matrix scaling | Python 3.10 accepted | Python 3.11 accepted | Python 3.12 accepted |
|---|---|---:|---:|---:|
| Generalized QEP | Dimensional | 8/12 | 6/12 | 6/12 |
| Generalized QEP | Dimensionless | 12/12 | 12/12 | 12/12 |
| State-space | Dimensional | 10/12 | 7/12 | 9/12 |
| State-space | Dimensionless | 9/12 | 10/12 | 10/12 |

The dimensionless generalized-QEP formulation passed all 12 cases in all three Python environments. Its worst accepted normalized real part was about 1.17e-14, worst selected QEP residual 4.48e-14, and worst conjugate-pair error 4.40e-16. By contrast, the state-space formulation remains sensitive at the finest meshes, with some real-part gate failures close to or above 1e-8; acceptance also varies by Python/SciPy environment. The dimensional generalized-QEP formulation rejects several 96/128-element cases.

This supports the dimensionless generalized-QEP pencil as the current preferred high-resolution FEM reference candidate. It does not justify relaxing the state-space gate or declaring all solver formulations robust. Where both dimensionless solvers pass, their first-three-frequency relative differences remain below about 1.8e-7 across the tested environments.


## Hermite FEM matrix conditioning and cross-mesh mode convergence

A follow-on study applies the dimensionless generalized-QEP pencil to the coupled Hermite FEM at 100, 250 and 500 rad/s, using 32, 64, 96 and 128 elements. The first four positive-frequency modes are extracted at each mesh. Modes are matched between successive meshes by common-grid complex displacement MAC over the dimensionless axial and in-plane fields, using the Hermite interpolation and Hungarian assignment. Numerical acceptance gates remain at 1e-8 for scaled real parts, selected QEP residuals and conjugate-pair error.

All 12 speed/mesh cases passed in Python 3.10, 3.11 and 3.12. The smallest transition MAC across all speeds and mesh refinements is approximately 0.9999999924, so mode identity is retained very consistently over this tested range.

For mode track 3, relative frequency changes as the mesh is refined were:

| Mesh change | 100 rad/s | 250 rad/s | 500 rad/s |
|---|---:|---:|---:|
| 32 → 64 elements | 7.526e-5 | 7.506e-5 | 7.435e-5 |
| 64 → 96 elements | 1.394e-5 | 1.390e-5 | 1.377e-5 |
| 96 → 128 elements | 4.878e-6 | 4.865e-6 | 4.818e-6 |

The mode-3 frequency changes decrease at every refinement step, but the 96→128 change remains around 4.8–4.9 parts per million. This is evidence of convergence over the tested sequence, not a certified asymptotic error bound. The 128-element solution should not automatically be treated as exact.

Matrix conditioning shows why this distinction matters. For the illustrative L=1 m default, the raw mass-matrix 2-norm condition number grows from about 8.29e5 at 32 elements to 1.33e7 at 128 elements; diagonal equilibration holds it near 29.16 across the meshes. The raw stiffness condition number grows from about 2.48e7 to 6.20e9, and diagonal equilibration only reduces it to about 1.39e9 at 128 elements. The stiffness matrix therefore remains strongly ill-conditioned as the mesh is refined. At L=1 m, the dimensional and dimensionless M/K condition numbers are effectively the same; this transformation is primarily changing the QEP frequency/time scaling, not curing the stiffness-matrix h-conditioning.

A left/right generalized-eigenvalue sensitivity indicator is also reported. It uses Frobenius norms in the pencil norm factor and should be read as an upper-bound-style numerical sensitivity indicator, not a physical uncertainty. Its maximum across the first four modes rises from about 7.28e9 at 32 elements to 3.54e12 at 128 elements. This increasing sensitivity indicator, alongside the stiffness conditioning, warns that high-order mode-3 values can remain numerically delicate even when the spectral gates pass and cross-mesh MAC is excellent.

These results support the dimensionless generalized-QEP formulation as a usable candidate for controlled mesh-refinement studies over the tested speeds. They do not establish physical validation. Geometry/material inputs are still illustrative, the hub radius is zero here, and the out-of-plane subsystem is not part of this particular conditioning sweep. The previous state-space solver's near-threshold rejections remain a separate solver-formulation issue.

## Current verification evidence

- Stationary Euler–Bernoulli fundamental frequency matches the analytical cantilever benchmark to relative tolerance 2e-8.
- Independent spectral and Hermite FEM displacement mode shapes were compared on a 401-point common grid.
- Baseline speed sweep: 51 speeds from 0 to 500 rad/s, first eight modes, illustrative a=0.
- The out-of-plane spectral subsystem settles strongly after order 16 in the tested cases. Coupled mode 3 remains more sensitive to basis, order and solver coordinates.
- Legendre mass-matrix conditioning degrades at high order; Jacobi improves mass conditioning but does not alone remove coupled eigenvalue sensitivity.
- Matrix-level quadrature differences are below 3.2e-13 across p=8,12,16,20, both bases and tested speeds.
- GitHub Actions run 116 passed on Python 3.10, 3.11 and 3.12 with 97 tests per version. The refined 491-point mode-veering sweep, dimensionless FEM solver-conditioning diagnostics, FEM mesh/mode-convergence study and existing forward-uncertainty checks all completed successfully. [Run 116](https://github.com/MMIR-DS/rotating-beam-bayesian-inversion/actions/runs/48012753972).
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
python analysis/run_dimensionless_veering.py --configuration benchmark --max-speed-ratio 24.5 --speed-step 0.05 --order 16 --modes 6 --output results/dimensionless_veering_refined
python analysis/run_dimensionless_fem_solver_diagnostics.py --output results/dimensionless_fem_conditioning
python analysis/run_dimensionless_fem_mesh_sensitivity.py --output results/dimensionless_fem_mesh_sensitivity
python analysis/run_forward_uncertainty_checks.py --output results/forward_uncertainty
python analysis/run_identifiability_jacobian_checks.py --output results/identifiability_jacobians
python analysis/run_speed_design.py --output results/speed_design
python analysis/run_mesh_parameter_bias.py --output results/mesh_parameter_bias
```

The p-refinement and conditioning scripts compare Legendre and Jacobi bases by default. The default hub radius is zero unless explicitly supplied. Replace it with a sourced physical value before interpreting results as representative of a particular rotor.

## Research integrity

- Preserve the supplied legacy source as a historical artefact.
- Separate transcription/implementation errors, numerical discretization error, eigen-solver conditioning, and beam-theory model-form error.
- Do not generate and identify synthetic observations using the same discretization and assumptions without an independent reference (avoid the inverse crime).
- Test parameter identifiability across rotation speeds and mode selections before choosing Bayesian inversion parameters.
- Add PINNs, DeepONets, Gaussian processes or other advanced methods only when a demonstrated research question justifies them.


## Stage 4A — dimensionless frequency observations and Jacobian checks

The first Stage 4A implementation uses the parameter vector

$$
\\theta=(\\log\\omega_b,\\bar a,\\alpha),\\qquad
\\omega_b=\\sqrt{\\frac{EI}{\\rho A L^4}},\\quad
\\bar a=\\frac{a}{L},\\quad
\\alpha=\\sqrt{\\frac{AL^2}{I}}.
$$

The numerical realization sets \\(I=AL^2/\\alpha^2\\) and chooses \\(E\\) to obtain the requested \\(\\omega_b\\). This is a coordinate parameterization, not an attempt to identify E and rho separately.

The reference/identifiability.py module provides flapwise-only, coupled axial/in-plane and combined physical-frequency observations at fixed dimensionless speeds. The coupled subsystem uses the mass-whitened QEP. Central differences are used for hub ratio and alpha. At fixed dimensionless speed, the exact scale identity

$$
\\frac{\\partial f}{\\partial\\log\\omega_b}=f
$$

is used for the log-frequency-scale Jacobian column, avoiding finite-difference contamination by eigensolver noise. The Fisher-information helper currently assumes independent relative-frequency noise, \\(\\sigma_i=\\sigma_{\\rm rel}f_i\\).

### Initial structural-hypothesis checks

CI run 134 passed the complete workflow on Python 3.10, 3.11 and 3.12, including 107 pytest tests and the new Stage 4A Jacobian diagnostic. The diagnostic covered 18 combinations: \\(\\alpha\\in\\{31.6,70\\}\\), \\(\\bar a\\in\\{0.05,0.1,0.25\\}\\), and three observation subsets. It used polynomial order 16, six modes per subsystem, and dimensionless speeds \\(\\{0,0.5,1,2,3.13\\}\\). Assumed relative-noise scenarios were \\(10^{-4},10^{-3},10^{-2}\\).

Across all three Python environments:
- The flapwise-only alpha Jacobian column was exactly zero in the stored numerical output. The corresponding flapwise Fisher information has rank 2, as expected for three parameters with no alpha information.
- The coupled-subsystem alpha relative-sensitivity RMS ranged from approximately 0.4079 to 0.5761 across the six alpha/hub configurations. The coupled Fisher information had rank 3 in all tested cases.
- The combined observation set also had rank 3. It adds the independent flapwise information while retaining the coupled subsystem's alpha sensitivity.
- The analytic log-omega derivative matched the frequency vector exactly in the diagnostic output.
- Cross-environment differences in the reported minimum coupled alpha relative-sensitivity RMS were below 6e-6.

These checks support the structural hypothesis for this recovered model and these tested parameter points. They do not yet identify the most informative speed design. The noise sweep is scenario analysis only; with a single common relative-noise multiplier, the Fisher matrix scales as \\(1/\\sigma_{\\rm rel}^2\\), while its normalized geometry and condition structure do not change.

### Interpretation limits and next Stage 4A work

- The speed set from zero to 3.13 is an initial illustrative sample, not a real machine operating envelope.
- Frequencies are currently sorted by value at each speed. Explicit branch tracking and mode-shape observations are still needed before interpreting derivatives near modal crossings or veering.
- FIM comparisons must standardize parameter increments explicitly because raw singular values depend on parameter units/scales.
- Next: compare equal-count speed designs with maxima \\(\\bar\\Omega_{\\max}\\in\\{0.5,1,2,3,5\\}\\), always including zero; report standardized FIM singular spectra, identifiable combinations and parameter correlations for each observation subset and noise scenario.
- Then quantify discretization-induced parameter bias using \\(\\delta\\theta_{\\rm mesh}\\approx J^+\\delta f_{\\rm mesh}\\), with matched FEM mesh observations and verified modal correspondence.
- Bayesian sampling remains deferred.


### Equal-count speed-design results — CI run 139

The speed-design study compares five equal-count designs, each with five equally spaced speed settings including zero and maximum dimensionless speeds \\(0.5,1,2,3,5\\). It evaluates six parameter configurations (\\(\\alpha\\in\\{31.6,70\\}\\), \\(\\bar a\\in\\{0.05,0.1,0.25\\}\\)), three observation subsets, and relative-noise scenarios \\(10^{-4},10^{-3},10^{-2}\\). All three Python CI environments completed the full workflow successfully; their speed-design artifacts were downloaded and compared.

For the combined observations at relative noise \\(10^{-3}\\), the mean log-pseudodeterminant gain relative to the \\(\\bar\\Omega_{\\max}=0.5\\) design was:
- \\(\\bar\\Omega_{\\max}=1\\): 2.68
- \\(\\bar\\Omega_{\\max}=2\\): 5.16
- \\(\\bar\\Omega_{\\max}=3\\): 6.43
- \\(\\bar\\Omega_{\\max}=5\\): 7.77

At the same points, the mean condition number of the standardized whitened Jacobian's identifiable subspace fell from approximately 322 at maximum 0.5 to 84.2, 24.4, 13.0 and 6.68 at maxima 1, 2, 3 and 5, respectively. Coupled-only observations showed a mean log-pseudodeterminant gain of 8.19 at maximum 5; flapwise-only showed 6.93 but remained rank 2. Coupled and combined observations remained rank 3 in all tested configurations.

These results indicate increasing local information over the tested dimensionless design range under the selected parameter scaling and relative-frequency observation model. They do not establish an optimum: the tested range ends at 5, and information may not continue to improve monotonically outside it. Nor do they establish a physical operating schedule. The designs hold \\(\\bar\\Omega\\) fixed while differentiating \\(\\log\\omega_b\\), which differs from an experiment at fixed physical RPM.

The three CI environments agreed closely: the maximum observed cross-environment spread in the log-pseudodeterminant for a matched design/configuration/subset/noise case was approximately 0.0031. A common relative-noise multiplier scales all singular values and FIM magnitudes but does not change rank, condition number or parameter-correlation geometry in this independent relative-noise model. The noise values remain scenarios, not measured data.

The speed-design artifacts include full standardized singular spectra, identifiable-subspace condition numbers, parameter correlations and scaled-coordinate uncertainty proxies. The parameter scales are \\( (0.01,0.01,0.01\\alpha) \\) for \\( (\\log\\omega_b,\\bar a,\\alpha) \\); these are local comparison increments, not priors.

### FEM mesh-error propagation into parameter bias — implementation added

The reference/mesh_bias.py module implements two-mesh Richardson extrapolation and local linearized parameter-bias calculations. The analysis/run_mesh_parameter_bias.py script is the next exploratory diagnostic. It:
- computes coupled FEM frequencies on 96- and 128-element meshes for the six Stage 4A parameter configurations and the union of candidate speed points;
- matches FEM modes between meshes with common-grid displacement MAC and Hungarian assignment;
- assumes an \\(h^2\\) Richardson rate, consistent with the previously observed mode-3 trend, and estimates the 128-element frequency error;
- propagates the extrapolated-minus-finite-mesh frequency residual through the spectral order-16 Jacobian, reporting both unweighted and relative-frequency-weighted scaled-coordinate parameter shifts.

This extrapolation is an estimate, not an error bound. The \\(h^2\\) rate is not re-estimated independently at every parameter/speed point in this first implementation. The expensive diagnostic is enabled only in the Python 3.12 CI job; its helper functions and tests run in the full Python-version matrix. Results will be interpreted only after the CI artifact is inspected. The calculation uses coupled observations because this subsystem carries \\(\\alpha\\) sensitivity; a separate flapwise-only discretization-bias check remains possible.

The bias convention is \\(\\delta f=f_{\\rm Richardson}-f_{128}\\), so \\(\\delta\\theta\\approx J^+\\delta f\\) is the local parameter shift required to compensate for the finite-mesh frequency error. The result depends on the chosen parameter scaling, observation weighting and local linearization. It is not a posterior uncertainty or a physical parameter estimate.


### Stage 4A FEM mesh-error propagation results — CI run 145

The revised mesh-bias diagnostic completed successfully in the Python 3.12 job of [CI run 145](https://github.com/MMIR-DS/rotating-beam-bayesian-inversion/actions/runs/48026252928); the complete workflow passed on Python 3.10, 3.11 and 3.12. The expensive FEM mesh-bias calculation is intentionally enabled only on Python 3.12. It produced 360 mesh-frequency rows (six parameter configurations × 15 union speed points × four coupled modes) and 90 parameter-bias rows (six configurations × five equal-count speed designs × three relative-noise scenarios).

At every tested speed and configuration, spectral-to-FEM matched displacement MAC was at least 0.999999999897 and cross-mesh matched MAC at least 0.999999999875. The four-mode correspondence is therefore unambiguous under the selected common-grid displacement metric for these cases.

The estimated 128-element relative mesh error has an RMS of approximately 3.13e-6 across each design and a maximum absolute value of approximately 6.275e-6. Modes 3 and 4 dominate the estimated error; modes 1 and 2 are generally smaller. The extrapolation assumes p=2 from the earlier baseline mode-3 convergence trend. This rate was not independently re-estimated for every parameter/speed/mode, so these remain Richardson estimates, not certified bounds.

For the three assumed relative-noise scenarios, the mesh-error RMS is 3.13% of sigma_rel=1e-4, 0.313% of sigma_rel=1e-3, and 0.0313% of sigma_rel=1e-2. The maximum observed relative mesh residual is 6.275% of the smallest assumed noise level. These are comparisons against scenario assumptions, not measured sensor noise.

The local weighted linearized parameter-bias norm in the declared scaled coordinates ranges from approximately 6.2e-4 to 8.6e-4. All 90 bias cases have relative-Jacobian rank 3. The mean condition number of the coupled-observation relative Jacobian decreases from about 283 for maximum speed 0.5 to about 4.94 for maximum speed 5. The common relative-noise multiplier cancels from this weighted least-squares bias estimate; the reported parameter shift is therefore identical across the three noise rows for a given design/configuration. It must not be confused with posterior uncertainty.

Within the tested dimensionless designs, maximum speed 5 remains the most attractive candidate: it has the best conditioning and the smallest or near-smallest mesh-bias norm, with no observed loss of rank. This is not an optimum proof and is not a physical RPM recommendation. The Jacobian uses fixed dimensionless speed, the frequency observations are locally ordered rather than branch-tracked across speed, and the beam parameters remain illustrative.

An earlier CI run 143 failed the mesh-bias step at dimensionless speed 5 and 128 elements on the scaled real-part gate. The revised run 145 passed that calculation without relaxing the numerical gate. The cause of the earlier rejection is not attributed to mode matching alone.

Bayesian sampling remains deferred until branch-aware Jacobians, physical operating conditions, model-form discrepancy and defensible observation/noise assumptions are addressed.


## Stage 4B — branch-aware modal sensitivities (implementation under validation)

The Stage 4A frequency-sorted Jacobian is now retained as a comparator, while a separate branch-aware path has been added on `stage4b-branch-aware-jacobians`.

The new `reference/branch_identifiability.py` uses the same mass-whitened dimensional spectral QEP as Stage 4A. It:
1. Initializes modal labels from the zero-speed frequency ordering.
2. Continues the six coupled modes across an ordered dimensionless-speed grid using mass-weighted complex MAC and Hungarian assignment.
3. Matches each plus/minus parameter-perturbed modal family to the baseline zero-speed branch labels using MAC.
4. Computes central-difference sensitivities on persistent branches, then maps the derivative rows back to the baseline frequency-sorted observation order at each target speed. This permits a direct, row-consistent comparison with Stage 4A.
5. Records minimum continuation and parameter-correspondence MAC values and rejects cases below the configured MAC gate.

The new `analysis/run_branch_aware_jacobians.py` compares branch-aware and independently frequency-sorted derivatives for all six Stage 4A parameter configurations, across the five equal-count speed designs. It also tests three hub-ratio and three relative-alpha finite-difference step sizes and compares standardized coupled-observation FIM rank, condition number and log-pseudodeterminant.

The continuation grid defaults to a 0.125 dimensionless-speed increment over the tested 0–5 range. This is a numerical tracking resolution, not a physical operating-speed claim. No branch-aware numerical results are claimed until CI run artifacts are inspected. The new tests run in the regular Python matrix; the more expensive six-configuration sensitivity study is configured for Python 3.12 only.

Open limitations: this Stage 4B study still uses the illustrative beam realization, six retained modes, and local parameter perturbations. MAC-based continuation is a numerical branch-labeling convention; low MAC, near-degenerate subspaces, or sensitivity to tracking-grid resolution must be reported rather than concealed. Bayesian sampling remains deferred.


### Stage 4B near-veering stress test — CI run 152

The dedicated near-veering diagnostic completed successfully in [CI run 152](https://github.com/MMIR-DS/rotating-beam-bayesian-inversion/actions/runs/48045059221). The complete pytest and numerical workflow passed on Python 3.10, 3.11 and 3.12; the expensive near-veering study ran on Python 3.12.

The stress test used the illustrative comparison configuration \(\alpha=70,\ \bar a=0.1\), six coupled modes, polynomial order 16, and a 491-point tracking grid from \(\bar\Omega=0\) to 24.5 with increment 0.05. Seven target speeds concentrated around the previously identified tracks-3/4 veering region: 22.5, 23.0, 23.25, 23.5, 23.75, 24.0 and 24.5.

Results:
- Minimum baseline continuation MAC: 0.997015.
- Minimum perturbed continuation MAC: 0.997003.
- Minimum zero-speed parameter-family match MAC: 0.999999999999987.
- Branch-aware and independently frequency-sorted Jacobian derivatives were identical at every tested target speed and for every tested hub-ratio/alpha finite-difference step; maximum relative difference was zero in the stored output.
- Both Jacobians gave FIM rank 3, identifiable-subspace condition number 5.98378 and log-pseudodeterminant 22.31217 under the declared parameter scaling and relative-noise scenario.
- Hub-ratio step sensitivity relative to the smallest step was at most 1.90e-4. Alpha step sensitivity was 4.36e-4 at step 0.07 and 3.90e-2 at step 0.7, indicating that the largest alpha step is too coarse for a stable local derivative. The smallest step (0.007) is retained for the reported FIM comparison.

Interpretation: although the tracked modes exchange bending/axial polarization through the veering region, the local parameter perturbations tested here did not change the frequency ordering at the observation points. Therefore frequency-sorted and branch-aware finite differences coincided. This is a configuration-specific consistency result, not proof that frequency sorting is generally safe near veering or for other parameter perturbations.

The current diagnostic records assigned MAC values but not the best-versus-second-best assignment margin. High assigned MAC is reassuring but does not by itself quantify assignment uniqueness in a near-degenerate subspace. A margin diagnostic remains an open robustness check before closing Stage 4B. The benchmark speed is dimensionless and illustrative, not a physical RPM recommendation. The reconstructed Euler–Bernoulli model remains simulation-only; no experimental validation is claimed. Bayesian inversion remains deferred.


### Coupled-mode observation-subset identifiability — CI run 174

The new `analysis/run_coupled_mode_subset_identifiability.py` diagnostic completed successfully in the Python 3.12 job of [CI run 174](https://github.com/MMIR-DS/rotating-beam-bayesian-inversion/actions/runs/48076127621). The full workflow and pytest suite passed on Python 3.10, 3.11 and 3.12. The expensive mode-subset diagnostic ran only on Python 3.12.

The study used six illustrative configurations (\(\\alpha=31.6,70\), \(\\bar a=0.05,0.1,0.25\)), six coupled modes, order-16 Legendre spectral discretization, 15 target dimensionless speeds from 0 to 5, and five equal-count speed designs. Branch labels were initialized at rest and continued using mass-weighted complex MAC. At rest, modes were classified by axial mass fraction: bending-dominated \(\\leq0.2\), axial-dominated \(\\geq0.8\), and mixed otherwise. No mixed branches occurred in these configurations:
- For \(\\alpha=31.6\), branches 3 and 6 were axial-dominated; branches 1, 2, 4 and 5 were bending-dominated.
- For \(\\alpha=70\), branch 4 was axial-dominated; branches 1, 2, 3, 5 and 6 were bending-dominated.

The branch character remained strongly separated through the tested maximum speed 5. At that speed, axial-dominated branches retained at least 95.96% axial mass participation for \(\\alpha=31.6\) and 99.16% for \(\\alpha=70\); bending-dominated branches retained at least 99.87% and 99.98% bending participation, respectively. The minimum branch continuation MAC across the six configurations was at least 0.999973.

### Observation-subset results

At the maximum tested speed ratio 5, median FIM diagnostics across the six configurations were:

| Coupled frequency subset | Formal numerical rank | Median identifiable-subspace condition | Median smallest/largest singular-value ratio |
|---|---:|---:|---:|
| All six modes | 3 | 5.37 | 0.186 |
| Bending-dominated at rest | 3 | 2,154 | 0.000669 |
| Axial-dominated at rest | 3 | 15,563 | 0.0000643 |

All subsets are formally full rank under the floating-point rank tolerance, but the bending-only and axial-only problems are severely ill-conditioned. Formal rank 3 must not be mistaken for practically robust identifiability.

The median scaled-coordinate standard-deviation proxy for the alpha coordinate at maximum speed 5 was approximately 0.0455 using all six modes, 43.97 using bending-dominated modes only, and 13.79 using axial-dominated modes only. These are inverse-FIM local linear proxies in the declared standardized coordinates, not posterior standard deviations, priors, or physical parameter uncertainty. The two subsets each lose substantial information and become highly correlated; the full mode set combines complementary sensitivities and is much better conditioned.

For the all-six-mode subset, median condition improves from approximately 333 at maximum speed 0.5 to 5.37 at maximum speed 5. Bending-only also improves with speed (median condition approximately 587,014 to 2,154), while axial-only remains very poorly conditioned (approximately 38,114 to 15,563). These are local frequency-only results under the selected relative-noise scenario \(10^{-3}\) and parameter scales \((0.01,0.01,0.01\\alpha)\), not measured noise or a real-machine speed recommendation.

### Interpretation and limitations

The perfect-clamp assumption can materially bias frequencies when support stiffness is not large relative to beam stiffness. Root compliance should therefore be tested as a nuisance parameter rather than silently fixed. The forward frequency-shift diagnostic is frequency-ordered; branch identity is checked separately below.

The model covers both bending subsystems and the coupled axial/in-plane dynamics, with one common Kelvin–Voigt root relaxation time and isotropic transverse/rotational support stiffness. It omits distributed material damping, independent support loss factors, support mass/inertia, sensor transfer functions and experimental calibration.

### Branch identity verification

CI run [48103700666](https://github.com/MMIR-DS/rotating-beam-bayesian-inversion/actions/runs/48103700666) passed the full test suite on Python 3.10, 3.11 and 3.12 and ran the branch-tracking diagnostic on Python 3.12. Artifact ID: 16184619951.

The refined diagnostic used eight tracked modes and a dimensionless speed step of 0.05 over 0–3, for six parameter configurations, both subsystems, and root stiffness ratios 100, 1,000 and 100,000.

- Minimum transition MAC across all 36 subsystem/configuration/stiffness cases: 0.9999947.
- Minimum row-wise assignment margin: 0.9877.
- Minimum zero-speed parameter-family match MAC across perturbations in log-frequency scale, hub ratio, alpha, root stiffness and support relaxation time: 0.9999863.
- Frequency-order switches occurred only in the coupled subsystem for alpha=31.6 and root stiffness ratio 1,000, over speed intervals in the range 2.5–3.0 depending on hub ratio. MAC continuation remained near 1, showing that branch identity can be maintained while frequency order changes.
- The earlier six-mode, 0.25-step sweep had produced very low MAC in these cases. Increasing the tracked set to eight modes and refining the speed grid resolved that ambiguity; the coarse diagnostic is not used for inverse derivatives.

This is a numerical branch-identity result, not evidence that real sensors can observe or separate these modes. It also does not establish parameter identifiability.

### Fixed-physical-speed nuisance FIM and mode-shape pilot

CI run [48107335984](https://github.com/MMIR-DS/rotating-beam-bayesian-inversion/actions/runs/48107335984) passed the full test suite on Python 3.10, 3.11 and 3.12 and ran the numerical diagnostics on Python 3.12. Artifact ID: 16189635547.

The pilot used two illustrative cases (\(\alpha=31.6,70\), hub ratio0.1), root stiffness ratios \(\kappa_u=\kappa_v=\kappa_\theta=1000\), common physical support relaxation time \(t_r=10^{-3}\) s, order10, eight tracked modes, and five baseline dimensionless speed points \((0,0.5,1,2,3)\). Seven local parameters were considered: \((\log\omega_b,\bar a,\alpha,\log\kappa_u,\log\kappa_v,\log\kappa_\theta,\log t_r)\). All perturbations were evaluated at fixed physical speeds, with dimensionless target speeds recomputed for each parameter set.

Observation scenarios:
- Damped-frequency noise: relative \(10^{-3}\).
- Modal damping-ratio noise: absolute \(10^{-3}\).
- Normalized complex mode-shape noise: absolute \(10^{-3}\).
- Parameter comparison scales: \((0.01,0.01,0.01\alpha,0.1,0.1,0.1,0.1)\).

The shape operator uses idealized point displacements at \(x/L=(0.25,0.5,0.75,0.9)\), normalized by each modal component's spatial \(L^2\) norm over 401 points. Real and imaginary components are included. Coupled branches are classified at zero speed by axial/bending mass participation; mixed branches are omitted from this simple channel model. Out-of-plane branches use the flapwise displacement component. Mode phases are aligned to the baseline zero-speed branch.

**Frequency and damping results**

- Out-of-plane frequency-only and damping-only observations have formal rank5, because they do not depend on \(\alpha\) or axial root stiffness \(\kappa_u\).
- Coupled frequency-only observations have rank7 but condition numbers 24,854 (\(\alpha=31.6\)) and 6,145 (\(\alpha=70\)).
- Combined damped-frequency and damping-ratio observations have rank7 with condition numbers 3,160 and 1,511.
- Without shape data, the strongest parameter correlation is between \(\alpha\) and \(\log\kappa_u\): -0.988 and -0.947.

**Mode-shape and combined results**

| Observation set | Rank (\(\alpha=31.6\)) | Condition (\(\alpha=31.6\)) | Rank (\(\alpha=70\)) | Condition (\(\alpha=70\)) |
|---|---:|---:|---:|---:|
| Coupled shape only | 7 | 840 | 7 | 5,965 |
| Out-of-plane shape only | 5 | 1,017 | 5 | 1,017 |
| Combined shape only | 7 | 901 | 7 | 7,456 |
| Combined frequency + shape | 7 | 408 | 7 | 422 |
| Combined frequency + damping + shape | 7 | 408 | 7 | 421 |

Adding normalized shape observations substantially improved the local conditioning under these idealized assumptions. The \(\alpha\)–\(\log\kappa_u\) correlation fell to approximately -0.337 (\(\alpha=31.6\)) and -0.329 (\(\alpha=70\)) for frequency-plus-shape observations. Shape-only observations still had a strong \(\log\omega_b\)–\(\log t_r\) correlation (-0.972 and -0.982), so the combined measurement sets are more informative than shape-only.

Branch-tracked and frequency-sorted Jacobians were identical for the selected five target speeds. This is design-specific and does not establish equivalence near all crossings. The baseline and perturbed branch tracking remained strong (minimum transition MAC about0.999995; minimum zero-speed parameter-match MAC about0.9999999).

All Jacobian/FIM additivity checks passed: combined frequency+damping, frequency+shape, damping+shape and frequency+damping+shape FIMs equal the sums of their component FIMs to relative errors below \(6\times10^{-16}\).



### Finite-difference step sensitivity

CI run [48107785331](https://github.com/MMIR-DS/rotating-beam-bayesian-inversion/actions/runs/48107785331) passed all three Python test matrices and ran a doubled-step comparison (2h versus h) for the seven-parameter fixed-physical-speed Jacobians. Artifact ID: 16190585167.

- Combined frequency+shape Jacobians changed by at most about 0.0033% across the two configurations; combined frequency+damping+shape showed the same order of stability.
- Frequency-only Jacobians changed by at most about 0.0041%.
- Shape-only Jacobians were more step-sensitive: up to 2.74% for α=31.6 and 0.103% for α=70. Damping-only Jacobians changed by up to 1.99% and 0.088%, respectively.
- Minimum branch continuation MAC remained above0.999995, and parameter-family match MAC remained above0.999999.

The combined frequency+shape result is stable under this step-doubling check. Shape-only and damping-only sensitivities, especially the α derivative at α=31.6, deserve a finer step sweep before being treated as converged.

### Sensor-position sensitivity screening

CI run [48108455700](https://github.com/MMIR-DS/rotating-beam-bayesian-inversion/actions/runs/48108455700) passed all three Python test matrices and ran a four-layout screening on Python 3.12. Artifact ID: 16190515395.

The screening held the sensor count at four and compared baseline-spread \([0.25,0.5,0.75,0.9]\), tip-biased \([0.5,0.7,0.85,0.95]\), midspan \([0.2,0.4,0.6,0.8]\), and root-biased \([0.1,0.2,0.3,0.4]\) layouts. It used one illustrative configuration (\(\alpha=31.6,\bar a=0.1\)) and the same fixed-physical-speed, seven-parameter FIM assumptions.

| Layout | Combined frequency + shape condition | Log-pseudodeterminant | Shape-only condition |
|---|---:|---:|---:|
| Baseline-spread | 408 | 39.764 | 901 |
| Tip-biased | 273 | 37.290 | 568 |
| Midspan | 367 | 40.867 | 1,025 |
| Root-biased | 339 | 43.247 | 1,842 |

No single layout dominates every criterion. Tip-biased sensors gave the best condition number for the combined frequency+shape set and the best shape-only condition. Root-biased sensors gave the highest log-pseudodeterminant and reduced the \(\alpha\)–\(\log\kappa_u\) correlation to about -0.199, but had the weakest shape-only condition. These are trade-offs within an idealized equal-noise point-sensor model, not physical placement recommendations.


**Correction and limitations**

An earlier combined-observation FIM pass mistakenly assigned the damping noise level to frequency rows; those combined FIM values were invalid and are superseded. The corrected mixed-noise implementation has regression tests for Jacobian and FIM additivity.

These are local linear FIM results under illustrative noise and parameter scales, not posterior uncertainty or experimental validation. The point-shape operator does not include sensor transfer functions, spatial averaging, sensor orientation/cross-axis sensitivity, excitation/observability, correlated noise or calibration. The assumed support model is isotropic in transverse/rotational stiffness with one common relaxation time. Formal rank7 does not imply a well-calibrated posterior or practical observability.

Next: test finite-difference step convergence, vary sensor positions and shape-noise/covariance assumptions, and add realistic sensor observation operators before Bayesian inversion. The strong \(\alpha\)–axial-support correlation without shapes should remain a central model-identifiability caveat. Bayesian sampling remains deferred.

Implementation: reference/compliant_root_rotating_beam.py, reference/compliant_root_mode_tracking.py, reference/compliant_root_inverse.py, analysis/run_compliant_root_damping_checks.py, analysis/run_compliant_root_branch_tracking.py, analysis/run_compliant_root_nuisance_fim.py, analysis/run_compliant_root_sensor_position_sweep.py, tests/test_compliant_root_rotating_beam.py, tests/test_compliant_root_mode_tracking.py, tests/test_compliant_root_inverse.py, and .github/workflows/compliant-root-damping.yml. Validated shape/FIM CI run 48107335984 passed all three Python versions; artifact ID 16189635547. Draft PR #4 remains open and unmerged.
