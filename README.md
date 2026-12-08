# Rotating Beam — Independent Reconstruction & Bayesian Inverse Research

Research code for independently reconstructing the rotating cantilever-beam formulation recovered from the supplied report, validating numerical implementations, and preparing an error-aware inverse-identification study.

## Current status

| Stage | Status |
|---|---|
| Stage 1 — Recover reported mathematical formulation | Complete |
| Stage 2 — Audit legacy Python implementation | First-pass complete |
| Stage 3A–3D — Independent FEM, spectral checks, mode tracking and baseline sweeps | Implemented; baseline studies complete |
| Stage 3E — Independent discretization and model-form assessment | Complete for illustrative reconstructed Euler–Bernoulli numerical checks; no physical validation |
| Stage 4A — Dimensionless forward observations and Jacobian checks | Exploratory speed-design and FEM mesh-bias studies implemented and inspected; physical operating envelope and branch-aware Jacobians remain open |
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

### Coarse-mesh discretization bias — CI run 163

The follow-up experiment targets the under-resolved regime rather than relying only on the earlier 96/128-element comparison. It evaluates 8-, 16-, 32- and 64-element mass-whitened FEM meshes for the six Stage 4A configurations (\(\alpha=31.6,70\), \(\bar a=0.05,0.1,0.25\)), four coupled modes and the union of the five equal-count speed designs. FEM modes are matched to the order-16 spectral reference using common-grid displacement MAC and Hungarian assignment. The full workflow passed on Python 3.10, 3.11 and 3.12; the new coarse-mesh diagnostic ran in the Python 3.12 job of [CI run 163](https://github.com/MMIR-DS/rotating-beam-bayesian-inversion/actions/runs/48053548824).

The experiment generated 1,440 mesh-frequency rows and 360 parameter-bias/noise rows. Across the full mesh/configuration/speed set:
- The maximum absolute relative frequency discrepancy from the primary reference was approximately 0.1607% at 8 elements, 0.04016% at 16, 0.01004% at 32 and 0.002510% at 64.
- The corresponding RMS relative discrepancies were approximately 0.08569%, 0.02012%, 0.005006% and 0.001252%.
- Modes 3 and 4 dominate the coarse-mesh error. Their maximum discrepancies were approximately 0.1607% at 8 elements and 0.04016% at 16; modes 1 and 2 were substantially more accurate.
- The minimum matched spectral-to-FEM displacement MAC was 0.99999787. The maximum selected QEP residual was 1.46e-15 and the maximum normalized real-part diagnostic was 8.31e-11.

The primary reference is the p=2 Richardson extrapolation from the 32/64-element pair. This assumed-order estimate is checked independently against the order-16 spectral solution: the maximum absolute relative spectral-versus-Richardson difference over all rows was 6.28e-7. This close cross-method agreement supports the reference for this tested configuration set, but it is not a mathematical error bound and does not validate the physical beam model.

The 8/16/32/64 sequence also reports observed order, fit quality and monotonicity. Modes 3 and 4 showed monotone increments in all tested cases, with fitted observed orders ranging approximately from 2.00 to 3.96 and high fit R-squared. Mode 1 had four non-monotone cases among 90 configuration/speed combinations, so a fitted order should not be imposed uniformly. The p=2 extrapolation is retained as the declared common reference; the sequence diagnostics make its assumptions visible rather than silently fitting a different order at every point.

For the local parameter-bias calculation, the frequency residual is projected through the relative-frequency-weighted Stage 4A Jacobian. The Mahalanobis norm of the fitted component is bounded by the norm of the full residual, as expected from orthogonal projection. At assumed relative noise \(\sigma_{rel}=10^{-3}\), across the 30 configuration/design combinations:
- 8 elements: fitted-bias Mahalanobis norm 3.697–3.726; conservative full-residual bound 3.810–3.847.
- 16 elements: 0.891–0.900; conservative bound 0.894–0.903.
- 32 elements: 0.222–0.225.
- 64 elements: 0.0555–0.0561.

These values scale inversely with the assumed noise level: the tested scenarios are \(10^{-4},10^{-3},10^{-2}\), not measured sensor-noise estimates. Thus, under the \(10^{-3}\) scenario, the 8-element discretization error is larger than the noise scale in the fitted identifiable component, while the 16-element result is just below one noise standard deviation. At \(10^{-2}\), even the 8-element projected bias is below one; at \(10^{-4}\), the 8- and 16-element biases are materially larger than one. This is a scenario comparison, not a universal mesh recommendation.

The linearized scaled-coordinate parameter shifts are local diagnostics, not posterior estimates or priors. They depend on the chosen parameter scales \((0.01,0.01,0.01\alpha)\), observation set and Jacobian conditioning. In particular, the hub-ratio shift can be appreciable for the 8-element mesh in the lowest-speed design. The results support retaining discretization error explicitly in any future inverse study and avoiding a coarse forward mesh when the intended relative observation noise is around \(10^{-3}\) or smaller.

The historical 96/128-element diagnostic above remains useful for near-converged mesh behavior; run 163 adds the missing coarse regime and uses the mass-whitened FEM solver. Neither study includes experimental validation, root compliance, damping or Timoshenko model-form discrepancy. The next identifiability step is to distinguish fixed dimensionless-speed designs from experiments at fixed physical rotation speed before making any operating-speed recommendation.


### Fixed physical shaft-speed sensitivity — CI run 168

The earlier Stage 4A speed-design Jacobians held dimensionless speed \(\\bar\\Omega\) fixed while differentiating \(\\log\\omega_b\). The follow-up computes the alternative experiment in which physical shaft speed \(\\Omega\) is held fixed. The chain rule is

\[
\\left.\\frac{\\partial f}{\\partial\\log\\omega_b}\\right|_{\\Omega}
= f-\\bar\\Omega\\left.\\frac{\\partial f}{\\partial\\bar\\Omega}\\right|_{\\omega_b}.
\]

The implementation was validated in [CI run 168](https://github.com/MMIR-DS/rotating-beam-bayesian-inversion/actions/runs/48074232457), which passed on Python 3.10, 3.11 and 3.12. The full test suite passed in all three environments; the fixed-physical-speed numerical diagnostic ran in Python 3.12.

Across the six parameter configurations (\(\\alpha=31.6,70\), \(\\bar a=0.05,0.1,0.25\)) and all five maximum-speed designs, the chain-rule Jacobian agreed with a direct finite difference that adjusted dimensionless speed to keep physical shaft speed constant:
- Relative L2 discrepancy ranged from approximately \(2.05\\times10^{-6}\) to \(7.63\\times10^{-6}\).
- Maximum absolute difference normalized by the frequency scale ranged from approximately \(4.64\\times10^{-6}\) to \(3.63\\times10^{-5}\).
- Changing the dimensionless-speed derivative step from \(10^{-4}\) to \(3\\times10^{-4}\) or \(10^{-3}\) changed the derivative by at most approximately 0.124% in the tested configurations.

The fixed-physical-speed and fixed-dimensionless-speed FIMs retained the same ranks in all 90 configuration/design/observation-subset rows: flapwise-only rank 2; coupled-only and combined rank 3. Their design trends were nearly unchanged. Averaged over the six configurations, the fixed-physical-speed combined-observation log-pseudodeterminant gain relative to maximum speed 0.5 was approximately 2.68, 5.15, 6.41 and 7.71 for maximum dimensionless speeds 1, 2, 3 and 5, respectively. The corresponding coupled-only gains were approximately 2.72, 5.32, 6.70 and 8.13; flapwise-only gains were approximately 2.63, 4.94, 5.99 and 6.93.

Thus, maximum dimensionless speed 5 remains the best of the five tested designs under both experimental conventions. The fixed-physical-speed correction makes only a small difference to these local information metrics; it does not overturn the earlier trend. This is not an optimum proof, and \(\\bar\\Omega_{max}=5\) is not a real-machine RPM recommendation. The beam configurations, noise level \(10^{-3}\), and parameter increments are illustrative scenarios, not measured system specifications or priors. The analysis remains a local frequency-only identifiability study for the reconstructed Euler–Bernoulli model.
