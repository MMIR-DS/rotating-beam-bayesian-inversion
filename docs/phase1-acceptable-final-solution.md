# Phase 1 — acceptable final-solution contract

**Status:** frozen before any FEM-to-Galerkin inverse-recovery execution.
**Scope:** deterministic software checks and noise-free recovery only. No stochastic/noisy observations, pilot, Monte Carlo, or coverage study.

## 1. Parameter coordinates and bounds

The optimizer works in the seven coordinates

\[
\psi=(\log\omega_b,\ a/L,\ \alpha,\ \log\kappa_u,\ \log\kappa_v,\ \log\kappa_\theta,\ \log\tau_r).
\]

The following closed optimizer bounds are fixed for this phase:

| Coordinate | Lower | Upper |
|---|---:|---:|
| \(\log\omega_b\) | \(\log 0.5\) | \(\log 2\) |
| \(a/L\) | 0.01 | 0.30 |
| \(\alpha\) | 10 | 100 |
| \(\log\kappa_u\) | \(\log 10\) | \(\log 10^5\) |
| \(\log\kappa_v\) | \(\log 10\) | \(\log 10^5\) |
| \(\log\kappa_\theta\) | \(\log 10\) | \(\log 10^5\) |
| \(\log\tau_r\) | \(\log 10^{-5}\) | \(\log 10^{-1}\) |

These are search bounds, not priors. They are fixed before recovery and are not changed in response to results.

## 2. Invalid trial handling

A trial is invalid if any of the following occurs: parameter vector is non-finite or outside the closed bounds; model assembly/eigensolution raises; selected eigenvalues are non-finite or violate the model stability check; a required branch cannot be tracked; sensor reference is invalid; or the residual/Jacobian is non-finite.

Invalid trials return a finite optimizer penalty and a recorded reason. They do **not** count as failed fits. A start is judged only from its final optimizer result.

## 3. Acceptable final solution — fixed criteria

Each of the 12 pre-specified starts is assessed independently. A start is acceptable only if **all** conditions hold:

1. **Optimizer termination:** SciPy least-squares reports a successful termination (status 1–4), with finite final coordinates, cost and optimality.
2. **First-order convergence:** scaled infinity norm of the final least-squares gradient is at most \(10^{-8}\). The implementation must compute this explicitly from the final residual and Jacobian; the termination message alone is insufficient.
3. **Forward numerical residual:** maximum normalized quadratic-eigenvalue residual across every fitted speed, subsystem and selected mode is at most \(10^{-8}\). For a mode \((\lambda,q)\), use
   \[
   r_{QEP}=\frac{\|(\lambda^2M+\lambda C+K)q\|_2}
   {( |\lambda|^2\|M\|_F+|\lambda|\|C\|_F+\|K\|_F )\|q\|_2}.
   \]
4. **Bounds:** every final coordinate is strictly interior, at least \(10^{-6}\) of its coordinate range from either bound. A boundary solution is not acceptable.
5. **Mode tracking:** minimum continuation MAC is at least 0.5, and the minimum assigned-versus-best-alternative MAC margin is at least 0.1, at every required transition and subsystem. Any missing/ambiguous branch makes that start unacceptable.
6. **Finite observations:** all fitted observation blocks and their final residuals are finite.

The observation-space residual RMS and relative residual are always reported. They are **not** compared with the unknown truth and do not determine acceptance: FEM-to-Galerkin model/discretization discrepancy is measured and reported before fitting. The QEP residual above is the fixed numerical residual gate.

A fit is counted as failed only if none of its 12 starts yields an acceptable final solution. Individual unacceptable starts remain in the run record with their reason. No invalid trial is counted as a failed fit.

## 4. Starting points and truth blindness

Use 12 deterministic Latin-hypercube starts in the bounded transformed coordinates, generated from the frozen seed in the experiment configuration. The true parameter vector is not inserted as a start, used to rank starts, or used in the acceptable-solution predicate.

All acceptable starts are retained and reported. The best-cost acceptable start may be identified for a compact summary, but it does not replace the per-start results.

## 5. FEM-to-Galerkin discrepancy, before fitting

Before any optimizer call, evaluate the FEM-generated noise-free observations and the order-10 spectral-Galerkin model at the same declared parameter configuration and observation design. Report, by subsystem, speed, mode and observation type:

- absolute frequency discrepancy and relative frequency discrepancy;
- absolute damping-ratio discrepancy;
- complex sensor-shape discrepancy after the same scale/phase-invariant alignment;
- aggregate RMS and maximum discrepancies.

This is a forward cross-discretization diagnostic, not a fitted result. Save it before starting optimization. Also report the order-12 comparison separately; do not use fitted parameters to define the pre-fit discrepancy.

## 6. Parameter recovery reporting

For every acceptable start, report all seven parameter estimates in physical coordinates, absolute and relative error, objective cost, observation residuals, gradient norm, QEP residual, bound distances, minimum MAC and assignment margin, runtime and evaluation counts.

Truth is used only after optimization, for the explicitly labelled recovery-error table. It is not used in the optimizer, bounds, start generation, branch assignment, or final-solution acceptance.

## 7. Stop conditions

Stop without changing any tolerance if a software check, FEM convergence check, pre-fit discrepancy calculation, or recovery acceptance check fails. Report the exact failed check, evidence and affected cases. Do not start noisy runs.
