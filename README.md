# Rotating Beam — Independent Reconstruction & Bayesian Inverse Research

Research code for reconstructing and extending a rotating cantilever-beam model with gyroscopic effects.

## Current status (7 December 2026)

| Stage | Status |
|-------|--------|
| Stage 1 – Recover reported mathematical formulation | **Complete** |
| Stage 2 – Audit legacy Python implementation | **First-pass complete** |
| Stage 3 – Independent reference implementation & verification | **In progress** |
| Stage 4 – Inverse identifiability & Bayesian study | Not started |

### What is now available

- `original/rotating_blade_fem_updated.py` — supplied legacy implementation, **preserved unchanged**.
- `reference/rotating_beam_reference.py` — **new clean reconstruction** of the report formulation.
- `tests/test_rotating_beam_verification.py` — checks against the legacy code (documents known gaps).
- `tests/test_reference_formulation.py` — independent verification of the new reference model.

### Reference implementation highlights

The new `reference/` module implements the recovered report equations with:

1. **Hub radius `a` as a first-class parameter**  
   Centrifugal tension: $\rho A \Omega^2 [a(L-x) + (L^2-x^2)/2]$.

2. **Correct coupled rotating stiffness**  
   $K_\text{rot} = K_\text{elastic} + \Omega^2 (S - M)$.

3. **Separate out-of-plane (flapwise) subsystem**  
   $M_w \ddot{w} + [K_w + \Omega^2 S_w] w = 0$.

4. Only classical consistent mass and classical Galerkin gyroscopic matrices (research variants deferred).

### Known remaining work

- Global spectral validation across a range of rotation speeds and hub radii.
- Mode-tracking robustness near crossings.
- Independent high-fidelity reference (e.g. refined Rayleigh–Ritz or spectral) for absolute error assessment.
- Multi-speed identifiability study and error-aware Bayesian inversion (Stage 4).

## Install and run

Python 3.10+ recommended.

```bash
python -m pip install -r requirements.txt
python -m pytest -q
```

Run the legacy comparison script (unchanged):

```bash
python original/rotating_blade_fem_updated.py
```

## Research integrity

- The legacy script is treated as a historical artefact; all corrections live in `reference/`.
- Do not interpret same-formulation mesh-convergence comparisons as independent physical validation.
- Separate algebraic/implementation error, discretisation error, and beam-theory model-form error before claiming inverse results.

## Scope

Physical configuration: radially mounted cantilever beam attached to a rotating hub, retaining both in-plane and out-of-plane bending. Simulation-only study; no experimental laboratory data is currently available.
