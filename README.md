# Rotating Beam — Independent Reconstruction & Bayesian Inverse Research

Research code for reconstructing and extending a rotating cantilever-beam model with gyroscopic effects.

## Current status

This repository is an initial source archive and verification baseline, **not yet a validated full reconstruction** of the reported model.

- `original/rotating_blade_fem_updated.py`: supplied legacy implementation, preserved unchanged.
- `tests/test_rotating_beam_verification.py`: independent element-integral checks and explicit regression sentinels for known formulation gaps.
- The test harness covers the current zero-hub-radius axial/in-plane implementation. It does **not** validate the complete report model.

## Known gaps to resolve

1. Add the report's hub-radius contribution to centrifugal axial force:
   `rho*A*Omega**2 * [a*(L-x) + (L**2-x**2)/2]`.
2. Reconcile the report's coupled equation:
   `M_uv*qdd + 2*Omega*G_uv*qd + [K_uv + Omega**2*(S_uv - M_uv)]*q = 0`.
   The legacy implementation does not currently include the `-Omega**2*M_uv` contribution in its assembled rotating stiffness.
3. Implement the separate out-of-plane subsystem:
   `M_w*wdd + [K_w + Omega**2*S_w]*w = 0`.
4. Add independent reference tests for nonzero hub radius, both bending planes, modal convergence, and eigenvalue/stability residuals.
5. Separate discretization error from beam-theory/model-form error before starting inverse identification.

## Install and run

Python 3.10+ is recommended.

```bash
python -m pip install -r requirements.txt
python -m pytest -q
```

Run the legacy comparison script from the repository root:

```bash
python original/rotating_blade_fem_updated.py
```

## Research integrity

Do not interpret the legacy script's FEM-200 comparison as an independent physical reference; it is a same-formulation mesh-convergence reference. Do not interpret the current test count as validation of the full rotating-beam formulation. All corrections should be made in a new reference implementation first, leaving the original source untouched.

## Scope

Physical configuration: radially mounted cantilever beam attached to a rotating hub, with in-plane and out-of-plane bending. Research is simulation-only; no experimental dataset or laboratory validation is currently available.
