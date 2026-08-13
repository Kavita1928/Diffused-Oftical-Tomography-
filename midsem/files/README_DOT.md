# CW-DOT Hybrid Reconstruction — MATLAB Implementation

**Paper:** Patra R. & Dutta P.K., "Contrast improvement of continuous wave diffuse optical tomography reconstruction by hybrid approach using least square and genetic algorithm," *Journal of Biomedical Optics*, 20(7), 075009, 2015.

---

## File Structure

```
DOT_hybrid_recon/
│
├── run_reconstruction.m       ← MASTER SCRIPT (start here)
├── build_phantom.m            ← Ground-truth optical property map
├── generate_mesh.m            ← Delaunay FEM mesh on circular domain
├── forward_cw_dot.m           ← FEM forward solver (steady-state diffusion)
├── generate_measurements.m    ← Synthetic measurement data
├── compute_jacobian.m         ← Perturbation-based Jacobian
├── lsq_update.m               ← Single Tikhonov update step
├── lsq_reconstruction.m       ← Iterative LSQ reconstruction loop
├── ga_refine_mu_a.m           ← Genetic algorithm refinement
├── alpha_trim_filter.m        ← α-trimmed mean smoothing filter
├── compute_metrics.m          ← MSE / OCE / contrast metrics
├── plot_results.m             ← 4-panel figure (true/LSQ/GA/filtered)
├── demo_forward_only.m        ← Quick forward-solver sanity check
└── results/                   ← Saved figures + .mat files (auto-created)
```

---

## Quick Start

```matlab
% Add the folder to the MATLAB path
addpath('<path_to_DOT_hybrid_recon>');

% 1) Verify the forward solver works (fast, ~5 seconds)
demo_forward_only

% 2) Run reconstruction for Phantom 2 (single inclusion, 16 src / 16 det)
run_reconstruction('P2')

% 3) Run reconstruction for Phantom 3 (circle + ellipse)
run_reconstruction('P3')

% 4) Run reconstruction for Phantom 4 (two inclusions, different mu_a)
run_reconstruction('P4')

% 5) Experimental phantom analogue (7 src / 7 det, small domain)
run_reconstruction('EXP')
```

---

## Phantom Definitions (from paper)

| ID  | Domain R | nSrc | nDet | Background μa (mm⁻¹) | μs' (mm⁻¹) | Inclusions |
|-----|----------|------|------|-----------------------|------------|------------|
| P2  | 80 mm    | 16   | 16   | 0.025                 | 2.0        | Circle r=20 at (20,−20), μa=0.2 |
| P3  | 80 mm    | 16   | 16   | 0.025                 | 2.0        | Circle r=12.5 at (−25,−25); Ellipse a=20,b=12.5 at (28,28) |
| P4  | 80 mm    | 16   | 16   | 0.025                 | 2.0        | 2× circles r=15 at (22,−22) μa=0.2 and (−28,34) μa=0.3 |
| EXP | 25 mm    | 7    | 7    | 0.056                 | 5.0        | r=4 at (0,10); r=3.5 at (6,−10), μa=0.52 |

---

## Algorithm Pipeline

```
Phantom definition
      │
      ▼
FEM mesh (Delaunay, ~300 triangles)
      │
      ▼
Forward problem → synthetic measurements M_meas
      │
      ▼
Iterative LSQ reconstruction
  while not converged:
    1. Forward solve → M_pred
    2. Jacobian J  (perturbation method)
    3. Δμa = [J^T J + λI]^{-1} J^T ΔM    (Tikhonov, λ=6×10⁻⁶)
    4. μa += Δμa
      │
      ▼
GA refinement (region of interest only)
  - Select elements: μa > 50% max  OR  top 30%
  - Population size: 150
  - Max generations: 500
  - Migration every 25 gen (80% of old pop)
  - Fitness: ||M_meas − M_pred(μa)||²
      │
      ▼
α-trimmed mean filter (5×5 mask, α=20)
      │
      ▼
Performance metrics + figures
```

---

## Key Parameters (from paper)

| Parameter | Value | Reference |
|-----------|-------|-----------|
| Tikhonov λ | 6×10⁻⁶ | Paper p.5, Section 4.1 |
| GA population size | 150 | Paper p.6 |
| GA max generations | 500 | Paper p.5 |
| Migration period | every 25 gen | Paper p.6 |
| Migration fraction | 80% | Paper p.6 |
| Fitness tolerance | 0.00001 | Paper p.5 |
| Upper bound μa in GA | 0.8 mm⁻¹ | Paper p.5 |
| Filter mask | 5×5 | Paper p.6 |
| Filter α | 20 | Paper p.6 |
| Fresnel A_hat | 2.737 | Paper p.2 (n=1.4) |
| FEM elements | ~300 | Paper p.2 |

---

## Expected Performance (paper Table 1)

| Metric | Simulation | Experimental |
|--------|-----------|--------------|
| MSE    | 0.0009    | 0.0059       |
| OCE    | 0.01–0.22 mm | 0.03–1.03 mm |
| Co     | 98.4%     | 90.7%        |

---

## Notes

- The forward solver uses **P1 linear triangular elements** with Robin boundary conditions.
- The Jacobian is computed by **finite-difference perturbation** (as stated in the paper).
- The GA is a **custom implementation** (tournament selection, single-point crossover, Gaussian mutation) — no toolbox required.
- If you have MATLAB's Global Optimization Toolbox, you can replace `ga_refine_mu_a.m` with a call to the built-in `ga()` function for potentially faster execution.
- MATLAB version ≥ R2016b recommended (for `scatteredInterpolant`).
