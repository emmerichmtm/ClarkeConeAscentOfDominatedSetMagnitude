# Layered Magnitude and Clarke Gradient Diffusion

This package contains a short standalone note and a reference Python implementation for layered magnitude indicators in biobjective optimization.

## Files

- `layered_magnitude_clarke_note_v6.tex` — standalone LaTeX note
- `layered_magnitude_clarke_note_v6.pdf` — compiled PDF
- `layered_clarke_ascent_v6.py` — Python implementation for the examples
- `README_layered_magnitude_clarke_v6.md` — this file

## New in v6

The curved ten-point quadratic example now uses a perturbed interior initialization rather than an almost collinear one. This makes the nonlinearity visible:

- in **decision space**, the trajectories bend toward the efficient diagonal `x1=x2`,
- in **objective space**, their images bend toward the curved Pareto front.

The update is a small-step projected Clarke gradient-diffusion method with pointwise normalized directions and a short-range repulsion term.

## Running the code

```bash
python layered_clarke_ascent_v6.py
```

The script prints the final points and writes CSV files for the front, efficient set, initial/final points, and sampled paths in both decision and objective space.

## Mathematical setting

The objective map is

\[
F_1(x)=\tfrac12(1-(x_1-1)^2)+\tfrac12(1-(x_2-1)^2),
\qquad
F_2(x)=\tfrac12(1-x_1^2)+\tfrac12(1-x_2^2),
\]

with decision space `[-2,2]^2`. The efficient set is the diagonal segment `(t,t)`, `t in [0,1]`, and the Pareto front is `(2t-t^2, 1-t^2)`.


## Normalization setting

The curved 10-point example uses **per-point subgradient normalization** before each projected diffusion step. In the Python code this is controlled by the setting `NORMALIZE_PER_POINT = True`. The default numerical parameters used in the note are

- `ALPHA = 0.015`
- `EPS_LAYER = 1e-3`
- `TAU_REPULSION = 2e-4`
- `SIGMA_REPULSION = 0.03`
- `FD_STEP = 1e-5`

This matches the description in the paper.
