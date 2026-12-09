# NUEN430Proj

Two-dimensional transient diffusion through a heterogeneous material map built from a logo.

NUEN 430, Fall 2026. John Ludwick and Edward Walker.

Cell-centered finite volumes with harmonic-mean face coefficients, Backward Euler and
Crank-Nicolson in time. The domain is 1 m x 1 m, u = 1 on the left, u = 0 on the right,
zero flux on the top and bottom, and u = 0 initially.

## Requirements

Python 3 with NumPy, SciPy, Matplotlib and Pillow (Anaconda includes all four).

```
pip install numpy scipy matplotlib pillow
```

## Files

| File | Contents |
|---|---|
| `Image_Map_Matrix.py` | logo to material map, mesh refinement, finite volume matrix |
| `Project.py` | steady and transient solvers, arrival times, diagnostics, tests, logo case |
| `dt_study.py` | time step refinement |
| `mesh_study.py` | mesh refinement order on the logo problem |
| `contrast_study.py` | effect of D_logo / D_bg and of the outer ring |
| `untitled3.py` | manufactured solution test |
| `SEC_LOGO_TAMJU.png` | input image |

## How to run

Run from the repository folder.

```
python Project.py
```
Prints the constant and linear solution tests, then runs the logo case on 100x100, 200x200
and 400x400 grids (D_logo = 2.5, D_bg = 0.05, CN, dt = 0.005 s).

```
python dt_study.py
```
Prints errors and observed orders for BE and CN on the 100x100 grid.

```
python mesh_study.py
```
Prints the observed mesh order of the steady logo solution (1x1, 2x2, 4x4 cells per pixel).

```
python contrast_study.py
```
Prints arrival times and effective diffusivity against contrast, with and without the ring.

```
python untitled3.py
```
Prints the manufactured solution errors and observed orders under mesh refinement
(columns: N, then error and order for steady, BE and CN). This takes longer than the
other scripts. It also saves `mms_temporal_convergence.png`, which is not a measure of
time step order because spatial error dominates it. Use `dt_study.py` for that.

## Figures

All figures except the last are written to `results/`. `N` is 100, 200 or 400.

| Figure | Command |
|---|---|
| `material_N.png` | `python Project.py` |
| `steady_N.png` | `python Project.py` |
| `u_t0.05_N.png`, `u_t0.25_N.png`, `u_t1_N.png`, `u_t2.5_N.png` | `python Project.py` |
| `arrival_N.png` | `python Project.py` |
| `dt_convergence.png` | `python dt_study.py` |
| `contrast_trends.png` | `python contrast_study.py` |
| `contrast_arrival_maps.png` | `python contrast_study.py` |
| `contrast_ring.png` | `python contrast_study.py` |
| `mms_temporal_convergence.png` (repository folder) | `python untitled3.py` |
