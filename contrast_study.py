"""
How does the material contrast D_logo / D_bg change how fast the plate responds?

D_bg is held fixed and D_logo is varied. For each contrast:
  arrival   time for a cell to reach 10% of its own steady value
  D_eff     steady flux * Lx / (Ly * (u_left - u_right)), flux = D_eff for this domain

D_eff is compared with the two limits for any two-material mixture,
layers in series (harmonic mean) and in parallel (arithmetic mean).

A second test shows what the outer ring does: steady D_eff for the full logo,
the logo with the ring removed, and the ring on its own.

run:  python contrast_study.py
figures: results/contrast_trends.png, results/contrast_arrival_maps.png,
         results/contrast_ring.png
"""
import os
import numpy as np
import matplotlib.pyplot as plt
import Project as p

D_BG = 0.05
RATIOS = (1, 2, 5, 10, 20, 50, 100)
MAP_RATIOS = (1, 10, 100)
RING_RADIUS = 0.45          # logo cells farther than this from the center are the ring
DT = 0.002
T_END = 8.0

_, mask = p.create_logo_material_map(p.LOGO)
mask = mask[::-1].T                                  # same orientation as the solver
frac = mask.mean()
h = 1.0 / mask.shape[0]

latest, mean, d_eff, maps = [], [], [], {}
print("logo area fraction %.3f" % frac)
print("%6s %12s %12s %10s" % ('ratio', 'latest (s)', 'mean (s)', 'D_eff'))
for ratio in RATIOS:
    D = np.where(mask, ratio*D_BG, D_BG)
    res = p.run_transient(D, h, 1.0, 0.0, DT, T_END, method='CN')
    arr = res['arrival']
    assert not np.isnan(arr).any(), 'increase T_END'
    FL, _ = p.boundary_flux(p.solve_steady(D, h, 1.0, 0.0), D, 1.0, 0.0)

    latest.append(arr.max())
    mean.append(arr.mean())
    d_eff.append(FL)
    if ratio in MAP_RATIOS:
        maps[ratio] = arr
    print("%6g %12.4f %12.4f %10.5f" % (ratio, latest[-1], mean[-1], d_eff[-1]))

outdir = os.path.join(p.HERE, 'results')
os.makedirs(outdir, exist_ok=True)

# ---------------------------------------------------------------- trends
r = np.array(RATIOS, dtype=float)
series = D_BG / ((1 - frac) + frac / r)
parallel = D_BG * ((1 - frac) + frac * r)

fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.5))
a1.loglog(r, latest, 'o-', label='latest cell')
a1.loglog(r, mean, 's-', label='mean over cells')
a1.set(xlabel='D_logo / D_bg', ylabel='10% arrival time (s)', title='Arrival time')

a2.loglog(r, d_eff, 'o-', label='computed')
a2.loglog(r, series, 'k:', label='series limit')
a2.loglog(r, parallel, 'k--', label='parallel limit')
a2.set(xlabel='D_logo / D_bg', ylabel='D_eff (m^2/s)', title='Effective diffusivity')

for ax in (a1, a2):
    ax.grid(True, which='both', alpha=0.3)
    ax.legend()
fig.tight_layout()
fig.savefig(os.path.join(outdir, 'contrast_trends.png'), dpi=200)

# ---------------------------------------------------------------- maps
# each panel scaled by its own latest arrival so the shapes can be compared
fig, axes = plt.subplots(1, len(MAP_RATIOS), figsize=(12, 4), layout='constrained')
for ax, ratio in zip(axes, MAP_RATIOS):
    im = ax.imshow((maps[ratio] / maps[ratio].max()).T, origin='lower',
                   extent=(0, 1, 0, 1), vmin=0, vmax=1)
    ax.set(title='ratio %g, latest %.2f s' % (ratio, maps[ratio].max()),
           xlabel='x (m)', ylabel='y (m)')
fig.colorbar(im, ax=axes, label='arrival time / latest arrival', shrink=0.8)
fig.savefig(os.path.join(outdir, 'contrast_arrival_maps.png'), dpi=200)

# ---------------------------------------------------------------- ring test
x = (np.arange(mask.shape[0]) + 0.5) * h
X, Y = np.meshgrid(x, x, indexing='ij')
ring = np.hypot(X - 0.5, Y - 0.5) >= RING_RADIUS
cases = (('full logo', mask), ('ring removed', mask & ~ring), ('ring only', mask & ring))

ring_deff = {name: [] for name, _ in cases}
for name, m in cases:
    for ratio in RATIOS:
        D = np.where(m, ratio*D_BG, D_BG)
        FL, _ = p.boundary_flux(p.solve_steady(D, h, 1.0, 0.0), D, 1.0, 0.0)
        ring_deff[name].append(FL)

print()
print("D_eff (m^2/s) with and without the outer ring")
print("%6s" % 'ratio' + "".join("%14s" % name for name, _ in cases))
for k, ratio in enumerate(RATIOS):
    print("%6g" % ratio + "".join("%14.5f" % ring_deff[name][k] for name, _ in cases))

fig, ax = plt.subplots(figsize=(6, 4.5))
for (name, _), marker in zip(cases, ('o', 's', '^')):
    ax.loglog(r, ring_deff[name], marker=marker, label=name)
ax.set(xlabel='D_logo / D_bg', ylabel='D_eff (m^2/s)', title='Effect of the outer ring')
ax.grid(True, which='both', alpha=0.3)
ax.legend()
fig.tight_layout()
fig.savefig(os.path.join(outdir, 'contrast_ring.png'), dpi=200)
