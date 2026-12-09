"""
Mesh refinement on the logo problem (steady state).

Each logo pixel is split into 2x2 and 4x4 cells, so the geometry stays fixed.
There is no exact solution, so each fine solution is block averaged back to
100x100 and compared with the previous level:
  order = log2( |u1 - u2| / |u2 - u4| )

run:  python mesh_study.py
"""
import numpy as np
import Project as p

FACTORS = (1, 2, 4)


def block_average(u, r):
    n = u.shape[0] // r
    return u.reshape(n, r, n, r).mean(axis=(1, 3))


coarse = []
for r in FACTORS:
    D = p.load_logo_map(factor=r)
    u = p.solve_steady(D, 1.0 / D.shape[0], 1.0, 0.0)
    coarse.append(block_average(u, r))

diff = [np.sqrt(np.mean((a - b)**2)) for a, b in zip(coarse[:-1], coarse[1:])]
print("RMS |u1x1 - u2x2| = %.3e" % diff[0])
print("RMS |u2x2 - u4x4| = %.3e" % diff[1])
print("observed order    = %.2f" % np.log2(diff[0] / diff[1]))
