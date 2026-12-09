"""
Time step refinement on the 100x100 logo problem.

Error is measured against a CN solution on the same grid with a much smaller dt,
so the spatial error cancels and only the time stepping error is left.

Two starting states:
  cold    u = 0 at t = 0, left boundary jumps to 1
  smooth  u already evolved to t = T0, so the jump has been smoothed out

run:  python dt_study.py      (figure: results/dt_convergence.png)
"""
import os
import numpy as np
import matplotlib.pyplot as plt
import Project as p

T0 = 0.05                                      # start time of the smooth case
T = 0.2                                        # length of each run, whole number of every dt
DTS = (0.02, 0.01, 0.005, 0.0025, 0.00125, 0.000625, 0.0003125)
DT_REF = DTS[-1] / 16


def march(A, b, u0, dt, t_end, method):
    lu, rhs = p.build_stepper(A, dt, method)
    u = u0.copy()
    nsteps = round(t_end / dt)
    assert abs(nsteps*dt - t_end) < 1e-12, 't_end must be a whole number of steps'
    for _ in range(nsteps):
        u = lu.solve(rhs(u, b))
    return u


def rms(e):
    return np.sqrt(np.mean(e**2))


D = p.load_logo_map()
h = 1.0 / D.shape[0]
A, b = p.assemble(D, h, 1.0, 0.0)

cold = np.zeros(D.size)
smooth = march(A, b, cold, DT_REF, T0, 'CN')
cases = (('cold start', cold), ('smooth start', smooth))

fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
for ax, (name, u0) in zip(axes, cases):
    ref = march(A, b, u0, DT_REF, T, 'CN')
    print("\n%s" % name)
    print("%9s %11s %6s %11s %6s" % ('dt', 'BE error', 'order', 'CN error', 'order'))

    err = {m: [rms(march(A, b, u0, dt, T, m) - ref) for dt in DTS] for m in ('BE', 'CN')}
    for k, dt in enumerate(DTS):
        line = "%9.7f" % dt
        for m in ('BE', 'CN'):
            order = np.log2(err[m][k-1] / err[m][k]) if k else np.nan
            line += " %11.3e %6.2f" % (err[m][k], order)
        print(line)

    for m, marker, slope in (('BE', 'o', 1), ('CN', 's', 2)):
        ax.loglog(DTS, err[m], marker=marker, label=m)
        guide = err[m][-1] * (np.array(DTS) / DTS[-1])**slope
        ax.loglog(DTS, guide, 'k--' if slope == 1 else 'k:', label='slope %d' % slope)
    ax.set(title=name, xlabel='time step (s)')
    ax.grid(True, which='both', alpha=0.3)
    ax.legend()

axes[0].set_ylabel('RMS error in u (dimensionless)')
fig.tight_layout()
outdir = os.path.join(p.HERE, 'results')
os.makedirs(outdir, exist_ok=True)
fig.savefig(os.path.join(outdir, 'dt_convergence.png'), dpi=200)
