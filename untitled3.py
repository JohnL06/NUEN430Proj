# -*- coding: utf-8 -*-
"""
Created on Fri Nov 20 17:37:16 2026

@author: ludwi
"""

import numpy as np
import Project as p




def exact_u(X, Y, t):
    return np.exp(-t) * np.sin(np.pi * X) * np.cos(np.pi * Y)

def get_diffusivity(X, Y):
    D = np.ones_like(X)
    logo_mask = (X >= 0.25) & (X <= 0.75) & (Y >= 0.25) & (Y <= 0.75)
    D[logo_mask] = 0.25
    return D

def source_term(X, Y, t, D):
    u = exact_u(X, Y, t)
    return (-1.0 + 2.0 * (np.pi ** 2) * D) * u

BC = {'left': lambda y:0, 'right': lambda y:0}
T=.5
E = []
H=[]
for N in (8, 16, 32, 64, 128, 256):
    x, y, h =p.make_mesh(N, N, 1, 1)
    H.append(h)
    X, Y = np.meshgrid(x, y, indexing='ij')
    D = np.ones_like(X)
    us =p.solve_steady(D, h, BC, q=2*np.pi**2*D*exact_u(X, Y, 0))
    row = [abs(us - exact_u(X, Y, 0)).max()]
    
    A, bbc =p.assemble(D, h, BC)
    M =p.mass_matrix(N, N, h)
    for m in ('BE', 'CN'):
        dt = .1*h if m == 'CN' else .1*h**2*N/8
        nst = round(T/dt); dt = T/nst
        lu, rhs =p.build_stepper(A, M, dt, m)
        u =p.FLATTEN(exact_u(X, Y, 0))
        for n in range(nst):
            t0, t1 = n*dt, (n+1)*dt
            qq = source_term(X, Y, t1, D) if m =='BE' else .5* (source_term(X, Y, t0, D) + source_term(X, Y, t1, D))
            u = lu.solve(rhs(u, bbc+p.source_vector(qq, h)))
        row.append(abs(p.UNFLATTEN(u, N, N) -exact_u(X, Y, T)).max())
        
    E.append(row)
    o = [np.log2(E[-2][i] / E[-1][i]) if len(E) > 1 else np.nan for i in range(3)]
    print("%4d %11.3e %6.2f %10.3e %6.2f %10.3e %6.2f" % (N, row[0], o[0], row[1], o[1], row[2], o[2]))

#########################################################################################
import matplotlib.pyplot as plt
dts_sweep = T / (2 ** np.arange(3, 8))
err_dt = {'BE': {}, 'CN': {}}
for N in (8, 16, 32, 64, 128, 256):
    x, y, h = p.make_mesh(N, N, 1, 1)
    X, Y = np.meshgrid(x, y, indexing='ij')
    D = np.ones_like(X)
    A, bbc = p.assemble(D, h, BC)
    M = p.mass_matrix(N, N, h)
    for m in ('BE', 'CN'):
        errs = []
        for dt in dts_sweep:
            nst = round(T / dt)
            dt_step = T / nst
            lu, rhs = p.build_stepper(A, M, dt_step, m)
            u = p.FLATTEN(exact_u(X, Y, 0))
            for n in range(nst):
                t0, t1 = n * dt_step, (n + 1) * dt_step
                qq = source_term(X, Y, t1, D) if m == 'BE' else 0.5 * (source_term(X, Y, t0, D) + source_term(X, Y, t1, D))
                u = lu.solve(rhs(u, bbc + p.source_vector(qq, h)))
            errs.append(abs(p.UNFLATTEN(u, N, N) - exact_u(X, Y, T)).max())
        err_dt[m][N] = np.array(errs)

order_dt = {
    m: {
        N: np.polyfit(np.log(dts_sweep), np.log(err_dt[m][N]), 1)[0]
        for N in (8, 16, 32, 64, 128, 256)
    }
    for m in ('BE', 'CN')
}
fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), sharey=True)
colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#a621c4', '#1e9e9e']
markers = ['o', 'o', 'o', 'o', 'o', 'o']

for ax, m, title, expected_p in zip(
    axes,
    ('BE', 'CN'),
    ('Backward Euler (BE)', 'Crank–Nicolson (CN)'),
    (1, 2)
):
    for N, col, mk in zip((8, 16, 32, 64, 128, 256), colors, markers):
        ax.loglog(
            dts_sweep, err_dt[m][N],
            marker=mk, color=col, linewidth=1.8, markersize=6,
            label=f'N = {N} (observed order ≈ {order_dt[m][N]:.2f})'
        )

    # Dashed reference slope anchored to N = 64 coarsest dt
    ref_curve = err_dt[m][256][0] * (dts_sweep / dts_sweep[0]) ** expected_p
    ax.loglog(
        dts_sweep, ref_curve,
        'k--', linewidth=1.4, alpha=0.8,
        label=f'Expected slope O(Δt^{expected_p})'
    )

    ax.set_title(f'{title} Error vs. Time Step Δt', fontsize=12, fontweight='bold')
    ax.set_xlabel('Time Step Δt', fontsize=11)
    ax.grid(True, which='both', linestyle=':', alpha=0.6)
    ax.legend(loc='lower right', fontsize=9.5, frameon=True)

axes[0].set_ylabel(r'Max Error $\|u - u_{\mathrm{exact}}\|_\infty$ at $T = 0.5$', fontsize=11)
fig.suptitle(
    'MMS Temporal Error Analysis Across Grid Sizes N = (8, 16, 32, 64, 128, 256)',
    fontsize=13, fontweight='bold', y=0.98
)
plt.tight_layout()
plt.savefig('mms_temporal_convergence.png', dpi=300)
plt.show()
