# -*- coding: utf-8 -*-
"""
Created on Fri Nov 13 2026

@author: ludwi

2D cell-centered FV solver for  du/dt - div(D grad u) = q  on [0,Lx] x [0,Ly]
left/right Dirichlet, top/bottom zero flux

conventions
  cell (i, j): i = 0..Nx-1 along x, j = 0..Ny-1 along y
  arrays are (Nx, Ny), so transpose image data on load
  flat index k = i + Nx*j, N = Nx*Ny unknowns
"""
import os
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from Image_Map_Matrix import (build_fv_diffusion_matrix, create_logo_material_map,
                              refine_material_map)

HERE = os.path.dirname(os.path.abspath(__file__))
LOGO = os.path.join(HERE, 'SEC_LOGO_TAMJU.png')


# ---------------------------------------------------------------- mesh

def make_mesh(Nx, Ny, Lx, Ly):                  # square cells, h set by Lx
    h = Lx / Nx
    x = (np.arange(Nx) + 0.5) * h
    y = (np.arange(Ny) + 0.5) * h
    return x, y, h

INDEX     = lambda i, j, Nx: i + Nx*j
REFINE    = lambda D, r: np.repeat(np.repeat(D, r, axis=0), r, axis=1)    # r x r split, same D
FLATTEN   = lambda u2d: u2d.ravel(order='F')                               # (Nx,Ny) -> N
UNFLATTEN = lambda u, Nx, Ny: u.reshape((Nx, Ny), order='F')              # N -> (Nx,Ny)


# ---------------------------------------------------------------- material map

# image rows run top down, solver wants (Nx, Ny) with y up
def load_logo_map(path=LOGO, factor=1):
    D, _ = create_logo_material_map(path)
    return refine_material_map(D, factor)[::-1].T


# ---------------------------------------------------------------- assembly

# du/dt = A u + b + q
# D  (Nx, Ny) cell coefficients, h cell size
# left/right Dirichlet constants, top/bottom zero flux
# returns A (CSC, N x N) and b (boundary contributions only)
def assemble(D, h, u_left, u_right):
    Nx, Ny = D.shape
    return build_fv_diffusion_matrix(D.T, Lx=Nx*h, Ly=Ny*h,       # builder wants (Ny, Nx)
                                     u_left=u_left, u_right=u_right)


# ---------------------------------------------------------------- steady

def solve_steady(D, h, u_left, u_right, q=None):
    Nx, Ny = D.shape
    A, b = assemble(D, h, u_left, u_right)
    if q is not None:
        b = b + FLATTEN(q)
    return UNFLATTEN(spla.spsolve(-A, b), Nx, Ny)


# ---------------------------------------------------------------- transient

# returns (lu, rhs) so one step is  u_new = lu.solve(rhs(u, b))
# factor once here, matrix doesn't change between steps
#   BE: left = I/dt - A,  rhs = (I/dt) u + b
def build_stepper(A, dt, method):
    I = sp.identity(A.shape[0], format='csc')
    if method == 'BE':
        L, R = I/dt - A, I/dt
    elif method == 'CN':
        L, R = I/dt - 0.5*A, I/dt + 0.5*A
    else:
        raise ValueError(method)
    lu = spla.splu(sp.csc_matrix(L))
    return lu, lambda u, b: R @ u + b

# march from u0 (default cold) to t_end
# returns final u, snapshots {t: u2d}, arrival map
# (time u first reaches arrival_frac*u_steady, linear between steps, nan if never)
def run_transient(D, h, u_left, u_right, dt, t_end, method='BE', q=None,
                  u0=None, snap_times=(), arrival_frac=0.1):
    Nx, Ny = D.shape
    N = Nx * Ny
    A, b = assemble(D, h, u_left, u_right)
    if q is not None:
        b = b + FLATTEN(q)
    lu, rhs = build_stepper(A, dt, method)

    u = np.zeros(N) if u0 is None else FLATTEN(u0)
    uss = FLATTEN(solve_steady(D, h, u_left, u_right, q))
    target = arrival_frac*uss
    arrival = np.where(u >= target, 0.0, np.nan)

    snaps = {}
    snap_times = sorted(snap_times)
    nsteps = int(round(t_end / dt))

    for n in range(1, nsteps + 1):
        u_old = u
        u = lu.solve(rhs(u_old, b))
        t = n * dt
        new = np.isnan(arrival) & (u >= target)
        frac = (target[new] - u_old[new]) / (u[new] - u_old[new])
        arrival[new] = t - dt + frac*dt
        while snap_times and t >= snap_times[0] - 1e-12:
            snaps[snap_times.pop(0)] = UNFLATTEN(u.copy(), Nx, Ny)

    return {'u': UNFLATTEN(u, Nx, Ny),
            'snapshots': snaps,
            'arrival': UNFLATTEN(arrival, Nx, Ny)}


# ---------------------------------------------------------------- diagnostics

# symmetry, negative diagonal, zero row sums away from Dirichlet edges
def check_matrix(A, D, verbose=1):
    Nx, Ny = D.shape
    sym = abs(A - A.T).max()
    diag_ok = (A.diagonal() < 0).all()
    rowsum = UNFLATTEN(np.asarray(A.sum(axis=1)).ravel(), Nx, Ny)
    rs = abs(rowsum[1:-1, :]).max() if Nx > 2 else 0.0
    if verbose:
        print("max|A-A^T| = %.2e   diag<0: %s   max|row sum| interior = %.2e"
              % (sym, diag_ok, rs))
    return sym, diag_ok, rs

# inflow through left/right, same Dirichlet face formula as assemble
# steady: FL + FR + sum(q h^2) = 0,  q = 0 -> FL = -FR
def boundary_flux(u2d, D, u_left, u_right):
    FL = np.sum(2*D[0, :]  * (u_left  - u2d[0, :]))
    FR = np.sum(2*D[-1, :] * (u_right - u2d[-1, :]))
    return FL, FR


# ---------------------------------------------------------------- logo case

def plot_field(field, title, fname, label, Lx=1.0, Ly=1.0, outline=None, **kw):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(field.T, origin='lower', extent=(0, Lx, 0, Ly), **kw)
    if outline is not None:                                   # logo edges
        x = (np.arange(outline.shape[0]) + 0.5) * Lx / outline.shape[0]
        y = (np.arange(outline.shape[1]) + 0.5) * Ly / outline.shape[1]
        ax.contour(x, y, outline.T.astype(float), levels=[0.5], colors='white', linewidths=0.6)
    ax.set(title=title, xlabel='x (m)', ylabel='y (m)')
    fig.colorbar(im, ax=ax, label=label)
    fig.tight_layout()
    fig.savefig(fname, dpi=200)
    plt.close(fig)


# left = 1, right = 0, cold start, CN; figures go to outdir
def run_logo(factors=(1, 2, 4), dt=0.005, t_end=2.5, t_long=15.0,
             snap_times=(0.05, 0.25, 1.0, 2.5), outdir=os.path.join(HERE, 'results')):
    os.makedirs(outdir, exist_ok=True)
    out = lambda name: os.path.join(outdir, name)

    for r in factors:
        D = load_logo_map(factor=r)
        N = D.shape[0]
        h = 1.0 / N
        uss = solve_steady(D, h, 1.0, 0.0)
        res = run_transient(D, h, 1.0, 0.0, dt, t_end, method='CN',
                            snap_times=snap_times)
        FL, FR = boundary_flux(uss, D, 1.0, 0.0)
        arr = res['arrival']
        print("%dx%d  max|u(%g)-uss| = %.3e  FL = %.6f  FR = %.6f  "
              "max arrival = %.4f s  not arrived: %d"
              % (N, N, t_end, abs(res['u'] - uss).max(), FL, FR,
                 np.nanmax(arr), np.isnan(arr).sum()))

        tag = '%d.png' % N
        logo = D > D.min()
        plot_field(D, 'Material map %dx%d' % (N, N), out('material_' + tag),
                   'D (m^2/s)', cmap='gray_r')
        plot_field(uss, 'Steady state', out('steady_' + tag), 'u', outline=logo,
                   vmin=0, vmax=1)
        for t, u in res['snapshots'].items():
            plot_field(u, 't = %g s' % t, out('u_t%g_' % t + tag), 'u', outline=logo,
                       vmin=0, vmax=1)
        plot_field(arr, '10% arrival time', out('arrival_' + tag), 't (s)', outline=logo)

        if r == factors[0]:
            be = run_transient(D, h, 1.0, 0.0, dt, t_end, method='BE')['arrival']
            print("    max arrival difference CN vs BE: %.3e s" % np.nanmax(abs(arr - be)))
            late = run_transient(D, h, 1.0, 0.0, dt, t_long, method='CN')['u']
            print("    max|u(%g)-uss| = %.3e" % (t_long, abs(late - uss).max()))


# ---------------------------------------------------------------- beep boop

if __name__ == "__main__":
    print('###################################################################################################################')

    # u = 1 on both sides, q = 0, so u = 1 everywhere
    D = np.ones((3, 3))
    A, b = assemble(D, 1/3, 1.0, 1.0)
    print("test 1, constant solution")
    print(A.toarray())                              # check rows by hand
    check_matrix(A, D)
    print(solve_steady(D, 1/3, 1.0, 1.0))

    print('#################################################################################################')

    # u = x, exact to round-off
    NX = NY = 8
    x, y, h = make_mesh(NX, NY, 1.0, 1.0)
    D = np.ones((NX, NY))
    u = solve_steady(D, h, 0.0, 1.0)
    print("test 2, linear in x")
    print("max err  %.2e" % abs(u - x[:, None]).max())

    print('#################################################################################################')

    print("logo case")
    run_logo()
