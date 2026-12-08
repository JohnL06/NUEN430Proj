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
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla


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


# ---------------------------------------------------------------- faces

harmonic_mean = lambda a, b: 2*a*b / (a +b) if a + b > 0 else 0.0

# ---------------------------------------------------------------- assembly

# A u = b for the steady -div(D grad u) part
# D  (Nx, Ny) cell coefficients, h cell size
# bc {'left': g(y), 'right': g(y)} Dirichlet values, top/bottom zero flux
# returns A (CSR, N x N) and b (boundary contributions only)
def assemble(D, h, bc):
    Nx, Ny = D.shape
    N = Nx * Ny
    _, y, _ = make_mesh(Nx, Ny, Nx*h, Ny*h)

    rows, cols, vals = [], [], []
    b = np.zeros(N)

    for j in range(Ny):
        for i in range(Nx):
            k = INDEX(i, j, Nx)
            for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):     # E, W, N, S
                ii, jj = i + di, j + dj

                if 0 <= ii < Nx and 0 <= jj < Ny:                   # interior face
                    nbr = INDEX(ii, jj, Nx)
                    Df = harmonic_mean(D[i, j], D[ii, jj])
                    rows += [k, k]
                    cols += [k, nbr]
                    vals += [Df, -Df]

                elif ii < 0 or ii >= Nx:                            # left/right Dirichlet
                    ub = (bc['left'] if ii < 0 else bc['right'])(y[j])
                    rows.append(k) 
                    cols.append(k) 
                    vals.append(2*D[i, j])
                    b[k] += 2*D[i, j]*ub
                # top/bottom zero flux, nothing to add

    A = sp.coo_matrix((vals, (rows, cols)), shape=(N, N)).tocsr()
    return A, b

source_vector = lambda q, h: FLATTEN(q)*h**2

mass_matrix = lambda Nx, Ny, h: h**2*sp.identity(Nx*Ny, format='csc')


# ---------------------------------------------------------------- steady

def solve_steady(D, h, bc, q=None):
    Nx, Ny = D.shape
    A, b = assemble(D, h, bc)
    if q is not None:
        b = b + source_vector(q, h)
    return UNFLATTEN(spla.spsolve(A, b), Nx, Ny)


# ---------------------------------------------------------------- transient

# returns (lu, rhs) so one step is  u_new = lu.solve(rhs(u, b))
# factor once here, matrix doesn't change between steps
#   BE: left = M/dt + A,  rhs = (M/dt) u + b
def build_stepper(A, M, dt, method):
    if method == 'BE':
        L, R = M/dt + A, M/dt
    elif method == 'CN':
        L, R = M/dt + 0.5*A, M/dt - 0.5*A
    else:
        raise ValueError(method)
    lu = spla.splu(sp.csc_matrix(L))
    return lu, lambda u, b: R @ u + b

# march from u0 (default cold) to t_end
# returns final u, snapshots {t: u2d}, arrival map
# (first t where u >= arrival_frac*u_steady, nan if never)
def run_transient(D, h, bc, dt, t_end, method='BE', q=None,
                  u0=None, snap_times=(), arrival_frac=0.1):
    Nx, Ny = D.shape
    N = Nx * Ny
    A, b = assemble(D, h, bc)
    if q is not None:
        b = b + source_vector(q, h)
    M = mass_matrix(Nx, Ny, h)
    lu, rhs = build_stepper(A, M, dt, method)

    u = np.zeros(N) if u0 is None else FLATTEN(u0)
    uss = FLATTEN(solve_steady(D, h, bc, q))
    arrival = np.full(N, np.nan)

    snaps = {}
    snap_times = sorted(snap_times)
    nsteps = int(round(t_end / dt))

    for n in range(1, nsteps + 1):
        u = lu.solve(rhs(u, b))
        t = n * dt
        new = np.isnan(arrival) & (u >= arrival_frac*uss)
        arrival[new] = t
        while snap_times and t >= snap_times[0] - 1e-12:
            snaps[snap_times.pop(0)] = UNFLATTEN(u.copy(), Nx, Ny)

    return {'u': UNFLATTEN(u, Nx, Ny),
            'snapshots': snaps,
            'arrival': UNFLATTEN(arrival, Nx, Ny)}


# ---------------------------------------------------------------- diagnostics

# symmetry, positive diagonal, zero row sums away from Dirichlet edges
def check_matrix(A, D, verbose=1):
    Nx, Ny = D.shape
    sym = abs(A - A.T).max()
    diag_ok = (A.diagonal() > 0).all()
    rowsum = UNFLATTEN(np.asarray(A.sum(axis=1)).ravel(), Nx, Ny)
    rs = abs(rowsum[1:-1, :]).max() if Nx > 2 else 0.0
    if verbose:
        print("max|A-A^T| = %.2e   diag>0: %s   max|row sum| interior = %.2e"
              % (sym, diag_ok, rs))
    return sym, diag_ok, rs

# inflow through left/right, same Dirichlet face formula as assemble
# steady: FL + FR + sum(q h^2) = 0,  q = 0 -> FL = -FR
def boundary_flux(u2d, D, h, bc):
    Nx, Ny = D.shape
    _, y, _ = make_mesh(Nx, Ny, Nx*h, Ny*h)
    gL = np.array([bc['left'](yj) for yj in y])
    gR = np.array([bc['right'](yj) for yj in y])
    FL = np.sum(2*D[0, :]  * (gL - u2d[0, :]))
    FR = np.sum(2*D[-1, :] * (gR - u2d[-1, :]))
    return FL, FR


# ---------------------------------------------------------------- beep boop

if __name__ == "__main__":
    print('###################################################################################################################')

    # u = 1 on both sides, q = 0, so u = 1 everywhere
    D = np.ones((3, 3))
    BC1 = {'left': lambda y: 1.0, 'right': lambda y: 1.0}
    A, b = assemble(D, h=1/3, bc=BC1)
    print("test 1, constant solution")
    print(A.toarray())                              # check rows by hand
    check_matrix(A, D)
    print(solve_steady(D, 1/3, BC1))

    print('#################################################################################################')

    # u = x, exact to round-off
    NX = NY = 8
    x, y, h = make_mesh(NX, NY, 1.0, 1.0)
    D = np.ones((NX, NY))
    BC2 = {'left': lambda y: 0.0, 'right': lambda y: 1.0}
    u = solve_steady(D, h, BC2)
    print("test 2, linear in x")
    print("max err  %.2e" % abs(u - x[:, None]).max())
