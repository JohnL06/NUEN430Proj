import numpy as np
import scipy.sparse as sp
from PIL import Image


# Material Map Generation & Refinement
def create_logo_material_map(image_path=None, base_res=(100, 100), D_bg=0.05, D_logo=2.5):
    if image_path is None:
        raise ValueError("ERROR: NO IMG DETECTED. Provide a valid 'image_path'.")

    img = Image.open(image_path).convert("L").resize((base_res[1], base_res[0]))
    arr = np.array(img)
    mask = arr < 128
    D_map = np.where(mask, D_logo, D_bg)
    return D_map, mask



def refine_material_map(D_base, factor):
    """
    Refines the mesh by splitting each base pixel into (factor x factor) sub-cells
    via Kronecker product so the underlying geometry remains strictly invariant.
    """
    if factor == 1:
        return D_base.copy()
    return np.kron(D_base, np.ones((factor, factor)))




def build_fv_diffusion_matrix(D, Lx=1.0, Ly=1.0, u_left=1.0, u_right=0.0):
    Ny, Nx = D.shape
    dx = Lx / Nx
    dy = Ly / Ny
    N = Nx * Ny

    def idx(j, i):
        return j * Nx + i

    # Harmonic means for interior faces
    D_x_face = 2.0 * D[:, :-1] * D[:, 1:] / (D[:, :-1] + D[:, 1:])
    D_y_face = 2.0 * D[:-1, :] * D[1:, :] / (D[:-1, :] + D[1:, :])

    rows, cols, vals = [], [], []
    b = np.zeros(N)

    for j in range(Ny):
        for i in range(Nx):
            k = idx(j, i)
            diag = 0.0

            # --- West Face (i - 1/2) ---
            if i > 0:
                tx = D_x_face[j, i - 1] / (dx**2)
                rows.append(k); cols.append(idx(j, i - 1)); vals.append(tx)
                diag -= tx
            else:
                tx_bc = D[j, i] / (0.5 * dx**2)
                diag -= tx_bc
                b[k] += tx_bc * u_left

            # --- East Face (i + 1/2) ---
            if i < Nx - 1:
                tx = D_x_face[j, i] / (dx**2)
                rows.append(k); cols.append(idx(j, i + 1)); vals.append(tx)
                diag -= tx
            else:
                tx_bc = D[j, i] / (0.5 * dx**2)
                diag -= tx_bc
                b[k] += tx_bc * u_right

            # --- South Face (j - 1/2) ---
            if j > 0:
                ty = D_y_face[j - 1, i] / (dy**2)
                rows.append(k); cols.append(idx(j - 1, i)); vals.append(ty)
                diag -= ty

            # --- North Face (j + 1/2) ---
            if j < Ny - 1:
                ty = D_y_face[j, i] / (dy**2)
                rows.append(k); cols.append(idx(j + 1, i)); vals.append(ty)
                diag -= ty

            rows.append(k); cols.append(k); vals.append(diag)

    A = sp.csc_matrix((vals, (rows, cols)), shape=(N, N))
    return A, b
