"""Reduced bases for DINO Jacobian matching.

- PCA bases (sample-based): SVD of centered data matrices
- DIS bases (derivative-informed): QR + SVD of randomized JVP actions, giving the
  dominant left singular vectors of the Jacobian
"""

from __future__ import annotations

import sys, os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import numpy as np
import time


def compute_pca_basis(data: np.ndarray, r: int) -> tuple[np.ndarray, np.ndarray, float]:
    """Return the PCA basis of the centered data matrix.

    Parameters
    ----------
    data : (N, D) float64
        Data samples (e.g., stacked [y, p̃] for output, [f, yd] for input).
    r : int
        Number of basis vectors to retain.

    Returns
    -------
    basis : (D, r) — orthonormal basis vectors
    svals : (r,) — singular values
    var_explained : float — fraction of total variance explained
    """
    data_t = torch.as_tensor(data, dtype=torch.float64)
    mean = data_t.mean(dim=0, keepdim=True)
    Xc = data_t - mean
    U, S, Vt = torch.linalg.svd(Xc, full_matrices=False)
    r_actual = min(r, Vt.shape[0])
    basis = Vt[:r_actual, :].T  # (D, r)
    total_var = (S ** 2).sum().item()
    retained_var = (S[:r_actual] ** 2).sum().item()
    var_explained = retained_var / (total_var + 1e-30)
    return basis.numpy(), S[:r_actual].numpy(), var_explained


def compute_dis_bases(
    jvp_y: np.ndarray,
    jvp_pt: np.ndarray,
    r_U: int = 15,
    r_Y: int = 20,
) -> dict:
    """Compute derivative-informed input and output bases from JVP samples.

    Parameters
    ----------
    jvp_y : (N, n_random, n_free)
        Jacobian-vector products for the y-component.
    jvp_pt : (N, n_random, n_free)
        Jacobian-vector products for the p̃-component.
    r_U : int
        Target rank for input basis Ψ.
    r_Y : int
        Target rank for output basis Φ.

    Returns
    -------
    dict with keys:
        Phi : (2*n_free, r_Y) — output basis [Φ_y; Φ_pt]
        Psi : None — the input basis comes from input PCA
        s_Y : (r_Y,) — output singular values
    """
    N, n_random, n_free = jvp_y.shape
    D_in = 2 * n_free
    D_out = 2 * n_free

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float64

    # Rows of Y_all are JVP actions J·ω used as a randomized range finder
    jvp_stacked = np.concatenate([jvp_y, jvp_pt], axis=2)  # (N, n_random, 2*n_free)
    Y_all = jvp_stacked.reshape(-1, 2 * n_free)  # (N*n_random, 2*n_free)
    Y_t = torch.as_tensor(Y_all, dtype=dtype, device=device)

    # Φ: left singular vectors of J from QR + SVD of the small matrix Q_Yᵀ Y
    Q_Y, _ = torch.linalg.qr(Y_t.T)  # (2*n_free, N*n_random) → (2*n_free, min(...))
    B_Y = Q_Y.T @ Y_t.T  # (q, N*n_random)
    Ub, Sb, Vtb = torch.linalg.svd(B_Y, full_matrices=False)
    r_Y_actual = min(r_Y, Sb.shape[0])
    Phi = Q_Y @ Ub[:, :r_Y_actual]  # (2*n_free, r_Y)
    s_Y = Sb[:r_Y_actual].cpu().numpy()

    # Right singular vectors of J need VJPs, so Psi is left None (input PCA)
    r_U_actual = min(r_U, Vtb.shape[0])
    Psi_raw = Vtb[:r_U_actual, :].T  # (N*n_random, r_U), not in input space
    Psi = None

    return {
        "Phi": Phi.cpu().numpy().astype(np.float32),
        "Psi": None,  # filled later via PCA
        "s_Y": s_Y.astype(np.float32),
        "r_Y": r_Y_actual,
        "r_U": r_U_actual,
    }


def compute_input_basis_pca(
    f_samples: np.ndarray,
    yd_samples: np.ndarray,
    r_U: int = 15,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute input PCA basis Ψ from (f, yd) samples.

    Parameters
    ----------
    f_samples, yd_samples : (N, n_free) float64
    r_U : int

    Returns
    -------
    Psi : (2*n_free, r_U) — [Ψ_f; Ψ_yd]
    svals : (r_U,)
    """
    N, n_free = f_samples.shape
    D_in = 2 * n_free
    X = np.concatenate([f_samples, yd_samples], axis=1)  # (N, D_in)
    return compute_pca_basis(X, r_U)[:2]


def compute_output_basis_pca(
    y_samples: np.ndarray,
    pt_samples: np.ndarray,
    r_Y: int = 20,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute output PCA basis Φ from (y, p̃) samples.

    Parameters
    ----------
    y_samples, pt_samples : (N, n_free) float64
    r_Y : int

    Returns
    -------
    Phi : (2*n_free, r_Y) — [Φ_y; Φ_pt]
    svals : (r_Y,)
    """
    N, n_free = y_samples.shape
    D_out = 2 * n_free
    X = np.concatenate([y_samples, pt_samples], axis=1)  # (N, D_out)
    return compute_pca_basis(X, r_Y)[:2]


def compute_dis_output_basis(
    jvp_y: np.ndarray,
    jvp_pt: np.ndarray,
    r_Y: int = 20,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Return the derivative-informed output basis Φ from JVP samples.

    QR + SVD of the JVP samples (J·ω) approximates the dominant left singular
    vectors of the Jacobian.

    Parameters
    ----------
    jvp_y, jvp_pt : (N, n_random, n_free)
        JVP samples for multiple random directions per sample.
    r_Y : int

    Returns
    -------
    Phi : (2*n_free, r_Y) — output basis [Φ_y; Φ_pt]
    svals : (r_Y,)
    var_explained : float
    """
    N, n_random, n_free = jvp_y.shape
    D_out = 2 * n_free

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float64

    jvp_stacked = np.concatenate([jvp_y, jvp_pt], axis=2)  # (N, n_random, D_out)
    Y_all = jvp_stacked.reshape(-1, D_out)
    Y_t = torch.as_tensor(Y_all, dtype=dtype, device=device)

    # Randomized SVD: QR of the samples, then SVD of Qᵀ Y
    Q, R = torch.linalg.qr(Y_t.T)  # (D_out, min(D_out, N*n_random))
    B = Q.T @ Y_t.T  # (q, N*n_random)
    Ub, Sb, _ = torch.linalg.svd(B, full_matrices=False)

    r_actual = min(r_Y, Sb.shape[0])
    Phi = (Q @ Ub[:, :r_actual])  # (D_out, r_actual)
    total_var = (Sb ** 2).sum().item()
    retained_var = (Sb[:r_actual] ** 2).sum().item()
    var_explained = retained_var / (total_var + 1e-30)

    return Phi.cpu().numpy().astype(np.float32), Sb[:r_actual].cpu().numpy().astype(np.float32), var_explained
