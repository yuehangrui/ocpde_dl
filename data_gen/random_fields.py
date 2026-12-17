"""Random field generation via truncated Fourier series.

Generates smooth random fields f(x), yd(x) and constraint bounds ua(x), ub(x)
on a regular grid.

The spectral decay is controlled by alpha_spec and tau:
    coef(k) ∝ (4π²|k|² + τ²)^{-alpha_spec/2}

``generate_dirichlet_neumann_fields`` draws the independent pair of
Dirichlet and Neumann fields GR(0, (-Δ_D + αI)^(-β)), GR(0, (-Δ_N + αI)^(-β))
on a box, on the same grid.
"""

import numpy as np
from scipy.fft import idstn, idctn


def generate_field_2d(n_samples, m, s, alpha_spec=3, tau=3, use_dst_only=False):
    """Generate n_samples smooth random fields on an (m+1)×(m+1) grid.

    Parameters
    ----------
    n_samples : int
        Number of samples.
    m : int
        Spatial grid resolution (grid size = m+1).
    s : int
        Fourier space resolution (should be ≥ m).
    alpha_spec : float
        Spectral decay exponent. Higher = smoother fields.
    tau : float
        Length-scale parameter.
    use_dst_only : bool
        If True, use DST only (yields fields that vanish on boundary).
        If False, use (DST + DCT) / √2.

    Returns
    -------
    fields : ndarray of shape (n_samples, m+1, m+1)
    """
    k1, k2 = np.meshgrid(range(s + 1), range(s + 1))
    coef = np.sqrt(2.0) * (4.0 * np.pi**2 * (k1**2 + k2**2) + tau**2) ** (-0.5 * alpha_spec)

    result = np.zeros((n_samples, m + 1, m + 1))
    step = s // m

    for i in range(n_samples):
        xi = np.random.standard_normal((s + 1, s + 1))
        L = s**2 * coef * xi
        L[0, 0] = 0
        if use_dst_only:
            result[i] = idstn(L, norm="ortho")[::step, ::step]
        else:
            result[i] = ((idstn(L, norm="ortho") + idctn(L, norm="ortho")) / np.sqrt(2.0))[::step, ::step]

    return result


def generate_dirichlet_neumann_fields(n_samples, m, s, d, alpha, beta,
                                      scale_D, scale_N, lengths=None,
                                      dirichlet_axes=None):
    """scale_D·G_D + scale_N·G_N on the box ∏_i (0, L_i), (m+1)^d grid.

    G_D ~ GR(0, (-Δ_D + αI)^(-β)) and G_N ~ GR(0, (-Δ_N + αI)^(-β)) are
    drawn independently, with Δ_D the Laplacian with homogeneous Dirichlet
    conditions on the faces normal to ``dirichlet_axes`` (default: all
    axes) and homogeneous Neumann conditions on the others, and Δ_N the
    Neumann Laplacian:

        G_D = Σ_k λ_k^(-β/2) ξ_k ∏_i φ_{k_i}(x_i),
        G_N = Σ_k μ_k^(-β/2) η_k ∏_i ψ_{k_i}(x_i),    ξ_k, η_k iid N(0, 1),

    with ψ_j(x) = √(c_j/L) cos(jπx/L), c_0 = 1, c_j = 2 (j ≥ 1), on every
    axis; φ_j(x) = √(2/L) sin(jπx/L), j ≥ 1, on the Dirichlet axes and
    φ_j = ψ_j, j ≥ 0, on the others; λ_k, μ_k = π² Σ_i (k_i/L_i)² + α the
    corresponding eigenvalues of -Δ + αI. The constant mode of G_N is
    included. Both series are truncated at s+1 modes per axis and evaluated
    at x_i = L_i (step·j + 1/2)/(s+1), j = 0..m, step = s/m, the grid of
    generate_field_2d.

    Parameters
    ----------
    n_samples, m, s : as in generate_field_2d
    d : int
        Number of axes (after the sample axis) of the output.
    alpha, beta : float
        Shift and exponent of the covariance operator (-Δ + αI)^(-β).
    scale_D, scale_N : float
        Multipliers of G_D and G_N.
    lengths : sequence of d floats, optional
        Side lengths L_i of the box (default: unit cube).
    dirichlet_axes : sequence of int, optional
        Axes (0-based, excluding the sample axis) with Dirichlet conditions
        in G_D (default: all d axes).

    Returns
    -------
    fields : ndarray of shape (n_samples,) + (m+1,)*d
    """
    L = (1.0,) * d if lengths is None else tuple(float(x) for x in lengths)
    dax = tuple(range(d)) if dirichlet_axes is None else tuple(dirichlet_axes)
    nax = tuple(i for i in range(d) if i not in dax)
    k = np.arange(s + 1)
    K = np.meshgrid(*([k] * d), indexing="ij")
    amp = (s + 1) ** (d / 2) / np.sqrt(np.prod(L))
    lam_D = np.pi ** 2 * sum(((Ki + 1) if i in dax else Ki) ** 2 / L[i] ** 2
                             for i, Ki in enumerate(K)) + alpha
    lam_N = np.pi ** 2 * sum(Ki ** 2 / L[i] ** 2
                             for i, Ki in enumerate(K)) + alpha
    cD = amp * scale_D * lam_D ** (-beta / 2)
    cN = amp * scale_N * lam_N ** (-beta / 2)

    step = s // m
    sub = (slice(None),) + (slice(None, None, step),) * d
    all_axes = tuple(range(1, d + 1))
    result = np.empty((n_samples,) + (m + 1,) * d)
    chunk = 32 if d == 3 else 256
    for i0 in range(0, n_samples, chunk):
        c = min(chunk, n_samples - i0)
        xD = np.random.standard_normal((c,) + cD.shape)
        xN = np.random.standard_normal((c,) + cN.shape)
        gD = cD * xD
        if dax:
            gD = idstn(gD, norm="ortho", axes=tuple(1 + i for i in dax))
        if nax:
            gD = idctn(gD, norm="ortho", axes=tuple(1 + i for i in nax))
        gN = idctn(cN * xN, norm="ortho", axes=all_axes)
        result[i0:i0 + c] = (gD + gN)[sub]

    return result


def generate_constrained_data(n_samples, m, s, ua_range=(-10.0, -1.0),
                               ub_range=(1.0, 10.0), alpha_spec=4, tau=3):
    """Generate (f, yd, ua, ub) for constrained OCP data.

    f and yd use the standard spectral generator. ua and ub are independent
    fields plus a constant shift drawn uniformly from ua_range / ub_range,
    clipped so that ua < 0 < ub.

    Parameters
    ----------
    n_samples : int
    m, s, alpha_spec, tau : same as generate_field_2d
    ua_range : (float, float)
        Range of the shift of the lower bound field.
    ub_range : (float, float)
        Range of the shift of the upper bound field.

    Returns
    -------
    f, yd, ua, ub : each (n_samples, m+1, m+1)
    """
    f = generate_field_2d(n_samples, m, s, alpha_spec=alpha_spec, tau=tau)
    yd = generate_field_2d(n_samples, m, s, alpha_spec=alpha_spec, tau=tau, use_dst_only=True)

    ua = np.minimum(
        generate_field_2d(n_samples, m, s, alpha_spec=alpha_spec, tau=tau)
        + np.random.uniform(*ua_range, size=(n_samples, 1, 1)),
        -1e-6
    )
    ub = np.maximum(
        generate_field_2d(n_samples, m, s, alpha_spec=alpha_spec, tau=tau)
        + np.random.uniform(*ub_range, size=(n_samples, 1, 1)),
        1e-6
    )

    return f, yd, ua, ub


def project_to_nodes(fields, nodes):
    """Project grid-sampled fields to FEM nodal values.

    Parameters
    ----------
    fields : ndarray of shape (n_samples, S+1, S+1)
    nodes : ndarray of shape (n_nodes, 2)

    Returns
    -------
    nodal_values : ndarray of shape (n_samples, n_nodes)
    """
    S = fields.shape[1]
    ci = np.round(nodes[:, 0] * (S - 1)).astype(np.intp)
    ri = np.round(nodes[:, 1] * (S - 1)).astype(np.intp)
    return fields[:, ri, ci]
