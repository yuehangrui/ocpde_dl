"""Shared setup for the iUzawa-Net experiments.

Defines the two control-constrained problems, their FEM
discretizations, grid <-> FEM-node mappings, the GRF training-data
distribution, exact-instance grids, and the network configurations. Used by
generate_data.py, train.py and eval_exact.py.

Problems
--------
elliptic  (pinn.elliptic_cc.EllipticCc):
    min ½||y-y_d||² + α/2||u||²,  -Δy = u + f on (0,1)², y|∂Ω = 0,
    0.3 ≤ u ≤ 1.0, α = 1e-3.  Grid 65×65 (m = 64, refinement 6).
parabolic (pinn.parabolic_cc.ParabolicCc):
    min ½∫||y-y_d||² + α/2∫||u||²,  ∂t y - Δy = u + f on (-1,1)²×(0,1],
    y|∂Ω = 0, y(0) = y₀ (fixed), u ≤ 20, α = 0.05.  Grid 33×33×33
    (m = m_T = 32, refinement 5); the time axis is the last grid axis and
    slice 0 is t = 0 (the state slice holds y₀; the control/adjoint slice
    is the natural extension of the discrete adjoint recursion to t = 0).

GRF data distribution
---------------------
Problem parameters (y_d, f) are drawn independently as

    c + s_D·G_D + s_N·G_N,   c ~ U(-a, a),

with G_D ~ GR(0, (-Δ_D + αI)^(-β)) and G_N ~ GR(0, (-Δ_N + αI)^(-β))
independent fields on the problem's domain, α = 10, β = 3
(data_gen.random_fields.generate_dirichlet_neumann_fields). Δ_N is the
Neumann Laplacian, whose constant mode is included in G_N; Δ_D carries
homogeneous Dirichlet conditions on ∂Ω. For the parabolic problem the
fields live on the box Ω × (0, T), Δ acts in (x₁, x₂, t), and the
Dirichlet conditions of G_D hold on the lateral faces ∂Ω × (0, T) only,
with Neumann conditions at t = 0 and t = T. The parameters (a, s_D, s_N)
per field are cfg["data_grf"].
"""

import sys, os as _os
_FILE = _os.path.abspath(__file__)
_PROJECT_ROOT = _os.path.dirname(_FILE)
while not _os.path.exists(_os.path.join(_PROJECT_ROOT, 'fem')) and _PROJECT_ROOT != '/':
    _PROJECT_ROOT = _os.path.dirname(_PROJECT_ROOT)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)
_DL_EXP = _os.path.join(_PROJECT_ROOT, 'dl_experiments')
if _DL_EXP not in sys.path:
    sys.path.insert(0, _DL_EXP)

import numpy as np
import torch

from fem.mesh import CoarsePartition, Mesh, initial_mesh
from fem.mg import MgTorch
from pinn.elliptic_cc import EllipticCc
from pinn.parabolic_cc import ParabolicCc
from iuzawa_net import IUzawaNetF, IUzawaNetS

PROJECT_ROOT = _PROJECT_ROOT
BASE_DIR = _os.path.dirname(_FILE)
DATA_DIR = _os.path.join(BASE_DIR, "data")
CKPT_DIR = _os.path.join(BASE_DIR, "checkpoints")

ELLIPTIC = {
    "m": 64, "grid_size": 65, "refine": 6,          # 65×65 nodes, 3969 free DOFs
    "alpha": 1e-3, "ua": 0.3, "ub": 1.0,
    "domain": (0.0, 1.0),
    # GRF distribution: (a, s_D, s_N) per field, covariance (-Δ + αI)^(-β)
    "s_fourier": 256,
    "data_grf": {"alpha": 10, "beta": 3,
                 "yd": (1, 5, 0.5),
                 "f": (1, 50, 5)},
    # reference solver (BatchedReferenceUzawa)
    "n_iter_ref": 100, "stepsize": 2.0, "omega": 0.5, "chunk": 2048,
}

PARABOLIC = {
    "m": 32, "grid_size": 33, "mT": 32, "refine": 5,  # 33×33 nodes, 961 free DOFs
    "alpha": 0.05, "ub": 20.0, "T": 1.0,
    "domain": (-1.0, 1.0),
    # GRF distribution: (a, s_D, s_N) per field, covariance (-Δ + αI)^(-β)
    "s_fourier": 64,
    "data_grf": {"alpha": 10, "beta": 3,
                 "yd": (10, 500, 50),
                 "f": (2, 200, 20)},
    # reference solver (BatchedParabolicPG)
    "n_iter_ref": 100, "chunk": 512,
}

CFGS = {"elliptic": ELLIPTIC, "parabolic": PARABOLIC}

SPLITS = {"train": 16384, "val": 1024, "test": 2048}
SEED = 42
SEED_OFFSET = {"train": 0, "val": 1, "test": 2}

MODULE_PARAMS = {
    "qa_width": 64,
    "qb_width": 8,
    "qb_width_pre_lift": 64,
    "fno_layers": 3,
    "fno_width": 8,
    "fno_width_pre_proj": 64,
}

MODEL_CFG = {
    "elliptic": dict(
        domain_dim=2, channels=1, modes=(8, 8),
        train_res=(65, 65), padding=(7, 7),
        alpha=ELLIPTIC["alpha"], sa_type="sa", with_bounds=True,
    ),
    "parabolic": dict(
        domain_dim=3, channels=1, modes=(8, 8, 8),
        train_res=(33, 33, 33), padding=(3, 3, 3),
        alpha=PARABOLIC["alpha"], sa_type="sa_time", with_bounds=False,
    ),
}

N_LAYERS = {
    "elliptic": {"full": 6, "shared": 6},
    "parabolic": {"full": 5, "shared": 5},
}


def build_model(problem: str, variant: str, device="cpu"):
    """Instantiate an iUzawa-Net (-F for 'full', -S for 'shared')."""
    cls = {"full": IUzawaNetF, "shared": IUzawaNetS}[variant]
    model = cls(layers=N_LAYERS[problem][variant],
                layer_module_params=MODULE_PARAMS, **MODEL_CFG[problem])
    return model.to(device)


def ckpt_path(problem: str, variant: str) -> str:
    return _os.path.join(CKPT_DIR, f"iuzawa_{problem}_{variant}.pt")


class CoarsePartitionSym(CoarsePartition):
    """Coarse partition of the symmetric domain (-1,1)²."""
    node = 2.0 * CoarsePartition.node - 1.0


def build_mg(problem: str) -> MgTorch:
    """Build the MgTorch hierarchy for a problem's spatial domain."""
    cfg = CFGS[problem]
    cp = CoarsePartitionSym() if cfg["domain"] == (-1.0, 1.0) else CoarsePartition()
    mesh0 = initial_mesh(cp, Mesh())
    return MgTorch(mesh0, refinement_n=cfg["refine"])


def grid_maps(mg: MgTorch, cfg: dict):
    """Index maps between the uniform grid and FEM nodes.

    Returns
    -------
    free_idx : (n_free,) node indices of the free DOFs (row order of
        freeDOF_op).
    gi, gj : (n_nodes,) grid indices of every node: grid[i, j] holds the
        value at (x = lo + j·h, y = lo + i·h).
    """
    lo, hi = cfg["domain"]
    h = (hi - lo) / (cfg["grid_size"] - 1)
    gi = np.round((mg.node[:, 1] - lo) / h).astype(np.intp)
    gj = np.round((mg.node[:, 0] - lo) / h).astype(np.intp)
    free_idx = mg.freeDOF_op.coalesce().indices()[1].unique().cpu().numpy()
    return free_idx, gi, gj


def nodal_to_grid(nodal: np.ndarray, gi, gj, gs: int) -> np.ndarray:
    """(B, n_nodes[, ...]) nodal values -> (B, gs, gs[, ...]) grid arrays."""
    out_shape = (nodal.shape[0], gs, gs) + nodal.shape[2:]
    out = np.zeros(out_shape, dtype=nodal.dtype)
    out[:, gi, gj] = nodal
    return out


def grid_to_nodal(grid: np.ndarray, gi, gj) -> np.ndarray:
    """(B, gs, gs[, ...]) grid arrays -> (B, n_nodes[, ...]) nodal values."""
    return grid[:, gi, gj]


def elliptic_exact_grids(gs: int) -> dict:
    """Evaluate the EllipticCc manufactured instance on a gs×gs grid.

    Returns float64 arrays of shape (gs, gs): yd, f, u (and p_tilde).
    """
    prob = EllipticCc()
    xs = torch.linspace(0.0, 1.0, gs, dtype=torch.float64)
    Y, X = torch.meshgrid(xs, xs, indexing="ij")     # grid[i,j]: y=xs[i], x=xs[j]
    pts = torch.stack([X.reshape(-1), Y.reshape(-1)], dim=-1)
    return {
        "yd": prob.yd_fun(pts).reshape(gs, gs).numpy(),
        "f": prob.f_fun(pts).reshape(gs, gs).numpy(),
        "u": prob.u_fun(pts).reshape(gs, gs).numpy(),
        "p_tilde": prob.p_tilde_fun(pts).reshape(gs, gs).numpy(),
    }


def parabolic_exact_grids(gs: int, gt: int) -> dict:
    """Evaluate the ParabolicCc manufactured instance on a gs×gs×gt grid.

    Grid layout (i, j, k): y = xs[i], x = xs[j], t = ts[k] with
    xs = linspace(-1, 1, gs) and ts = linspace(0, 1, gt); slice k = 0 is
    t = 0. Returns float64 arrays: yd, f, u of shape (gs, gs, gt) and the
    initial state y0 of shape (gs, gs).
    """
    prob = ParabolicCc()
    xs = torch.linspace(-1.0, 1.0, gs, dtype=torch.float64)
    ts = torch.linspace(0.0, 1.0, gt, dtype=torch.float64)
    Y, X, Tt = torch.meshgrid(xs, xs, ts, indexing="ij")
    pts = torch.stack([X.reshape(-1), Y.reshape(-1), Tt.reshape(-1)], dim=-1)
    Y0, X0 = torch.meshgrid(xs, xs, indexing="ij")
    pts0 = torch.stack([X0.reshape(-1), Y0.reshape(-1),
                        torch.zeros_like(X0.reshape(-1))], dim=-1)
    return {
        "yd": prob.yd_fun(pts).reshape(gs, gs, gt).numpy(),
        "f": prob.f_fun(pts).reshape(gs, gs, gt).numpy(),
        "u": prob.u_fun(pts).reshape(gs, gs, gt).numpy(),
        "y0": prob.y_ini_fun(pts0).reshape(gs, gs).numpy(),
    }
