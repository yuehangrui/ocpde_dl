"""Shared setup for the PDOL experiments.

Applies the primal-dual method with operator learning to three
control-constrained problems. The two linear ones (elliptic, parabolic) take
their discretizations, grid <-> FEM-node mappings, exact-instance evaluators
and problem-instance GRF distribution from sec3_constrained.iuzawa_net.problems.
The third has a semilinear parabolic state equation (see "Semilinear problem"
below).

Method
------
Two FNO surrogates per problem (iuzawa_net.FNO), one per PDE role:

    state   : v -> S v, the homogeneous-data solution operator
              (elliptic: -Δy = v, y|∂Ω = 0; parabolic: ∂t y - Δy = v,
              y|∂Ω = 0, y(0) = 0),
    adjoint : w -> S* w, the adjoint solve with source w (elliptic: the
              same operator by self-adjointness, trained as a separate
              checkpoint on its own input distribution; parabolic: the
              backward solve -∂t q - Δq = w, q(T) = 0).

The PD iteration (pdol.PrimalDual) then needs no PDE solves: per iteration
one adjoint and one state forward pass plus pointwise algebra. The fixed
affine part of the parabolic state (evolution e of the nonzero initial
state y0, with e(0) = y0 on the t = 0 grid slice) is computed once with
data_gen.parabolic_solver.BatchedParabolicPG.state_solve and added to the
surrogate output; the surrogates stay linear-operator maps, reusable across
instances.

Semilinear problem
------------------
    min ½||y-y_d||² + α/2||u||² + ⟨e_z,u⟩ + I_[-1,1](u)
    s.t. ∂t y - Δy + R(y) = u + f on (0,1)²×(0,1), y|∂Ω = 0, y(0) = 0,

with R(y) = y(y-0.25)(y+1) and α = 1e-3, discretized like the parabolic
problem (P1 FEM, 33×33 nodes, m_T = 32 backward-Euler steps, grid 33×33×33
with time last) but on the unit square, and solved by
pdol.PrimalDualNonlinear:

 1. S is nonlinear, so the state surrogate learns the whole map
    v = u + f -> y (there is no affine part to split off; y(0) = 0). The
    source f is fed through the same input, which keeps the surrogate
    reusable across instances with different f.
 2. The adjoint equation -∂t z - Δz + R'(y) z = w, z(T) = 0, depends on
    the linearization point as well as on the source, so the adjoint
    surrogate is a two-channel operator A(y, w) ≈ (S'(u))* w. It takes
    y = S(u), so each PD iteration has an extra state evaluation
    y^k = S(u^k + f).
 3. The objective carries the linear term ⟨e_z, u⟩ of the manufactured
    instance; it enters only prox_{τG}(v) = P_[ua,ub]((v - τe_z)/(1+ατ)),
    so the surrogates are unchanged by it (the sampled evaluation
    instances use e_z = 0).

The exact discrete operators are data_gen.semilinear_parabolic_solver
(lumped-mass Newton sweeps for S, the exact transposed sweep for A, and a
projected-gradient solver on the reduced nonconvex problem as the
independent reference); the manufactured instance is
``semilinear_exact_grids``. Step sizes use ατ = 4 and the enlarged rule, with
||S||² replaced by ||S'(u)||² at the manufactured instance's state. The
enlarged bound holds for linear S only; here it is a heuristic.

Surrogate-training input distribution (random fields only)
----------------------------------------------------------
Training (and validation/test-pair) inputs are drawn only from one fixed
family of random fields. Nothing produced by an exact solver enters the
surrogate datasets: no iterate of any optimization trajectory, no
problem-instance field (y_d, f), no control. Every input is

    c + s_D G_D + s_N G_N,    c ~ U(-a, a) per sample,

with G_D, G_N and c independent,

    G_D ~ GR(0, (-Δ_D + αI)^(-β)),    G_N ~ GR(0, (-Δ_N + αI)^(-β)),

and (α, β) = (10, 3), on the domain of the problem: the square (0,1)² for
the elliptic problem and the space-time box Ω × (0, T) for the two
parabolic ones (Ω = (-1,1)² parabolic, (0,1)² semilinear, T = 1), where
Δ acts in (x₁, x₂, t). Δ_N is the Neumann Laplacian; Δ_D carries
homogeneous Dirichlet conditions on ∂Ω (for the space-time box on the
lateral faces ∂Ω × (0, T) only, with Neumann conditions at t = 0, T). On
the square,

    G_D = Σ_{k₁,k₂≥1} λ_k^(-β/2) ξ_k · 2 sin(k₁πx₁) sin(k₂πx₂),
    G_N = Σ_{k₁,k₂≥0} λ_k^(-β/2) η_k · c_{k₁} c_{k₂} cos(k₁πx₁) cos(k₂πx₂),

λ_k = π²(k₁² + k₂²) + α, c_0 = 1, c_j = √2 (the constant mode of G_N is
included), ξ, η iid N(0, 1); on a box the same series runs over the
L²-normalized eigenfunctions of each axis
(data_gen.random_fields.generate_dirichlet_neumann_fields). The
parameters (a, s_D, s_N) per input are cfg["grf_dn"]
(generate_data.sample_grf_inputs).

The linearization channel y of the semilinear adjoint surrogate is
weighted by the fixed ψ(x, t) = 16 x₁(1-x₁)x₂(1-x₂)(t/T)^{2/5}
(semilinear_state_mask), which imposes the homogeneous boundary and
initial conditions of the state.

PD parameters
-------------
tau = 4/alpha per problem (ατ = 4); sigma from the enlarged bound
τσ = safety·(4+2ατ)/(3||S||²). ||S||² is from power iteration on the
discrete solvers (generate_data.py --calibrate); for the elliptic problem it
is 1/(4π⁴) = 1/λ1(-Δ)² on (0,1)².

Evaluation instances
--------------------
The linear problems are evaluated on the iuzawa_net instance datasets (yd, f
and the reference optimal control of {elliptic,parabolic}_test.npz), which
are not regenerated here: run
    python dl_experiments/sec3_constrained/iuzawa_net/generate_data.py
if they are missing (only the test split is required:
--n-train 0 --n-val 0).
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

from iuzawa_net import FNO
from sec3_constrained.iuzawa_net.problems import (   # noqa: F401  (re-exports)
    ELLIPTIC as _C10_ELLIPTIC,
    PARABOLIC as _C10_PARABOLIC,
    DATA_DIR as INSTANCE_DATA_DIR,      # iuzawa_net instance datasets
    SEED,
    build_mg as _build_mg_c10, grid_maps, grid_to_nodal, nodal_to_grid,
    elliptic_exact_grids, parabolic_exact_grids,
)

PROJECT_ROOT = _PROJECT_ROOT
BASE_DIR = _os.path.dirname(_FILE)
DATA_DIR = _os.path.join(BASE_DIR, "data")
CKPT_DIR = _os.path.join(BASE_DIR, "checkpoints")

ELLIPTIC = {
    **_C10_ELLIPTIC,
    # Surrogate-training inputs c + s_D G_D + s_N G_N, covariance
    # (-Δ + αI)^(-β), (a, s_D, s_N) per role, c ~ U(-a, a). This "alpha" is
    # not the regularization parameter cfg["alpha"]; "data_grf" holds the
    # instance distribution.
    "grf_dn": {"alpha": 10, "beta": 3,
               "state": (2, 50, 5),
               "adjoint": (1, 10, 1)},
    "S_norm_sq": 2.5665e-3,     # 1/(4π⁴)
    "pd_tau": 4000.0,           # ατ = 4
}

PARABOLIC = {
    **_C10_PARABOLIC,
    # Surrogate-training inputs c + s_D G_D + s_N G_N, keys as in ELLIPTIC
    "grf_dn": {"alpha": 10, "beta": 3,
               "state": (10, 500, 50),
               "adjoint": (10, 300, 30)},
    "S_norm_sq": 3.106e-2,      # from --calibrate
    "pd_tau": 80.0,             # ατ = 4
}

# Semilinear parabolic problem (see module docstring); its instance datasets
# are generated by generate_data.py --role instances.
SEMILINEAR = {
    "m": 32, "grid_size": 33, "mT": 32, "refine": 5,
    "alpha": 1e-3, "ua": -1.0, "ub": 1.0, "T": 1.0,
    "domain": (0.0, 1.0),
    "roots": (0.0, 0.25, -1.0),         # R(y) = (y-c1)(y-c2)(y-c3)
    # Surrogate-training inputs c + s_D G_D + s_N G_N, keys as in ELLIPTIC;
    # the adjoint takes two input channels, the source w ("adjoint") and
    # the linearization state y ("adjoint_state", weighted by ψ).
    "s_fourier": 64,
    "grf_dn": {"alpha": 10, "beta": 3,
               "state": (2, 100, 10),
               "adjoint": (0.2, 10, 1),
               "adjoint_state": (0.5, 20, 2)},
    "chunk": 512,
    # Instance distribution (evaluation only), keys as in the iuzawa_net
    # configs: y_d, f = c + s_D G_D + s_N G_N, (a, s_D, s_N) per field
    "data_grf": {"alpha": 10, "beta": 3,
                 "yd": (1, 20, 2),
                 "f": (1, 200, 20)},
    "n_iter_ref": 200,                  # reduced-PG reference iterations
    "S_norm_sq": 2.4489e-3,             # ||S'(u*)||², from --calibrate
    "pd_tau": 4000.0,                   # ατ = 4
}

CFGS = {"elliptic": ELLIPTIC, "parabolic": PARABOLIC, "semilinear": SEMILINEAR}

LINEAR_PROBLEMS = ("elliptic", "parabolic")
NONLINEAR_PROBLEMS = ("semilinear",)

PD_PARAMS = {
    "sigma_rule": "enlarged", "safety": 0.9,
    "rho": 1.0, "tol": 1e-5, "max_iter": 500, "min_iter": 3,
}

ROLES = ("state", "adjoint")

# The space-time splits are smaller to bound the size of the 33³ pair files.
SPLITS = {
    "elliptic": {"train": 16384, "val": 1024, "test": 2048},
    "parabolic": {"train": 8192, "val": 1024, "test": 2048},
    "semilinear": {"train": 8192, "val": 1024, "test": 1024},
}
SEED_OFFSET = {"train": 0, "val": 1, "test": 2}
ROLE_OFFSET = {"state": 0, "adjoint": 10, "instances": 20}


def split_seed(role: str, mode: str) -> int:
    return SEED + SEED_OFFSET[mode] + ROLE_OFFSET[role]


# One iuzawa_net.FNO architecture per problem, shared by the two roles.
MODEL_CFG = {
    "elliptic": dict(
        domain_dim=2, input_channels=1, output_channels=1,
        layers=4, modes=(12, 12), width=32, width_pre_proj=128,
        train_res=(65, 65), padding=(7, 7),
    ),
    "parabolic": dict(
        domain_dim=3, input_channels=1, output_channels=1,
        layers=4, modes=(8, 8, 8), width=20, width_pre_proj=128,
        train_res=(33, 33, 33), padding=(3, 3, 3),
    ),
    "semilinear": dict(
        domain_dim=3, input_channels=1, output_channels=1,
        layers=4, modes=(8, 8, 8), width=20, width_pre_proj=128,
        train_res=(33, 33, 33), padding=(3, 3, 3),
    ),
}

# Input channels per (problem, role): the semilinear adjoint A(y, p) takes the
# linearization state and the source as two stacked input fields.
INPUT_CHANNELS = {("semilinear", "adjoint"): 2}


def n_channels(problem: str, role: str) -> int:
    return INPUT_CHANNELS.get((problem, role), 1)


def role_channels(problem: str, role: str):
    """Input channels of a surrogate role: (npz key, grf_dn key, masked).

    Channel order is the argument order of the exact operator and of the
    network's trailing input axis.
    """
    if problem == "semilinear" and role == "adjoint":
        # A(y, w): the linearization state y and the adjoint source w
        return (("y", "adjoint_state", True), ("w", "adjoint", False))
    return ((("v" if role == "state" else "w"), role, False),)


def input_keys(problem: str, role: str):
    return tuple(c[0] for c in role_channels(problem, role))


# Input channel in which a surrogate is positively 1-homogeneous: A(y, w) is
# linear in w, so the network is applied to w/rms(w) and its output multiplied
# by rms(w), identically in data loading, evaluation and the PD iteration. This
# makes A(y, 0) = 0 exact, which matters because the PD iteration starts at p⁰ = 0.
HOM_CHANNEL = {("semilinear", "adjoint"): 1}


def hom_channel(problem: str, role: str):
    return HOM_CHANNEL.get((problem, role))


def hom_scale(w, eps: float = 1e-30):
    """Per-sample rms of a (B, *grid) field, shaped for broadcasting."""
    flat = w.reshape(w.shape[0], -1)
    s = flat.pow(2).mean(dim=1).sqrt()
    return s.reshape((-1,) + (1,) * (w.ndim - 1)).clamp(min=eps)


def build_model(problem: str, device="cpu", role: str = "state") -> FNO:
    """Instantiate the surrogate FNO for a (problem, role)."""
    cfg = dict(MODEL_CFG[problem], input_channels=n_channels(problem, role))
    return FNO(**cfg).to(device)


def ckpt_path(problem: str, role: str) -> str:
    return _os.path.join(CKPT_DIR, f"pdol_{problem}_{role}.pt")


def quad_weight(problem: str, gs: int, gt: int | None = None) -> float:
    """Quadrature weight of one grid cell at resolution gs (× gt in time)."""
    lo, hi = CFGS[problem]["domain"]
    hx = (hi - lo) / (gs - 1)
    if problem == "elliptic":
        return hx * hx
    ht = CFGS[problem]["T"] / ((gt if gt is not None else gs) - 1)
    return hx * hx * ht


def build_mg(problem: str):
    """Build the MgTorch hierarchy for a problem's spatial domain."""
    if problem in LINEAR_PROBLEMS:
        return _build_mg_c10(problem)
    from fem.mesh import CoarsePartition, Mesh, initial_mesh
    from fem.mg import MgTorch
    return MgTorch(initial_mesh(CoarsePartition(), Mesh()),
                   refinement_n=CFGS[problem]["refine"])


def pd_sigma(problem: str, rule: str | None = None) -> float:
    """Return the dual step size for a problem from the configured rule."""
    from pdol import step_sigma
    cfg = CFGS[problem]
    return step_sigma(cfg["alpha"], cfg["pd_tau"], cfg["S_norm_sq"],
                      rule=rule or PD_PARAMS["sigma_rule"],
                      safety=PD_PARAMS["safety"])


def build_mg_refined(problem: str, extra_refine: int = 0):
    """Build the MgTorch hierarchy at cfg["refine"] + extra (2× evaluation)."""
    from fem.mesh import CoarsePartition, Mesh, initial_mesh
    from fem.mg import MgTorch
    from sec3_constrained.iuzawa_net.problems import CoarsePartitionSym
    cfg = CFGS[problem]
    cp = CoarsePartitionSym() if cfg["domain"] == (-1.0, 1.0) \
        else CoarsePartition()
    return MgTorch(initial_mesh(cp, Mesh()),
                   refinement_n=cfg["refine"] + extra_refine)


# Exact discrete operators as batched float64 grid callables. Grid sources are
# restricted to the free DOFs before the solve (boundary-node values are
# dropped), as in the iuzawa_net instance data; solutions are extended by zero
# to the boundary.

class EllipticOps:
    """Direct solves of the discrete Poisson operator, K y = M v.

    A single dense Cholesky factorization of K serves both roles: the
    operator is self-adjoint, so state(v) = S v and adjoint(w) = S* w are the
    same solve.
    """

    def __init__(self, mg, cfg, device=None):
        self.device = torch.device(device) if device is not None else \
            torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.M = mg.M_free.to(self.device)
        self._chol = torch.linalg.cholesky(
            mg.S_free.to(self.device).to_dense().to(torch.float64))
        free_idx, gi, gj = grid_maps(mg, cfg)
        self.free_idx = torch.as_tensor(free_idx, device=self.device)
        self.gi = torch.as_tensor(gi, device=self.device)
        self.gj = torch.as_tensor(gj, device=self.device)
        self.gs = cfg["grid_size"]
        self.n_nodes = mg.node.shape[0]
        self.n_free = mg.n_free

    def solve_free(self, v_free):
        """K⁻¹ M v for v of shape (B, n_free)."""
        rhs = torch.sparse.mm(self.M, v_free.T)
        return torch.cholesky_solve(rhs, self._chol).T

    def _to_free(self, grid):
        return grid[:, self.gi, self.gj][:, self.free_idx]

    def _to_grid(self, y_free):
        B = y_free.shape[0]
        full = torch.zeros(B, self.n_nodes, dtype=y_free.dtype,
                           device=self.device)
        full[:, self.free_idx] = y_free
        grid = torch.zeros(B, self.gs, self.gs, dtype=y_free.dtype,
                           device=self.device)
        grid[:, self.gi, self.gj] = full
        return grid

    def state(self, v):
        """(B, gs, gs) grid source -> (B, gs, gs) grid solution."""
        return self._to_grid(self.solve_free(self._to_free(v)))

    adjoint = state    # self-adjoint

    def estimate_S_norm_sq(self, n_iter=60):
        """||S||² = λ_max(S)² by M-weighted power iteration (S is PSD)."""
        v = torch.randn(1, self.n_free, dtype=torch.float64,
                        device=self.device)
        lam = 0.0
        for _ in range(n_iter):
            Mv = torch.sparse.mm(self.M, v.T).T
            v = v / torch.sqrt((v * Mv).sum())
            w = self.solve_free(v)
            Mw = torch.sparse.mm(self.M, w.T).T
            lam = (v * Mw).sum().item()
            v = w
        return lam ** 2


class _SpaceTimeGridOps:
    """Grid <-> free-DOF maps for the space-time problems.

    Grid layout (B, gs, gs, gt) with time last and slice 0 at t = 0; the
    solver fields are (B, mT, n_free) at t_1..t_mT.
    Subclasses set gs, mT, gi, gj, free_idx, n_nodes, n_free, device.
    """

    def _to_free(self, grid):
        """(B, gs, gs, gt) -> (B, mT, n_free), dropping the t = 0 slice."""
        nod = grid[:, self.gi, self.gj]              # (B, n_nodes, gt)
        return nod.permute(0, 2, 1)[:, 1:, :][:, :, self.free_idx]

    def _slice0_free(self, grid):
        return grid[:, self.gi, self.gj][:, self.free_idx, 0]

    def _to_grid(self, y_free, slice0_free):
        """(B, mT, n_free) + (B, n_free) t = 0 slice -> (B, gs, gs, gt)."""
        B = y_free.shape[0]
        full = torch.zeros(B, self.mT + 1, self.n_nodes, dtype=y_free.dtype,
                           device=self.device)
        full[:, 1:, self.free_idx] = y_free
        full[:, 0, self.free_idx] = slice0_free
        nod = full.permute(0, 2, 1)                  # (B, n_nodes, gt)
        grid = torch.zeros(B, self.gs, self.gs, self.mT + 1,
                           dtype=y_free.dtype, device=self.device)
        grid[:, self.gi, self.gj] = nod
        return grid


class ParabolicOps(_SpaceTimeGridOps):
    """Batched grid wrappers around BatchedParabolicPG's direct sweeps.

    Grid layout (B, gs, gs, gt) with time last, slice 0 at t = 0: state
    solutions carry y(0) on slice 0 (zero for the pure operator), adjoint
    solutions carry the t = 0 extension of the discrete backward recursion.
    ``e_grid`` is the evolution of the fixed initial state y0 (slice 0 = y0);
    ``state_affine`` adds it, which is the full state map the PD iteration
    needs.

    Pass gs/mT overrides for the double-resolution evaluation.
    """

    def __init__(self, mg, cfg, gs=None, mT=None):
        from data_gen.parabolic_solver import BatchedParabolicPG
        self.gs = gs or cfg["grid_size"]
        self.mT = mT or cfg["mT"]
        self.pg = BatchedParabolicPG(mg, alpha=cfg["alpha"], mT=self.mT,
                                     T=cfg["T"], ua=None, ub=cfg["ub"])
        self.device = self.pg.device
        cfg_res = dict(cfg, grid_size=self.gs)
        free_idx, gi, gj = grid_maps(mg, cfg_res)
        self.free_idx = torch.as_tensor(free_idx, device=self.device)
        self.gi = torch.as_tensor(gi, device=self.device)
        self.gj = torch.as_tensor(gj, device=self.device)
        self.n_nodes = mg.node.shape[0]
        self.n_free = mg.n_free

        y0 = parabolic_exact_grids(self.gs, self.mT + 1)["y0"]
        y0_nod = torch.as_tensor(y0, dtype=torch.float64,
                                 device=self.device)[self.gi, self.gj]
        self.y0_free = y0_nod[self.free_idx]
        e = self.pg.state_solve(
            torch.zeros(1, self.mT, self.n_free, dtype=torch.float64,
                        device=self.device), self.y0_free)
        self.e_grid = self._to_grid(e, self.y0_free.unsqueeze(0))[0]

    def state_pure(self, v):
        """S v with zero initial state; grid slice 0 is 0."""
        y = self.pg.state_solve(self._to_free(v))
        return self._to_grid(y, torch.zeros(y.shape[0], self.n_free,
                                            dtype=y.dtype, device=self.device))

    def state_affine(self, v):
        """Full state map S v + e (fixed initial state included)."""
        return self.state_pure(v) + self.e_grid

    def adjoint(self, w):
        """S* w; grid slice 0 holds the t = 0 extension of the recursion."""
        q = self.pg.adjoint_solve(self._to_free(w))
        w0 = self._slice0_free(w)
        q0 = self.pg.adjoint_at_t0(q, w0, torch.zeros_like(w0))
        return self._to_grid(q, q0)

    def estimate_S_norm_sq(self):
        """||S||² measured by the solver's power iteration at construction."""
        return self.pg._lip - self.pg.alpha


class SemilinearOps(_SpaceTimeGridOps):
    """Batched grid wrappers around the semilinear parabolic solvers.

    ``state`` is the nonlinear solution operator v = u + f -> y of
    ∂t y - Δy + R(y) = v (y(0) = 0, so grid slice 0 is zero, and there is
    no affine part to add outside the operator); ``adjoint`` is the
    two-argument operator A(y, w) = (S'(u))* w, the backward solve of
    -∂t z - Δz + R'(y) z = w with z(T) = 0.

    Pass gs/mT overrides for the double-resolution evaluation.
    """

    def __init__(self, mg, cfg, gs=None, mT=None):
        from data_gen.semilinear_parabolic_solver import (
            BatchedSemilinearParabolic)
        self.gs = gs or cfg["grid_size"]
        self.mT = mT or cfg["mT"]
        self.sol = BatchedSemilinearParabolic(
            mg, mT=self.mT, T=cfg["T"], roots=cfg["roots"],
            alpha=cfg["alpha"], ua=cfg["ua"], ub=cfg["ub"])
        self.device = self.sol.device
        cfg_res = dict(cfg, grid_size=self.gs)
        free_idx, gi, gj = grid_maps(mg, cfg_res)
        self.free_idx = torch.as_tensor(free_idx, device=self.device)
        self.gi = torch.as_tensor(gi, device=self.device)
        self.gj = torch.as_tensor(gj, device=self.device)
        self.n_nodes = mg.node.shape[0]
        self.n_free = mg.n_free

    def state(self, v):
        """S(v); grid slice 0 is the (zero) initial state."""
        y = self.sol.state_solve(self._to_free(v))
        return self._to_grid(y, torch.zeros(y.shape[0], self.n_free,
                                            dtype=y.dtype,
                                            device=self.device))

    def adjoint(self, y, w):
        """A(y, w) = (S'(u))* w; slice 0 extends the backward recursion."""
        yf = self._to_free(y)
        z = self.sol.adjoint_solve(yf, self._to_free(w))
        z0 = self.sol.adjoint_at_t0(self._slice0_free(y), z[:, 0],
                                    self._slice0_free(w))
        return self._to_grid(z, z0)

    def merge_free(self, base, u_free):
        """Overwrite the free DOFs at t_1..t_mT of a grid with (B, mT, n_free).

        The remaining entries of ``base`` (boundary nodes, t = 0 slice)
        should carry ``stationary_control``: the control has no boundary
        condition, and the PD primal update acts pointwise on the whole grid,
        so on ∂Ω it converges to P((-e_z)/α) (the adjoint vanishes there).
        Zero-filling them misstates the reference control.
        """
        out = base.clone()
        out[:, self.gi[self.free_idx], self.gj[self.free_idx], 1:] = \
            u_free.permute(0, 2, 1)
        return out

    def stationary_control(self, y, yd, ez=None):
        """KKT control P_[ua,ub]((p - e_z)/α) with p = -A(y, y - y_d).

        Grid-in/grid-out. Used to fill the t = 0 slice of reference
        controls, which is not a degree of freedom of the discrete problem
        but is carried by the grid datasets: the primal update of the PD
        iteration applies exactly this formula there.
        """
        cfg = SEMILINEAR
        z = self.adjoint(y, y - yd)
        if ez is not None:
            z = z + ez
        return torch.clamp(-z / cfg["alpha"], min=cfg["ua"], max=cfg["ub"])

    def estimate_S_norm_sq(self, y=None, n_iter=40):
        """||S'(u)||² at a state grid y (default: the exact instance's)."""
        if y is None:
            ex = semilinear_exact_grids(self.gs, self.mT + 1)
            y = torch.as_tensor(ex["y"][None], dtype=torch.float64,
                                device=self.device)
        return self.sol.estimate_S_norm_sq(self._to_free(y), n_iter=n_iter)


def semilinear_state_mask(gs: int, gt: int, cfg: dict | None = None):
    """ψ(x, t) = 16 x₁(1-x₁) x₂(1-x₂) (t/T)^{2/5}, max 1, on the exact grid.

    Fixed weight imposing the homogeneous boundary and initial conditions
    on the linearization channel y of the adjoint surrogate's input. It is
    deterministic and instance-independent.
    """
    cfg = cfg or SEMILINEAR
    xs = np.linspace(0.0, 1.0, gs)
    ts = np.linspace(0.0, cfg["T"], gt)
    Y, X, Tt = np.meshgrid(xs, xs, ts, indexing="ij")
    return 16.0 * X * (1.0 - X) * Y * (1.0 - Y) * (Tt / cfg["T"]) ** 0.4


def semilinear_exact_grids(gs: int, gt: int, alpha: float | None = None,
                           cfg: dict | None = None) -> dict:
    """Evaluate the manufactured semilinear instance on a gs×gs×gt grid.

    Grid layout as in ``parabolic_exact_grids`` ((i, j, k) ↔ y = xs[i],
    x = xs[j], t = ts[k] with xs = linspace(0,1,gs), ts = linspace(0,1,gt)).

    With S(x) = sin(πx₁)sin(πx₂), T(t) = a t² + b t,
    a = -(2π²+1)/(2π²+2), b = 1 and U(t) = 2π²T(t) + T'(t),

        y* = S·T,     w = S·U (the unconstrained optimal control),
        p* = α·w,     u* = -1 on the lower triangle {x₁ ≤ ½, x₂ ≤ ½-x₁},
                      +1 on the upper triangle {x₁ ≥ ½, x₂ ≥ 3/2-x₁}
                         and on {w ≥ u_b}, w elsewhere,

    and the data manufactured from the first-order system,

        f   = ∂t y* - Δy* + R(y*) - u*,
        y_d = y* - ∂t p* - Δp* + R'(y*) p*,
        e_z = (p* - α u_a)_+ (lower active), -(α u_b - p*)_+ (upper active),
              p* - α w (inactive),

    which make (y*, u*) a KKT point of the OCP with u* = P_[ua,ub]((p*-e_z)/α).

    Sign convention: the adjoint satisfies -∂t p - Δp + R'(y)p = y_d - y and
    the gradient condition is αu + e_z - p = 0. ``pinn.semilinear_parabolic_cc``
    stores the negated adjoint p̃ = -p*/α and its ``ez_fun`` applies the
    three formulas above to that negated variable, so its e_z differs. The
    shared quantities (y*, u*, f, y_d) agree and are taken from that class.

    Returns float64 arrays of shape (gs, gs, gt): y, u, p, w, f, yd, ez.
    """
    from pinn.semilinear_parabolic_cc import SemilinearParabolicCc
    cfg = cfg or SEMILINEAR
    alpha = cfg["alpha"] if alpha is None else alpha
    ua, ub = cfg["ua"], cfg["ub"]

    prob = SemilinearParabolicCc(alpha=alpha, ua=ua, ub=ub)
    xs = torch.linspace(0.0, 1.0, gs, dtype=torch.float64)
    ts = torch.linspace(0.0, cfg["T"], gt, dtype=torch.float64)
    Y, X, Tt = torch.meshgrid(xs, xs, ts, indexing="ij")
    pts = torch.stack([X.reshape(-1), Y.reshape(-1), Tt.reshape(-1)], dim=-1)
    shp = (gs, gs, gt)

    def _ev(fn):
        return fn(pts).reshape(shp).numpy()

    y = _ev(prob.y_fun)
    u = _ev(prob.u_fun)
    f = _ev(prob.f_fun)
    yd = _ev(prob.yd_fun)
    w = -_ev(prob.p_tilde_fun)        # unconstrained control (= p*/α)
    p = alpha * w

    lower = ((X <= 0.5) & (Y <= -X + 0.5)).numpy()
    upper = (((X >= 0.5) & (Y >= -X + 1.5)).numpy()) | (w >= ub)
    ez = np.where(lower, np.maximum(p - alpha * ua, 0.0),
                  np.where(upper, -np.maximum(alpha * ub - p, 0.0),
                           p - alpha * w))
    return {"y": y, "u": u, "p": p, "w": w, "f": f, "yd": yd, "ez": ez}
