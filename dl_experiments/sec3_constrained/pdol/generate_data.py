#!/usr/bin/env python3
"""Generate FNO surrogate training pairs for the PDOL experiments.

Builds operator inputs from the random-field family c + s_D G_D + s_N G_N
described in problems.py, computes the operator targets with the exact
discrete solvers (no OCP solve is involved, hence no convergence gate), and
saves grid-format npz files per surrogate role:

    data/{problem}_state_{split}.npz    — v, y : state pairs   y = S v
    data/{problem}_adjoint_{split}.npz  — w, q : adjoint pairs q = S* w

Shapes are (N, 65, 65) float32 (elliptic) and (N, 33, 33, 33) float32
(parabolic/semilinear; time last, slice 0 at t = 0: zero for the state
pairs, the t = 0 extension of the backward recursion for the adjoint
pairs).

For the semilinear problem the state pairs are those of the nonlinear
operator y = S(v) and the adjoint file carries three fields — the
linearization state y, the source w and the target q = A(y, w) — since
the adjoint of a nonlinear state equation is parameterized by both (see
problems.py). Its y channel is drawn as ψ·(c + s_D G_D + s_N G_N) with
the fixed weight ψ = 16 x₁(1-x₁)x₂(1-x₂)(t/T)^{2/5}, which imposes the
homogeneous boundary and initial conditions; ψ is deterministic and the
same for every sample.

The evaluation instances (yd, f, reference u*) of the two linear problems
are the iuzawa_net instance datasets (problems.py docstring) and are not
generated here. ``--role instances`` generates data/semilinear_test.npz with
its own (yd, f) and the reference controls of the reduced projected-gradient
solver. No solver output enters the surrogate inputs (see problems.py).

--calibrate (saves nothing) reports:
  * measured ||S||² vs the configured value and the resulting step sizes,
  * PD-FEM (the pdol.PrimalDual loop with exact solvers) on sampled
    instances: iteration counts under the enlarged vs classical step-size
    rule, and the control error vs the batched reference OCP solver,
  * coverage of the actual PD iterate pools (state inputs ū + f, duals p)
    and of the exact manufactured instance within the surrogate
    training-input distribution — norms and pointwise ranges, plus two
    shape statistics, the roughness ratio ||diff v||/rms(v) and the
    constant-component ratio |mean v|/rms(v).

Usage:
    python dl_experiments/sec3_constrained/pdol/generate_data.py --smoke
    python dl_experiments/sec3_constrained/pdol/generate_data.py \
        --problem elliptic --role state
    python dl_experiments/sec3_constrained/pdol/generate_data.py \
        --problem semilinear --role instances
    python dl_experiments/sec3_constrained/pdol/generate_data.py --calibrate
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

import argparse
import time

import numpy as np
import torch

from data_gen.batch_solver import BatchedReferenceUzawa
from data_gen.random_fields import generate_dirichlet_neumann_fields
from pdol import PrimalDual, PrimalDualNonlinear
from sec3_constrained.iuzawa_net.generate_data import (
    sample_elliptic_fields, sample_parabolic_fields,
)
from sec3_constrained.pdol.problems import (
    CFGS, DATA_DIR, LINEAR_PROBLEMS, PD_PARAMS, ROLES, SPLITS,
    EllipticOps, ParabolicOps, SemilinearOps, build_mg,
    elliptic_exact_grids, parabolic_exact_grids, semilinear_exact_grids,
    semilinear_state_mask, role_channels,
    pd_sigma, quad_weight, split_seed,
)

torch.set_default_dtype(torch.float64)


def sample_grf_inputs(problem, n, cfg, role, grf_key=None, mask=None):
    """Sample operator inputs c + s_D G_D + s_N G_N of a training channel.

    The distribution is described in problems.py, with (α, β) =
    cfg["grf_dn"]["alpha"], ["beta"] and (a, s_D, s_N) =
    cfg["grf_dn"][grf_key or role]. ``mask`` is an optional fixed weight
    applied to the sum (ψ for the linearization channel of the semilinear
    adjoint).
    """
    spec = cfg["grf_dn"]
    d = 2 if problem == "elliptic" else 3
    lo, hi = cfg["domain"]
    lengths = (hi - lo,) * 2 + ((cfg["T"],) if d == 3 else ())
    a, s_D, s_N = spec[grf_key or role]
    g = generate_dirichlet_neumann_fields(
        n, cfg["m"], cfg["s_fourier"], d, spec["alpha"], spec["beta"],
        s_D, s_N, lengths=lengths, dirichlet_axes=(0, 1))
    g += np.random.uniform(-a, a, size=(n,) + (1,) * d)
    if mask is not None:
        g = g * mask
    return g


def sample_role_inputs(problem, n, cfg, role):
    """Sample all input channels of a surrogate role as a dict of grids."""
    mask = None
    if problem == "semilinear":
        mask = semilinear_state_mask(cfg["grid_size"], cfg["mT"] + 1, cfg)
    return {key: sample_grf_inputs(problem, n, cfg, role, grf_key=gkey,
                                   mask=mask if masked else None)
            for key, gkey, masked in role_channels(problem, role)}


def sample_instance_fields(problem, n, cfg):
    """Sample (yd, f) from the problem-instance distribution.

    Uses the iuzawa_net samplers with the problem's "data_grf" entry (the
    space-time sampler for the semilinear one). For the linear problems only
    the --calibrate diagnostics use them; for the semilinear one they also
    define the evaluation instances written by ``--role instances``. Instance
    fields are never part of any surrogate training input.
    """
    sampler = sample_elliptic_fields if problem == "elliptic" \
        else sample_parabolic_fields
    return sampler(n, cfg)


def gen_instance_split(problem, ops, n, seed, cfg):
    """Sample instances (yd, f) and solve them with the reference solver.

    The reference is projected gradient on the reduced (nonconvex) problem,
    an iteration independent of the primal-dual scheme under test.
    """
    assert problem == "semilinear", "only the semilinear instances are new"
    np.random.seed(seed)
    torch.manual_seed(seed)
    dev = ops.device
    gs, gt = cfg["grid_size"], cfg["mT"] + 1

    yd_np, f_np = sample_instance_fields(problem, n, cfg)
    u_out = np.zeros((n, gs, gs, gt), dtype=np.float32)
    kkt = np.zeros(n)

    chunk = cfg["chunk"]
    for i0 in range(0, n, chunk):
        i1 = min(i0 + chunk, n)
        yd_g = torch.from_numpy(yd_np[i0:i1]).to(dev)
        f_g = torch.from_numpy(f_np[i0:i1]).to(dev)
        u, y, z, k = ops.sol.reduced_pg_solve(ops._to_free(f_g),
                                              ops._to_free(yd_g),
                                              n_iter=cfg["n_iter_ref"])
        zero0 = torch.zeros(i1 - i0, ops.n_free, dtype=u.dtype, device=dev)
        # boundary nodes and the t = 0 slice are not control DOFs: fill them
        # with the KKT formula the PD primal update converges to (merge_free)
        u_g = ops.merge_free(
            ops.stationary_control(ops._to_grid(y, zero0), yd_g), u)
        u_out[i0:i1] = u_g.cpu().numpy().astype(np.float32)
        kkt[i0:i1] = k
        print(f"    solved {i1}/{n}", flush=True)

    return {"yd": yd_np.astype(np.float32), "f": f_np.astype(np.float32),
            "u": u_out, "kkt": kkt}


def _operator(problem, role, ops):
    """Exact discrete operator of a surrogate role, as a grid callable."""
    if role == "adjoint":
        return ops.adjoint
    if problem == "elliptic":
        return ops.state
    if problem == "semilinear":
        return ops.state                    # nonlinear, no affine part
    # state targets are the pure operator S (the parabolic affine part e
    # is added outside the net, see problems.ParabolicOps.state_affine)
    return ops.state_pure


def gen_role_split(problem, role, ops, n, seed, cfg):
    """Sample n GRF inputs for a role and solve for the operator targets."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    dev = ops.device

    x_in = sample_role_inputs(problem, n, cfg, role)
    out_key = "y" if role == "state" else "q"
    data = {k: v.astype(np.float32) for k, v in x_in.items()}
    tgt = np.zeros(next(iter(x_in.values())).shape, dtype=np.float32)
    op = _operator(problem, role, ops)

    chunk = cfg["chunk"]
    for i0 in range(0, n, chunk):
        i1 = min(i0 + chunk, n)
        args = [torch.from_numpy(v[i0:i1]).to(dev) for v in x_in.values()]
        tgt[i0:i1] = op(*args).cpu().numpy().astype(np.float32)
        print(f"    solved {i1}/{n}", flush=True)
    data[out_key] = tgt

    perm = np.random.permutation(n)
    data = {k: v[perm] for k, v in data.items()}

    for k, v in data.items():
        flat = v.reshape(n, -1).astype(np.float64)
        rms = np.sqrt((flat ** 2).mean(axis=1))
        dc = np.abs(flat.mean(axis=1)) / np.maximum(rms, 1e-300)
        print(f"    {k:2s} range [{v.min():+.2e}, {v.max():+.2e}]   "
              f"rms p5/50/95 = {np.percentile(rms, 5):.2e}/"
              f"{np.percentile(rms, 50):.2e}/{np.percentile(rms, 95):.2e}   "
              f"|mean|/rms {dc.mean():.4f}")
    return data


class _StatPool:
    """Streaming pointwise range, discrete-L² norms and shape diagnostics.

    The per-sample shape diagnostics are the roughness ratio
    sqrt(mean_axes mean (Δv)²) / rms(v) and the constant-component ratio
    |mean v| / rms(v).
    """

    def __init__(self, w):
        self.w = w
        self.mn, self.mx = np.inf, -np.inf
        self.norms, self.rough, self.dc = [], [], []

    def add(self, t):
        t = t.detach().to(torch.float64)
        self.mn = min(self.mn, t.min().item())
        self.mx = max(self.mx, t.max().item())
        flat = t.reshape(t.shape[0], -1)
        self.norms.append(
            (self.w ** 0.5 * flat.norm(dim=1)).cpu().numpy())
        rms = flat.pow(2).mean(dim=1).sqrt().clamp(min=1e-300)
        dims = tuple(range(1, t.ndim))
        d2 = sum(torch.diff(t, dim=ax).pow(2).mean(dim=dims) for ax in dims)
        self.rough.append(((d2 / (t.ndim - 1)).sqrt() / rms).cpu().numpy())
        self.dc.append((flat.mean(dim=1).abs() / rms).cpu().numpy())

    def all_norms(self):
        return np.concatenate(self.norms)

    def line(self):
        nr = self.all_norms()
        return (f"range [{self.mn:+9.3e}, {self.mx:+9.3e}]   "
                f"||.|| p5/50/95 = {np.percentile(nr, 5):.3e}/"
                f"{np.percentile(nr, 50):.3e}/{np.percentile(nr, 95):.3e}")

    def shape_line(self):
        ro, dc = np.concatenate(self.rough), np.concatenate(self.dc)
        return (f"roughness p5/50/95 = {np.percentile(ro, 5):.3f}/"
                f"{np.percentile(ro, 50):.3f}/{np.percentile(ro, 95):.3f}   "
                f"|mean|/rms p50/95 = {np.percentile(dc, 50):.3f}/"
                f"{np.percentile(dc, 95):.3f}")


def _pct(samples, value):
    return 100.0 * float((samples < value).mean())


def _reference_controls(problem, ops, mg, yd_g, f_g, cfg):
    """Reference optimal controls of sampled instances (grid, float64)."""
    alpha = cfg["alpha"]
    if problem == "elliptic":
        solver = BatchedReferenceUzawa(mg, alpha=alpha, omega=cfg["omega"])
        f_free = ops._to_free(f_g)
        yd_free = ops._to_free(yd_g)
        _, _, p, _ = solver.solve(f_free, yd_free, cfg["ua"], cfg["ub"],
                                  n_iter=cfg["n_iter_ref"],
                                  stepsize=cfg["stepsize"], verbose=False)
        p_grid = ops._to_grid(p)
        return torch.clamp(-p_grid / alpha, cfg["ua"], cfg["ub"])
    f_free = ops._to_free(f_g)
    yd_free = ops._to_free(yd_g)
    _, _, p, _ = ops.pg.solve(f_free, yd_free, ops.y0_free,
                              n_iter=cfg["n_iter_ref"], verbose=False)
    yd0 = ops._slice0_free(yd_g)
    p0 = ops.pg.adjoint_at_t0(p, ops.y0_free, yd0)
    p_grid = ops._to_grid(p, p0)
    return torch.clamp(-p_grid / alpha, max=cfg["ub"])


def calibrate_semilinear(ops, cfg, n):
    """Run --calibrate for the semilinear problem.

    Reports ||S'(u)||² at the exact and at a sampled state (the step sizes
    are set from the linearization, see problems.py), compares the PD-FEM
    loop with the reduced-gradient reference on sampled instances and on the
    manufactured one, and reports how the three surrogate input channels seen
    by the iteration sit inside the GRF training family.
    """
    problem = "semilinear"
    gs, gt = cfg["grid_size"], cfg["mT"] + 1
    w = quad_weight(problem, gs, gt)
    dev = ops.device
    alpha, tau = cfg["alpha"], cfg["pd_tau"]
    ua, ub = cfg["ua"], cfg["ub"]
    print(f"\n  [{problem}] calibration ({n} instances, seed 999)")

    ex = semilinear_exact_grids(gs, gt, cfg=cfg)
    ex_t = {k: torch.tensor(v[None], device=dev) for k, v in ex.items()}

    meas = ops.estimate_S_norm_sq(ex_t["y"])
    sig_en, sig_cl = pd_sigma(problem, "enlarged"), pd_sigma(problem, "classic")
    print(f"  ||S'(u*)||²: measured {meas:.4e}  (configured "
          f"{cfg['S_norm_sq']:.4e})")
    print(f"  tau = {tau:g}  sigma_enlarged = {sig_en:.4f}  "
          f"sigma_classic = {sig_cl:.4f}")

    np.random.seed(999)
    torch.manual_seed(999)
    yd_np, f_np = sample_instance_fields(problem, n, cfg)
    yd_g = torch.from_numpy(yd_np).to(dev)
    f_g = torch.from_numpy(f_np).to(dev)
    u_pg, y_pg, _, kkt = ops.sol.reduced_pg_solve(
        ops._to_free(f_g), ops._to_free(yd_g), n_iter=cfg["n_iter_ref"])
    zero0 = torch.zeros(n, ops.n_free, dtype=torch.float64, device=dev)
    u_ref = ops._to_grid(u_pg, zero0)
    y_ref = ops._to_grid(y_pg, zero0)
    u_ref[..., 0] = ops.stationary_control(y_ref, yd_g)[..., 0]
    print(f"  sampled instances: |u| at bounds "
          f"{float(((u_ref <= ua + 1e-9) | (u_ref >= ub - 1e-9)).double().mean()):.3f}"
          f" of the domain")
    print(f"  ||S'(u)||² at a sampled state: "
          f"{ops.estimate_S_norm_sq(y_ref[:1]):.4e}")

    state_pool, dual_pool, lin_pool = _StatPool(w), _StatPool(w), _StatPool(w)

    def state_op(v):
        state_pool.add(v)
        return ops.state(v)

    def adjoint_op(y, p):
        lin_pool.add(y)
        dual_pool.add(p)
        return ops.adjoint(y, p)

    def _rel(u, ref):
        e = (u - ref).reshape(u.shape[0], -1).norm(dim=1)
        r = ref.reshape(ref.shape[0], -1).norm(dim=1)
        return (e / r).cpu().numpy()

    for rule, sigma, pools in (("enlarged", sig_en, True),
                               ("classic", sig_cl, False)):
        pd = PrimalDualNonlinear(
            state_op if pools else ops.state,
            adjoint_op if pools else ops.adjoint,
            alpha, tau, sigma, ua=ua, ub=ub, rho=PD_PARAMS["rho"],
            quad_weight=w)
        t0 = time.perf_counter()
        u, p, y, iters, conv = pd.solve(
            f_g, yd_g, max_iter=PD_PARAMS["max_iter"],
            tol=PD_PARAMS["tol"], min_iter=PD_PARAMS["min_iter"])
        rel = _rel(u, u_ref)
        print(f"  PD-FEM ({rule:8s}): iters {iters.float().mean():6.1f} ± "
              f"{iters.float().std():5.1f}  (converged {int(conv.sum())}/{n}, "
              f"{time.perf_counter()-t0:.1f}s)   "
              f"rel(u) vs reference {rel.mean():.2e} ± {rel.std():.2e}")
        if pools:
            J_pd = ops.sol.objective(ops._to_free(u), ops._to_free(y),
                                     ops._to_free(yd_g))
            J_ref = ops.sol.objective(u_pg, y_pg, ops._to_free(yd_g))
            print(f"    J(PD-FEM) {float(J_pd.mean()):.6e} vs "
                  f"J(reference) {float(J_ref.mean()):.6e}")

    pd = PrimalDualNonlinear(state_op, adjoint_op, alpha, tau, sig_en,
                             ua=ua, ub=ub, rho=PD_PARAMS["rho"], quad_weight=w)
    u_ex, _, y_ex, it_ex, _ = pd.solve(
        ex_t["f"], ex_t["yd"], ez=ex_t["ez"], max_iter=PD_PARAMS["max_iter"],
        tol=PD_PARAMS["tol"], min_iter=PD_PARAMS["min_iter"])
    rel_ex = _rel(u_ex, ex_t["u"])[0]
    J_ex = float(ops.sol.objective(ops._to_free(u_ex), ops._to_free(y_ex),
                                   ops._to_free(ex_t["yd"]),
                                   ops._to_free(ex_t["ez"])))
    J_an = float(ops.sol.objective(ops._to_free(ex_t["u"]),
                                   ops.sol.state_solve(ops._to_free(
                                       ex_t["u"] + ex_t["f"])),
                                   ops._to_free(ex_t["yd"]),
                                   ops._to_free(ex_t["ez"])))
    print(f"  PD-FEM on the manufactured instance: {int(it_ex[0])} iters, "
          f"rel(u) vs analytic {rel_ex:.3e}")
    print(f"    J(PD-FEM) {J_ex:.6e}   J(y*, u*) {J_an:.6e}")

    np.random.seed(998)
    n_cov = 256
    tr = {}
    for role in ROLES:
        for key, gkey, masked in role_channels(problem, role):
            mask = semilinear_state_mask(gs, gt, cfg) if masked else None
            tr[gkey] = _StatPool(w)
            tr[gkey].add(torch.from_numpy(sample_grf_inputs(
                problem, n_cov, cfg, role, grf_key=gkey, mask=mask)))

    for gkey, pool, name in (("state", state_pool, "state v = u+f"),
                             ("adjoint_state", lin_pool, "adjoint y"),
                             ("adjoint", dual_pool, "adjoint p")):
        print(f"  {name:14s} train: {tr[gkey].line()}")
        print(f"                 iters: {pool.line()}")
        print(f"                 train: {tr[gkey].shape_line()}")
        print(f"                 iters: {pool.shape_line()}")

    v_ex = ex_t["u"] + ex_t["f"]
    y_star = ex_t["y"]
    p_ex = y_star - ex_t["yd"]
    for name, field, gkey in (("u*+f", v_ex, "state"), ("y*", y_star,
                                                        "adjoint_state"),
                              ("p*", p_ex, "adjoint")):
        nr = float((w ** 0.5) * field.reshape(1, -1).norm())
        print(f"  exact {name:6s}: range [{field.min():+8.3f}, "
              f"{field.max():+8.3f}]  ||.|| = {nr:.3f}  "
              f"-> train-norm percentile "
              f"{_pct(tr[gkey].all_norms(), nr):5.1f}%")


def calibrate(problem, ops, mg, cfg, n):
    if problem == "semilinear":
        return calibrate_semilinear(ops, cfg, n)
    gs = cfg["grid_size"]
    w = quad_weight(problem, gs, gs)
    dev = ops.device
    alpha, tau = cfg["alpha"], cfg["pd_tau"]
    print(f"\n  [{problem}] calibration ({n} instances, seed 999)")

    measured = ops.estimate_S_norm_sq()
    sig_en, sig_cl = pd_sigma(problem, "enlarged"), pd_sigma(problem, "classic")
    print(f"  ||S||²: measured {measured:.4e}  (configured "
          f"{cfg['S_norm_sq']:.4e})")
    print(f"  tau = {tau:g}  sigma_enlarged = {sig_en:.4f}  "
          f"sigma_classic = {sig_cl:.4f}")

    np.random.seed(999)
    torch.manual_seed(999)
    yd_np, f_np = sample_instance_fields(problem, n, cfg)
    yd_g = torch.from_numpy(yd_np).to(dev)
    f_g = torch.from_numpy(f_np).to(dev)
    u_ref = _reference_controls(problem, ops, mg, yd_g, f_g, cfg)

    state_pool, dual_pool = _StatPool(w), _StatPool(w)
    if problem == "elliptic":
        state_exact, ua = ops.state, cfg["ua"]
    else:
        state_exact, ua = ops.state_affine, None

    def state_op(v):
        state_pool.add(v)
        return state_exact(v)

    def adjoint_op(p):
        dual_pool.add(p)
        return ops.adjoint(p)

    def _rel(u, ref):
        e = (u - ref).reshape(n, -1).norm(dim=1)
        r = ref.reshape(n, -1).norm(dim=1)
        return (e / r).cpu().numpy()

    for rule, sigma, pools in (("enlarged", sig_en, True),
                               ("classic", sig_cl, False)):
        pd = PrimalDual(state_op if pools else state_exact,
                        adjoint_op if pools else ops.adjoint,
                        alpha, tau, sigma, ua=ua, ub=cfg["ub"],
                        rho=PD_PARAMS["rho"], quad_weight=w)
        t0 = time.perf_counter()
        u, p, _, iters, conv = pd.solve(
            f_g, yd_g, max_iter=PD_PARAMS["max_iter"],
            tol=PD_PARAMS["tol"], min_iter=PD_PARAMS["min_iter"])
        rel = _rel(u, u_ref)
        print(f"  PD-FEM ({rule:8s}): iters {iters.float().mean():6.1f} ± "
              f"{iters.float().std():5.1f}  (converged {int(conv.sum())}/{n}, "
              f"{time.perf_counter()-t0:.1f}s)   "
              f"rel(u) vs reference {rel.mean():.2e} ± {rel.std():.2e}")

    np.random.seed(998)
    n_cov = 512
    tr = {}
    for role in ROLES:
        tr[role] = _StatPool(w)
        tr[role].add(torch.from_numpy(
            sample_grf_inputs(problem, n_cov, cfg, role)))

    for role, pool in (("state", state_pool), ("adjoint", dual_pool)):
        print(f"  {role} inputs   train: {tr[role].line()}")
        print(f"                 iters: {pool.line()}")
        print(f"                 train: {tr[role].shape_line()}")
        print(f"                 iters: {pool.shape_line()}")

    if problem == "elliptic":
        ex = elliptic_exact_grids(gs)
    else:
        ex = parabolic_exact_grids(gs, gs)
    u_ex = torch.from_numpy(ex["u"][None]).to(dev)
    f_ex = torch.from_numpy(ex["f"][None]).to(dev)
    yd_ex = torch.from_numpy(ex["yd"][None]).to(dev)
    v_ex = u_ex + f_ex
    p_ex = state_exact(v_ex) - yd_ex
    for name, field, role in (("u*+f*", v_ex, "state"),
                              ("p*", p_ex, "adjoint")):
        nr = float((w ** 0.5) * field.reshape(1, -1).norm())
        print(f"  exact {name:6s}: range [{field.min():+8.3f}, "
              f"{field.max():+8.3f}]  ||.|| = {nr:.3f}  "
              f"-> train-norm percentile "
              f"{_pct(tr[role].all_norms(), nr):5.1f}%")


def build_ops(problem, mg, cfg):
    return {"elliptic": EllipticOps, "parabolic": ParabolicOps,
            "semilinear": SemilinearOps}[problem](mg, cfg)


def run_problem(problem, roles, splits, calibrate_only, cal_n):
    cfg = CFGS[problem]
    print(f"\n[{problem}] building FEM hierarchy (refine={cfg['refine']})...")
    t0 = time.perf_counter()
    mg = build_mg(problem)
    ops = build_ops(problem, mg, cfg)
    print(f"  n_free={ops.n_free}, {time.perf_counter()-t0:.1f}s")

    if calibrate_only:
        calibrate(problem, ops, mg, cfg, cal_n)
        return

    _os.makedirs(DATA_DIR, exist_ok=True)
    for role in roles:
        if role == "instances" and problem in LINEAR_PROBLEMS:
            print(f"  [instances] skipped for {problem}: uses the iuzawa_net "
                  f"instance datasets")
            continue
        for mode, n in splits[problem].items():
            if role == "instances" and mode != "test":
                continue           # instances are for evaluation only
            seed = split_seed(role, mode)
            print(f"  [{role}/{mode}] {n} samples (seed={seed})")
            t0 = time.perf_counter()
            if role == "instances":
                data = gen_instance_split(problem, ops, n, seed, cfg)
                path = _os.path.join(DATA_DIR, f"{problem}_{mode}.npz")
            else:
                data = gen_role_split(problem, role, ops, n, seed, cfg)
                path = _os.path.join(DATA_DIR,
                                     f"{problem}_{role}_{mode}.npz")
            np.savez(path, **data)
            mb = _os.path.getsize(path) / (1024 * 1024)
            print(f"  Saved: {path} ({mb:.1f} MB, "
                  f"{time.perf_counter()-t0:.0f}s)")


def main():
    parser = argparse.ArgumentParser(
        description="Generate FNO surrogate training pairs for PDOL")
    parser.add_argument("--problem",
                        choices=["elliptic", "parabolic", "semilinear",
                                 "both", "all"],
                        default="both",
                        help="'both' = the two linear benchmarks (default), "
                             "'all' adds the semilinear one")
    parser.add_argument("--role",
                        choices=["state", "adjoint", "instances", "both"],
                        default="both",
                        help="'instances' generates the evaluation instances "
                             "of the semilinear benchmark (the linear ones "
                             "use the iuzawa_net datasets)")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--calibrate", action="store_true",
                        help="Measure ||S||², validate PD-FEM against the "
                             "reference solver and report training-input "
                             "coverage; save nothing")
    parser.add_argument("--calibrate-n", type=int, default=128)
    parser.add_argument("--n-train", type=int, default=None)
    parser.add_argument("--n-val", type=int, default=None)
    parser.add_argument("--n-test", type=int, default=None)
    args = parser.parse_args()

    problems = {"both": ["elliptic", "parabolic"],
                "all": ["elliptic", "parabolic", "semilinear"],
                }.get(args.problem, [args.problem])
    roles = list(ROLES) if args.role == "both" else [args.role]

    if args.smoke:
        splits = {p: {"train": 256, "val": 64, "test": 64} for p in problems}
        print("=== PDOL DATA GEN — SMOKE ===")
    else:
        splits = {}
        for p in problems:
            splits[p] = {k: v for k, v in [
                ("train", SPLITS[p]["train"] if args.n_train is None
                          else args.n_train),
                ("val",   SPLITS[p]["val"] if args.n_val is None
                          else args.n_val),
                ("test",  SPLITS[p]["test"] if args.n_test is None
                          else args.n_test),
            ] if v > 0}
        print(f"=== PDOL DATA GEN ===\n  {splits}")

    cal_n = args.calibrate_n if not args.smoke else 32
    for problem in problems:
        run_problem(problem, roles, splits, args.calibrate, cal_n)

    print("\nDone.")


if __name__ == "__main__":
    main()
