#!/usr/bin/env python3
"""Evaluate the PDOL method.

For each problem with both surrogate checkpoints present this reports
eps_rel / eps_abs (quadrature-weighted discrete L²):

  1. Surrogate operator accuracy on the held-out pair test splits
     (state v -> S v and adjoint w -> S* w, mean ± sd; for the semilinear
     problem the nonlinear v -> S(v) and the two-argument (y, w) ->
     A(y, w)).
  2. The primal-dual method with operator learning (PD-OL) on the
     instance test split (yd, f, reference optimal control): iteration
     counts to the relative-movement tolerance and the control error
     against the reference solver, batched over all instances. The linear
     problems use the iuzawa_net instances, the semilinear one the instances
     written by generate_data.py --role instances.
  3. The manufactured exact-solution instance: PD-OL at the training
     resolution against the analytic control and the discrete reference
     (isolating surrogate error from discretization error), PD-FEM (the
     same loop with exact solvers) under the enlarged and classical
     step-size rules, and PD-OL at double resolution
     (zero-shot super-resolution: 129² elliptic, 65³ parabolic and
     semilinear). For the semilinear problem the objective values of all
     four controls are reported as well.

Prints a LaTeX table body at the end.

Usage:
    python dl_experiments/sec3_constrained/pdol/eval_exact.py
    python dl_experiments/sec3_constrained/pdol/eval_exact.py \
        --problem elliptic --smoke
    python dl_experiments/sec3_constrained/pdol/eval_exact.py \
        --problem semilinear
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

from pdol import PrimalDual, PrimalDualNonlinear
from sec3_constrained.iuzawa_net.eval_exact import (
    elliptic_discrete_reference, parabolic_discrete_reference,
)
from sec3_constrained.pdol.problems import (
    CFGS, CKPT_DIR, DATA_DIR, INSTANCE_DATA_DIR, LINEAR_PROBLEMS, PD_PARAMS,
    EllipticOps, ParabolicOps, SemilinearOps, build_mg, build_mg_refined,
    build_model, ckpt_path, elliptic_exact_grids, parabolic_exact_grids,
    semilinear_exact_grids, hom_channel, hom_scale, input_keys, pd_sigma,
    quad_weight,
)

FWD_CHUNK = {"elliptic": 512, "parabolic": 32, "semilinear": 32}


def rel_abs_batch(pred, ref, problem):
    """Vectorized relative/absolute discrete-L² error over a (B, ...) batch."""
    gs = pred.shape[1]
    gt = pred.shape[-1] if pred.ndim == 4 else None
    w = quad_weight(problem, gs, gt)
    e = np.sqrt(w) * np.linalg.norm(
        (pred - ref).reshape(pred.shape[0], -1), axis=1)
    r = np.sqrt(w) * np.linalg.norm(ref.reshape(ref.shape[0], -1), axis=1)
    return e / np.maximum(r, 1e-30), e


def rel_abs_err(pred, ref, problem):
    """Return the relative/absolute error of a single grid field."""
    rel, ab = rel_abs_batch(pred[None], ref[None], problem)
    return float(rel[0]), float(ab[0])


def surrogate_op(model, chunk, add=None, hom=None):
    """Chunked channels-last FNO forward as a batched grid callable.

    Takes one grid tensor per input channel (two for the semilinear
    adjoint A(y, p)) and stacks them along the trailing axis. ``hom`` is
    the index of a channel the operator is 1-homogeneous in (see
    problems.hom_channel): it is normalized to unit rms before the forward
    pass and the output multiplied back, as in training.
    """
    @torch.no_grad()
    def op(*args):
        args = list(args)
        s = None
        if hom is not None:
            s = hom_scale(args[hom])
            args[hom] = args[hom] / s
        x = torch.stack(args, dim=-1)
        outs = []
        for i0 in range(0, x.shape[0], chunk):
            outs.append(model(x[i0:i0 + chunk]).squeeze(-1))
        out = torch.cat(outs) if len(outs) > 1 else outs[0]
        if s is not None:
            out = out * s
        return out + add if add is not None else out
    return op


def load_models(problem, device):
    models = {}
    for role in ("state", "adjoint"):
        path = ckpt_path(problem, role)
        if not _os.path.exists(path):
            print(f"\n[{problem}] no checkpoint at {path} — skipping")
            return None
        model = build_model(problem, device, role)
        model.load_state_dict(torch.load(path, weights_only=True,
                                         map_location=device))
        model.eval()
        models[role] = model
    return models


def pd_ol_solver(problem, models, e32=None, gs=None, gt=None):
    """Primal-dual iteration running on the surrogates (float32 grids)."""
    cfg = CFGS[problem]
    chunk = FWD_CHUNK[problem]
    state_op = surrogate_op(models["state"], chunk, add=e32,
                            hom=hom_channel(problem, "state"))
    adjoint_op = surrogate_op(models["adjoint"], chunk,
                              hom=hom_channel(problem, "adjoint"))
    gs = gs or cfg["grid_size"]
    cls = PrimalDual if problem in LINEAR_PROBLEMS else PrimalDualNonlinear
    return cls(
        state_op, adjoint_op, cfg["alpha"], cfg["pd_tau"], pd_sigma(problem),
        ua=cfg.get("ua"), ub=cfg["ub"], rho=PD_PARAMS["rho"],
        quad_weight=quad_weight(problem, gs, gt or gs))


def parabolic_e_grid(extra_refine=0, gs=None, mT=None, device="cpu"):
    """Return the fixed initial-state evolution e as a float32 grid."""
    cfg = CFGS["parabolic"]
    mg = build_mg("parabolic") if extra_refine == 0 \
        else build_mg_refined("parabolic", extra_refine)
    ops = ParabolicOps(mg, cfg, gs=gs, mT=mT)
    return ops.e_grid.to(device=device, dtype=torch.float32), ops


@torch.no_grad()
def eval_surrogates(problem, models, device, n_max):
    """Operator accuracy on the held-out pair test splits."""
    out = {}
    for role in ("state", "adjoint"):
        path = _os.path.join(DATA_DIR, f"{problem}_{role}_test.npz")
        if not _os.path.exists(path):
            print(f"  (no pair test set at {path} — skipping {role} accuracy)")
            continue
        d = np.load(path)
        k_out = "y" if role == "state" else "q"
        x = [d[k] for k in input_keys(problem, role)]
        y = d[k_out]
        if n_max is not None:
            x, y = [v[:n_max] for v in x], y[:n_max]
        op = surrogate_op(models[role], FWD_CHUNK[problem],
                          hom=hom_channel(problem, role))
        pred = op(*[torch.tensor(v, device=device) for v in x]).cpu().numpy()
        rel, ab = rel_abs_batch(pred, y, problem)
        out[role] = (rel.mean(), rel.std(), ab.mean(), ab.std())
        print(f"  surrogate {role:7s}: eps_rel {rel.mean():.3e} ± "
              f"{rel.std():.3e}   eps_abs {ab.mean():.3e} ± {ab.std():.3e}")
    return out


def eval_pd_on_instances(problem, models, device, n_max):
    """Batched PD-OL on the instance test split.

    The linear problems use the iuzawa_net instance datasets; the
    semilinear one has its own (generate_data.py --role instances), whose
    reference controls come from the reduced projected-gradient solver.
    Sampled instances carry no linear objective term (e_z = 0).
    """
    if problem in LINEAR_PROBLEMS:
        path = _os.path.join(INSTANCE_DATA_DIR, f"{problem}_test.npz")
        hint = "run the C10 generate_data.py to create it"
    else:
        path = _os.path.join(DATA_DIR, f"{problem}_test.npz")
        hint = (f"run generate_data.py --problem {problem} --role instances "
                f"to create it")
    if not _os.path.exists(path):
        print(f"  (no instance test set at {path} — {hint}; skipping)")
        return None
    d = np.load(path)
    yd, f, u_ref = d["yd"], d["f"], d["u"]
    if n_max is not None:
        yd, f, u_ref = yd[:n_max], f[:n_max], u_ref[:n_max]
    B = yd.shape[0]

    e32 = None
    if problem == "parabolic":
        e32, _ = parabolic_e_grid(device=device)
    pd = pd_ol_solver(problem, models, e32=e32)

    f_t = torch.tensor(f, device=device)
    yd_t = torch.tensor(yd, device=device)
    t0 = time.perf_counter()
    u, p, y, iters, conv = pd.solve(
        f_t, yd_t, max_iter=PD_PARAMS["max_iter"], tol=PD_PARAMS["tol"],
        min_iter=PD_PARAMS["min_iter"])
    dt = time.perf_counter() - t0

    rel, ab = rel_abs_batch(u.cpu().numpy(), u_ref, problem)
    it = iters.float()
    print(f"  PD-OL on {B} instances: iters {it.mean():6.1f} ± "
          f"{it.std():5.1f} (converged {int(conv.sum())}/{B}), "
          f"{dt:.1f}s total ({1e3 * dt / B:.1f} ms/instance)")
    print(f"    control vs reference: eps_rel {rel.mean():.3e} ± "
          f"{rel.std():.3e}   eps_abs {ab.mean():.3e} ± {ab.std():.3e}")
    return (it.mean().item(), it.std().item(),
            rel.mean(), rel.std(), ab.mean(), ab.std())


def semilinear_discrete_reference(cache=True):
    """Reference solve of the manufactured semilinear instance at 33³.

    Projected gradient on the reduced problem with the exact discrete
    solvers, used to separate the surrogate error from the discretization
    error. Cached in DATA_DIR.
    """
    path = _os.path.join(DATA_DIR, "semilinear_exact_reference.npz")
    if cache and _os.path.exists(path):
        return np.load(path)["u"]
    cfg = CFGS["semilinear"]
    gs, gt = cfg["grid_size"], cfg["mT"] + 1
    ops = SemilinearOps(build_mg("semilinear"), cfg)
    ex = semilinear_exact_grids(gs, gt, cfg=cfg)
    dev = ops.device
    t = {k: torch.tensor(v[None], dtype=torch.float64, device=dev)
         for k, v in ex.items()}
    u, y, _, kkt = ops.sol.reduced_pg_solve(
        ops._to_free(t["f"]), ops._to_free(t["yd"]), ops._to_free(t["ez"]),
        n_iter=cfg["n_iter_ref"], verbose=False)
    zero0 = torch.zeros(1, ops.n_free, dtype=torch.float64, device=dev)
    u_g = ops.merge_free(
        ops.stationary_control(ops._to_grid(y, zero0), t["yd"], t["ez"]), u)
    u_np = u_g[0].cpu().numpy()
    if cache:
        _os.makedirs(DATA_DIR, exist_ok=True)
        np.savez(path, u=u_np, kkt=kkt)
    return u_np


def eval_exact_instance_semilinear(models, device):
    """PD-OL, PD-FEM and zero-shot 2× on the manufactured semilinear instance."""
    cfg = CFGS["semilinear"]
    gs, mT = cfg["grid_size"], cfg["mT"]
    problem = "semilinear"
    ex = semilinear_exact_grids(gs, mT + 1, cfg=cfg)
    u_disc = semilinear_discrete_reference()

    def _t(a, dtype=torch.float32):
        return torch.tensor(a[None], dtype=dtype, device=device)

    pd = pd_ol_solver(problem, models)
    u, _, _, iters, _ = pd.solve(_t(ex["f"]), _t(ex["yd"]), ez=_t(ex["ez"]),
                                 max_iter=PD_PARAMS["max_iter"],
                                 tol=PD_PARAMS["tol"])
    u_np = u[0].cpu().numpy()
    rel_an, _ = rel_abs_err(u_np, ex["u"], problem)
    rel_disc, _ = rel_abs_err(u_np, u_disc, problem)
    rel_ctx, _ = rel_abs_err(u_disc, ex["u"], problem)
    print(f"  exact instance @ {gs}: PD-OL rel vs analytic {rel_an:.3e} "
          f"({int(iters[0])} iters), vs discrete ref {rel_disc:.3e} "
          f"(discretization error of ref: {rel_ctx:.3e})")

    ops = SemilinearOps(build_mg(problem), cfg)
    f64 = torch.tensor(ex["f"][None], dtype=torch.float64, device=ops.device)
    yd64 = torch.tensor(ex["yd"][None], dtype=torch.float64, device=ops.device)
    ez64 = torch.tensor(ex["ez"][None], dtype=torch.float64, device=ops.device)
    fem_iters, u_fem_en = {}, None
    for rule in ("enlarged", "classic"):
        pd_fem = PrimalDualNonlinear(
            ops.state, ops.adjoint, cfg["alpha"], cfg["pd_tau"],
            pd_sigma(problem, rule), ua=cfg["ua"], ub=cfg["ub"],
            rho=PD_PARAMS["rho"], quad_weight=quad_weight(problem, gs, mT + 1))
        u_fem, _, y_fem, it_fem, _ = pd_fem.solve(
            f64, yd64, ez=ez64, max_iter=PD_PARAMS["max_iter"],
            tol=PD_PARAMS["tol"])
        rel_fem, _ = rel_abs_err(u_fem[0].cpu().numpy(), ex["u"], problem)
        fem_iters[rule] = int(it_fem[0])
        if rule == "enlarged":
            u_fem_en, rel_fem_en = u_fem, rel_fem
        print(f"  PD-FEM ({rule:8s}) @ {gs}: {int(it_fem[0])} iters, "
              f"rel vs analytic {rel_fem:.3e}")

    J = {}
    for name, uu in (("PD-OL", torch.tensor(u_np[None], dtype=torch.float64,
                                            device=ops.device)),
                     ("PD-FEM", u_fem_en), ("discrete ref", torch.tensor(
                         u_disc[None], dtype=torch.float64,
                         device=ops.device)),
                     ("analytic", torch.tensor(ex["u"][None],
                                               dtype=torch.float64,
                                               device=ops.device))):
        yy = ops.sol.state_solve(ops._to_free(uu + f64))
        J[name] = float(ops.sol.objective(ops._to_free(uu), yy,
                                          ops._to_free(yd64),
                                          ops._to_free(ez64)))
    print("  objective J: " + "   ".join(f"{k} {v:.6e}" for k, v in J.items()))

    gs2, mT2 = 2 * gs - 1, 2 * mT
    ex2 = semilinear_exact_grids(gs2, mT2 + 1, cfg=cfg)
    pd2 = pd_ol_solver(problem, models, gs=gs2, gt=mT2 + 1)
    u2, _, _, iters2, _ = pd2.solve(_t(ex2["f"]), _t(ex2["yd"]),
                                    ez=_t(ex2["ez"]),
                                    max_iter=PD_PARAMS["max_iter"],
                                    tol=PD_PARAMS["tol"])
    rel_an2, _ = rel_abs_err(u2[0].cpu().numpy(), ex2["u"], problem)
    print(f"  exact instance @ {gs2} (zero-shot): PD-OL rel vs analytic "
          f"{rel_an2:.3e} ({int(iters2[0])} iters)")

    return {"rel_an": rel_an, "rel_disc": rel_disc, "rel_ctx": rel_ctx,
            "rel_an2": rel_an2, "iters": int(iters[0]),
            "fem_iters": fem_iters, "J": J}


def eval_exact_instance(problem, models, device):
    """PD-OL and PD-FEM on the manufactured exact instance; zero-shot 2×."""
    if problem == "semilinear":
        return eval_exact_instance_semilinear(models, device)
    cfg = CFGS[problem]
    gs = cfg["grid_size"]

    if problem == "elliptic":
        ex = elliptic_exact_grids(gs)
        ex2 = elliptic_exact_grids(2 * gs - 1)
        u_disc = elliptic_discrete_reference()
        e32 = e32_2x = None
        ops = EllipticOps(build_mg(problem), cfg)
    else:
        ex = parabolic_exact_grids(gs, gs)
        ex2 = parabolic_exact_grids(2 * gs - 1, 2 * gs - 1)
        u_disc = parabolic_discrete_reference()
        e32, ops = parabolic_e_grid(device=device)
        e32_2x, _ = parabolic_e_grid(extra_refine=1, gs=2 * gs - 1,
                                     mT=2 * cfg["mT"], device=device)

    def _t(a):
        return torch.tensor(a[None], dtype=torch.float32, device=device)

    pd = pd_ol_solver(problem, models, e32=e32)
    u, _, _, iters, _ = pd.solve(_t(ex["f"]), _t(ex["yd"]),
                                 max_iter=PD_PARAMS["max_iter"],
                                 tol=PD_PARAMS["tol"])
    u_np = u[0].cpu().numpy()
    rel_an, _ = rel_abs_err(u_np, ex["u"], problem)
    rel_disc, _ = rel_abs_err(u_np, u_disc, problem)
    rel_ctx, _ = rel_abs_err(u_disc, ex["u"], problem)
    print(f"  exact instance @ {gs}: PD-OL rel vs analytic {rel_an:.3e} "
          f"({int(iters[0])} iters), vs discrete ref {rel_disc:.3e} "
          f"(discretization error of ref: {rel_ctx:.3e})")

    state_exact = ops.state if problem == "elliptic" else ops.state_affine
    f64 = torch.tensor(ex["f"][None], dtype=torch.float64, device=ops.device)
    yd64 = torch.tensor(ex["yd"][None], dtype=torch.float64, device=ops.device)
    fem_iters = {}
    for rule in ("enlarged", "classic"):
        pd_fem = PrimalDual(state_exact, ops.adjoint, cfg["alpha"],
                            cfg["pd_tau"], pd_sigma(problem, rule),
                            ua=cfg.get("ua"), ub=cfg["ub"],
                            rho=PD_PARAMS["rho"],
                            quad_weight=quad_weight(problem, gs, gs))
        u_fem, _, _, it_fem, _ = pd_fem.solve(
            f64, yd64, max_iter=PD_PARAMS["max_iter"], tol=PD_PARAMS["tol"])
        rel_fem, _ = rel_abs_err(u_fem[0].cpu().numpy(), ex["u"], problem)
        fem_iters[rule] = int(it_fem[0])
        print(f"  PD-FEM ({rule:8s}) @ {gs}: {int(it_fem[0])} iters, "
              f"rel vs analytic {rel_fem:.3e}")

    gs2 = 2 * gs - 1
    pd2 = pd_ol_solver(problem, models, e32=e32_2x, gs=gs2, gt=gs2)
    u2, _, _, iters2, _ = pd2.solve(_t(ex2["f"]), _t(ex2["yd"]),
                                    max_iter=PD_PARAMS["max_iter"],
                                    tol=PD_PARAMS["tol"])
    rel_an2, _ = rel_abs_err(u2[0].cpu().numpy(), ex2["u"], problem)
    print(f"  exact instance @ {gs2} (zero-shot): PD-OL rel vs analytic "
          f"{rel_an2:.3e} ({int(iters2[0])} iters)")

    return {"rel_an": rel_an, "rel_disc": rel_disc, "rel_ctx": rel_ctx,
            "rel_an2": rel_an2, "iters": int(iters[0]),
            "fem_iters": fem_iters}


def evaluate_problem(problem, device, n_max):
    print(f"\n[{problem}] PD-OL (tau={CFGS[problem]['pd_tau']:g}, "
          f"sigma={pd_sigma(problem):.4f}, rule={PD_PARAMS['sigma_rule']})")
    models = load_models(problem, device)
    if models is None:
        return None
    row = {"problem": problem}
    row["surr"] = eval_surrogates(problem, models, device, n_max)
    row["pd_test"] = eval_pd_on_instances(problem, models, device, n_max)
    row["exact"] = eval_exact_instance(problem, models, device)
    return row


def print_latex(rows):
    print("\n% ---- C11 PDOL: Section-3 benchmarks (LaTeX body) ----")
    print(r"% problem & surr. $S$ & surr. $S^*$ & PD iters "
          r"& test $\varepsilon_{\mathrm{rel}}(u)$ "
          r"& exact$_{\mathrm{rel}}$ (native) & exact$_{\mathrm{rel}}$ "
          r"(2$\times$) \\")
    for r in rows:
        s = r["surr"].get("state")
        a = r["surr"].get("adjoint")
        s_str = f"${s[0]:.2e}$" if s else "---"
        a_str = f"${a[0]:.2e}$" if a else "---"
        t = r["pd_test"]
        t_str = (f"${t[0]:.0f} \\pm {t[1]:.0f}$ & "
                 f"${t[2]:.2e} \\pm {t[3]:.2e}$" if t else "--- & ---")
        e = r["exact"]
        print(f"\\texttt{{{r['problem']}}} & {s_str} & {a_str} & {t_str} & "
              f"${e['rel_an']:.2e}$ & ${e['rel_an2']:.2e}$ \\\\")


def main():
    parser = argparse.ArgumentParser(description="Evaluate PDOL")
    parser.add_argument("--problem",
                        choices=["elliptic", "parabolic", "semilinear",
                                 "both", "all"],
                        default="both",
                        help="'both' = the two linear benchmarks, 'all' adds "
                             "the semilinear one")
    parser.add_argument("--smoke", action="store_true",
                        help="cap the test sets at 128 samples")
    parser.add_argument("--n-test", type=int, default=None)
    parser.add_argument("--device",
                        default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    n_max = args.n_test or (128 if args.smoke else None)
    dev = torch.device(args.device)

    print("=" * 60)
    print("PDOL evaluation")
    print("=" * 60)

    problems = {"both": ["elliptic", "parabolic"],
                "all": ["elliptic", "parabolic", "semilinear"],
                }.get(args.problem, [args.problem])

    rows = []
    for problem in problems:
        row = evaluate_problem(problem, dev, n_max)
        if row is not None:
            rows.append(row)

    if rows:
        print_latex(rows)
    print("\nDone.")


if __name__ == "__main__":
    main()
