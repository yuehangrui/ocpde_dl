#!/usr/bin/env python3
"""RB-DINO training for the semilinear problem with 49-source control.

Learns the solution map G: (f_fem, z) → y_fem for:
    -Δy + y³ = f + Σ z_i · source_i(x)

Architecture (RB_DINO):
    x = [f_fem(961), z(49)] → Ψ^T → ℝ^{r_U} → MLP → ℝ^{r_Y} → Φ → ŷ(961)

Bases:
    Ψ = block_diag(PCA(f), I_49):  (1010, r_U) with r_U = r_f + 49
    Φ = DIS: top eigenvectors of the JVP covariance (961, r_Y) with r_Y = 350

States, JVPs and J_rr use the lumped cubic reaction (K y + L y³ = M(f + zᵀS),
damped Newton / PCG; --reaction consistent: M y³, sparse LU). The states are
recomputed from the generated (f, z); J_rr covers all 4096 training samples
and is checked against central finite differences. One training seed per run
(--seed); --skip-jrr reuses the prepared data. The operator without derivative
information has the same architecture and is trained on the states only
(--lam 0 --name semilinear_nojac).

Loss:
    L(θ) = MSE(ŷ, y) + λ * (1/N) Σ_i ||J_latent(x_i) - J_rr(x_i)||²_F

Usage:
    python dl_experiments/sec2_unconstrained/rb_dino/train.py [--smoke]

Output:
    data_files/semilinear_{Psi,Phi,J_rr_train}.npy
    checkpoints/<name>_seed<seed>.pt
"""

import argparse, os, random, sys, time, json
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))

from fem.mesh import CoarsePartition, Mesh, initial_mesh
from fem.mg import MgTorch
from rb_dino.source_basis import build_source_basis
from rb_dino.model import RB_DINO
from rb_dino.state_jvp import LumpedReactionFEM
from rb_dino.basis import compute_pca_basis
from data_gen._semilinear_ncg import SemilinearFEM

CFG = {
    "discret_level": 5,       # → 961 free DOFs
    "r_f": 100,               # PCA modes for f
    "r_Y": 350,               # DIS output basis rank
    "n_sources": 49,          # Gaussian sources for z
    "n_jac": 4096,            # training samples with J_rr
    "n_basis": 500,           # Samples for basis computation
    "hidden_dim": [600, 600],
    "batch_size": 256,
    "lr": 1e-3,
    "epochs": 2400,
    "lr_decay_epoch": 1500,
    "lr_decay_factor": 0.25,
    "lambda_jac": 1.0,        # Jacobian loss weight
    "mse_warmup_epochs": 0,
    "use_dis_phi": True,      # DIS Phi; False uses PCA of y
    "seed": 42,
    "reaction": "lumped",     # "lumped" (Newton–PCG) or "consistent" (sparse LU)
}

_MODULE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
DATA_DIR = os.path.join(_MODULE_DIR, "data_files")
CKPT_DIR = os.path.join(_MODULE_DIR, "checkpoints")


def paper_mse(y_pred, y_true):
    """(1/B) Σ_i ||y_pred_i - y_true_i||²."""
    return ((y_pred - y_true) ** 2).sum(dim=1).mean()


def compute_input_basis(f_fem, z, r_f=100):
    """Block-diagonal input basis: Psi = [PCA(f), 0; 0, I_49].

    Parameters
    ----------
    f_fem : (N, n_free) float32
    z : (N, 49) float32
    r_f : int — PCA modes for f

    Returns
    -------
    Psi : (n_free + 49, r_f + 49) float64
    var_f : float — variance explained by r_f PCA modes of f
    """
    n_free = f_fem.shape[1]
    D_in = n_free + 49
    r_U = r_f + 49

    f_np = f_fem.astype(np.float64)
    _, S, Vt = np.linalg.svd(f_np - f_np.mean(0), full_matrices=False)
    r_actual = min(r_f, Vt.shape[0], Vt.shape[1])
    Psi_f = Vt[:r_actual, :].T  # (n_free, r_f)
    var_f = float((S[:r_actual]**2).sum() / max((S**2).sum(), 1e-30))

    r_U = r_actual + 49
    Psi = np.zeros((D_in, r_U), dtype=np.float64)
    Psi[:n_free, :r_actual] = Psi_f
    Psi[n_free:, r_actual:] = np.eye(49)

    print(f"  Input Psi: ({D_in}, {r_U}), f-PCA var_explained={var_f:.4f}")
    return Psi, var_f


def make_solver(mg, reaction, device):
    """Lumped reaction (Newton–PCG on `device`) or consistent mass (sparse LU, CPU)."""
    if reaction == "lumped":
        return LumpedReactionFEM(mg, device)
    if reaction == "consistent":
        return SemilinearFEM.from_hierarchy(mg)
    raise ValueError("reaction must be 'lumped' or 'consistent'")


def recompute_states(solver, f_fem, z, source_fem):
    """Solve K y + R(y) = M (f + zᵀ S); return states and relative residuals."""
    states = np.empty((len(f_fem), solver.n_free), dtype=np.float64)
    residuals = np.empty(len(f_fem))
    for index, (f, c) in enumerate(zip(f_fem, z)):
        rhs = solver.mass @ (f.astype(float) + c.astype(float) @ source_fem)
        state = solver.solve_state(rhs)
        states[index] = state
        residuals[index] = (np.linalg.norm(solver.stiffness @ state + solver.reaction_mass @ state ** 3 - rhs)
                            / max(np.linalg.norm(rhs), 1e-12))
    return states, residuals


def _direction_loads(solver, Psi, source_fem):
    """M (Ψ_f + Sᵀ Ψ_z): the weak loads of all r_U reduced input directions."""
    n_free = solver.n_free
    return solver.mass @ (Psi[:n_free] + source_fem.T @ Psi[n_free:])


def compute_output_basis_dis(solver, y_fem, Psi, source_fem, n_basis=500, r_Y=350):
    """Return the DIS output basis Φ.

    Φ holds the top eigenvectors of Σ_s dY_s dY_sᵀ / N with
    dY_s = H(y_s)⁻¹ M (Ψ_f + Sᵀ Ψ_z).

    Returns
    -------
    Phi : (n_free, r_Y) float64
    explained : float — share of the JVP covariance captured by Φ
    """
    directions = _direction_loads(solver, Psi, source_fem)
    N_base = min(n_basis, len(y_fem))
    covariance = np.zeros((solver.n_free, solver.n_free))
    print(f"  Computing DIS JVPs: {N_base} samples × {Psi.shape[1]} Psi-aligned dirs...")
    t0 = time.perf_counter()
    for state in y_fem[:N_base]:
        derivative = solver.solve_linearized(state, directions)
        covariance += derivative @ derivative.T
    eigenvalues, eigenvectors = np.linalg.eigh(covariance / N_base)
    rank = min(r_Y, len(eigenvalues))
    Phi = eigenvectors[:, -rank:][:, ::-1].copy()
    explained = np.maximum(eigenvalues[-rank:], 0).sum() / max(np.maximum(eigenvalues, 0).sum(), 1e-30)
    print(f"  DIS Phi: ({solver.n_free}, {rank}), var_explained={explained:.4f}  "
          f"({time.perf_counter() - t0:.1f}s)")
    return Phi, float(explained)


def precompute_J_rr(solver, y_fem, source_fem, Psi, Phi, n_jac=4096):
    """Return J_rr[i] = Φᵀ H(y_i)⁻¹ M (Ψ_f + Sᵀ Ψ_z), (n_jac, r_Y, r_U) float32."""
    directions = _direction_loads(solver, Psi, source_fem)
    n_jac = min(n_jac, len(y_fem))
    J_rr = np.zeros((n_jac, Phi.shape[1], Psi.shape[1]), dtype=np.float32)
    print(f"  Computing J_rr: {n_jac} samples × {Psi.shape[1]} directions...")
    t0 = time.perf_counter()
    for s, state in enumerate(y_fem[:n_jac]):
        J_rr[s] = Phi.T @ solver.solve_linearized(state, directions)
        if (s + 1) % max(1, n_jac // 10) == 0:
            elapsed = time.perf_counter() - t0
            print(f"    {s+1}/{n_jac}, {(s + 1) / elapsed:.1f} samples/s")
    print(f"  J_rr: shape={J_rr.shape}, mean={J_rr.mean():.4e}, std={J_rr.std():.4e}")
    return J_rr


def check_reduced_jacobians(solver, f_fem, z, source_fem, Psi, Phi, J_rr):
    """Check the first, middle and last J_rr by central finite differences."""
    rng = np.random.default_rng(187323)
    count = len(J_rr)
    checks = []
    n_free = solver.n_free
    for index in [0, count // 2, count - 1]:
        direction = rng.normal(size=Psi.shape[1])
        direction /= np.linalg.norm(direction)
        full_direction = Psi @ direction
        nodal_direction = full_direction[:n_free] + full_direction[n_free:] @ source_fem
        rhs = solver.mass @ (f_fem[index].astype(float) + z[index].astype(float) @ source_fem)
        epsilon = 1e-3
        plus = solver.solve_state(rhs + epsilon * (solver.mass @ nodal_direction))
        minus = solver.solve_state(rhs - epsilon * (solver.mass @ nodal_direction))
        actual = Phi.T @ ((plus - minus) / (2 * epsilon))
        saved = J_rr[index].astype(float) @ direction
        relative = float(np.linalg.norm(actual - saved) / max(np.linalg.norm(actual), 1e-12))
        if relative > 1e-5:
            raise RuntimeError(f"Reduced Jacobian check failed: {relative}")
        checks.append({"index": int(index), "relative_error": relative})
    return checks


def train_model(model, inp_tr, tgt_tr, J_rr_tr, inp_va, tgt_va, cfg, dev):
    """Train RB_DINO with MSE + Jacobian loss; returns (best val rel, best epoch)."""
    N_tr = inp_tr.shape[0]
    bs, epochs = cfg["batch_size"], cfg["epochs"]
    lam = cfg["lambda_jac"]

    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    best_va = float('inf')
    best_ep = 0
    best_state = None

    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        if ep == cfg["lr_decay_epoch"]:
            for g in opt.param_groups:
                g["lr"] *= cfg["lr_decay_factor"]

        model.train()
        perm = torch.randperm(N_tr, device=dev)
        total_mse = torch.zeros((), device=dev)
        total_jac = torch.zeros((), device=dev)

        for idx in perm.split(bs):
            y_pred = model(inp_tr[idx])
            mse = paper_mse(y_pred, tgt_tr[idx])

            # λ = 0 trains on the states only
            jac = (model.reduced_jacobian_loss(inp_tr[idx], J_rr_tr[idx], lambda_jac=lam)
                   if lam != 0 else torch.zeros((), device=dev))
            loss = mse + jac
            if not torch.isfinite(loss):
                raise RuntimeError(f"Nonfinite loss at epoch {ep}")

            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total_mse += mse.detach() * len(idx)
            total_jac += jac.detach() * len(idx)

        if ep % 200 == 0 or ep == 1 or ep == epochs:
            model.eval()
            with torch.no_grad():
                pred_va = torch.cat([model(part) for part in inp_va.split(512)])
                va_rel = (torch.norm(pred_va - tgt_va) / torch.norm(tgt_va)).item()

            if va_rel < best_va:
                best_va, best_ep = va_rel, ep
                best_state = {k: v.clone() for k, v in model.state_dict().items()}

            elapsed = time.perf_counter() - t0
            print(f"  ep {ep:4d} | mse={total_mse.item()/N_tr:.4e} "
                  f"jac={total_jac.item()/N_tr:.4e} | "
                  f"va_rel={va_rel:.4e} | {elapsed:.0f}s", flush=True)

    model.load_state_dict(best_state)
    return best_va, best_ep


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=CFG["seed"])
    parser.add_argument("--reaction", choices=["lumped", "consistent"], default=CFG["reaction"])
    parser.add_argument("--data-dir", default=DATA_DIR)
    parser.add_argument("--ckpt-dir", default=CKPT_DIR)
    parser.add_argument("--lam", type=float, nargs="+", default=None,
                        help="λ_jac value(s) to try (sweep if multiple)")
    parser.add_argument("--skip-jrr", action="store_true",
                        help="Reuse the prepared states, bases and J_rr in --data-dir")
    parser.add_argument("--skip-dis", action="store_true", help="PCA instead of DIS")
    parser.add_argument("--name", default="semilinear_dino",
                        help="checkpoint name: <ckpt-dir>/<name>_seed<seed>.{pt,json}")
    args = parser.parse_args()

    cfg = CFG.copy()
    cfg["seed"], cfg["reaction"] = args.seed, args.reaction
    dev = torch.device(args.device)
    if args.smoke:
        cfg.update({
            "n_jac": 32, "n_basis": 16,
            "epochs": 2, "lr_decay_epoch": 50,
            "r_f": 8, "r_Y": 16,
        })
    if args.skip_dis:
        cfg["use_dis_phi"] = False

    lam_list = args.lam if args.lam is not None else [cfg["lambda_jac"]]
    data_dir = args.data_dir
    os.makedirs(args.ckpt_dir, exist_ok=True)
    ckpt_path = os.path.join(args.ckpt_dir, f"{args.name}_seed{cfg['seed']}.pt")
    if os.path.exists(ckpt_path):
        raise FileExistsError(f"{ckpt_path} exists; choose a fresh --ckpt-dir")

    r_U = cfg["r_f"] + cfg["n_sources"]

    print("=" * 60)
    print("MR-DINO Training: Semilinear OCP (49-source control)")
    print(f"  PDE: -Δy + y³ = f + Σz_i·source_i   (reaction: {cfg['reaction']})")
    print(f"  r_f={cfg['r_f']}, r_Y={cfg['r_Y']}, r_U={r_U}, seed={cfg['seed']}")
    print(f"  λ_jac={cfg['lambda_jac']}, epochs={cfg['epochs']}")
    print("=" * 60)

    print("\n[Stage 1/4] Loading data...")
    splits = {}
    for split in ("train", "val", "test"):
        d = np.load(os.path.join(data_dir, f"semilinear_{split}.npz"))
        n = len(d["f_fem"]) if not args.smoke else min(len(d["f_fem"]), 32 if split == "train" else 8)
        splits[split] = (d["f_fem"][:n].copy(), d["z"][:n].copy(), d["y_fem"][:n])
    f_tr, z_tr, _ = splits["train"]
    f_va, z_va, _ = splits["val"]
    f_te, z_te, _ = splits["test"]
    n_free = f_tr.shape[1]
    n_tr = len(f_tr)
    print(f"  Train: {n_tr}, Val: {len(f_va)}, Test: {len(f_te)}, n_free={n_free}")

    print("\n  Rebuilding FEM + source basis...")
    mesh0 = initial_mesh(CoarsePartition(), Mesh())
    mg = MgTorch(mesh0, refinement_n=cfg["discret_level"])
    assert mg.n_free == n_free

    source_fem = build_source_basis(mg, n_sources=cfg["n_sources"]).astype(np.float64)
    sb_max = source_fem.max(axis=1, keepdims=True)
    sb_max = np.maximum(sb_max, 1e-10)
    source_fem = source_fem / sb_max
    solver = make_solver(mg, cfg["reaction"], args.device)

    prepared_path = os.path.join(data_dir, "semilinear_prepared_states.npz")
    J_path = os.path.join(data_dir, "semilinear_J_rr_train.npy")
    if args.skip_jrr:
        print("\n[Stages 1c-3] Loading prepared states, bases and J_rr...")
        prepared = np.load(prepared_path)
        if str(prepared["reaction"]) != cfg["reaction"]:
            raise RuntimeError(f"Prepared data use the {prepared['reaction']} reaction")
        y_tr, y_va, y_te = prepared["y_train"], prepared["y_val"], prepared["y_test"]
        Psi = np.load(os.path.join(data_dir, "semilinear_Psi.npy"))
        Phi = np.load(os.path.join(data_dir, "semilinear_Phi.npy"))
        J_rr = np.load(J_path)
        checks = None
    else:
        print(f"\n[Stage 1c] Recomputing states ({cfg['reaction']} reaction)...")
        states = {}
        for split, (f, z, legacy) in splits.items():
            states[split], res = recompute_states(solver, f, z, source_fem)
            print(f"  {split}: max residual {res.max():.2e}, "
                  f"max |change| from the generated states {np.abs(states[split] - legacy).max():.2e}")
        y_tr, y_va, y_te = states["train"], states["val"], states["test"]

        print(f"\n[Stage 2/4] Computing bases...")

        # Input basis Psi: block_diag(PCA(f), I_49)
        N_base = min(cfg["n_basis"], n_tr)
        Psi, var_f = compute_input_basis(
            f_tr[:N_base], z_tr[:N_base], r_f=cfg["r_f"])
        print(f"  Final Psi: {Psi.shape}, r_U={Psi.shape[1]}")

        if cfg["use_dis_phi"]:
            # DIS: eigenvectors of the Psi-aligned JVP covariance
            Phi, _ = compute_output_basis_dis(
                solver, y_tr[:N_base], Psi, source_fem,
                n_basis=N_base, r_Y=cfg["r_Y"])
        else:
            # PCA of y
            Phi, _, var_y = compute_pca_basis(y_tr[:N_base], cfg["r_Y"])
            print(f"  PCA Phi: ({n_free}, {Phi.shape[1]}), var_explained={var_y:.4f}")

        print(f"\n[Stage 3/4] Precomputing J_rr...")
        J_rr = precompute_J_rr(solver, y_tr, source_fem, Psi, Phi, n_jac=cfg["n_jac"])
        checks = check_reduced_jacobians(solver, f_tr, z_tr, source_fem, Psi, Phi, J_rr)
        print(f"  Finite-difference checks: {[round(c['relative_error'], 10) for c in checks]}")
        np.save(J_path, J_rr.astype(np.float32))
        np.save(os.path.join(data_dir, "semilinear_Psi.npy"), Psi)
        np.save(os.path.join(data_dir, "semilinear_Phi.npy"), Phi)
        np.savez(prepared_path, y_train=y_tr, y_val=y_va, y_test=y_te,
                 reaction=np.array(cfg["reaction"]))
        print(f"  Saved J_rr {J_rr.shape}, bases and states to {data_dir}")

    print(f"\n[Stage 4/4] Training RB-DINO (seed {cfg['seed']}, λ sweep: {lam_list})...")

    n_jac_actual = min(len(J_rr), n_tr)
    inp_tr = torch.from_numpy(
        np.concatenate([f_tr[:n_jac_actual], z_tr[:n_jac_actual]], axis=1).astype(np.float32)
    ).to(dev)
    tgt_tr = torch.from_numpy(y_tr[:n_jac_actual]).float().to(dev)
    J_rr_tr = torch.from_numpy(
        J_rr[:n_jac_actual].astype(np.float32)
    ).float().to(dev)

    inp_va = torch.from_numpy(
        np.concatenate([f_va, z_va], axis=1).astype(np.float32)
    ).to(dev)
    tgt_va = torch.from_numpy(y_va).float().to(dev)
    inp_te = torch.from_numpy(
        np.concatenate([f_te, z_te], axis=1).astype(np.float32)
    ).to(dev)
    tgt_te = torch.from_numpy(y_te).float().to(dev)

    best_overall_va = float('inf')
    best_overall_lam = None
    best_overall_state = None
    best_overall_ep = None
    sweep_results = {}

    for lam_try in lam_list:
        cfg_try = cfg.copy()
        cfg_try["lambda_jac"] = lam_try
        print(f"\n  --- λ = {lam_try} ---")

        random.seed(cfg["seed"])
        np.random.seed(cfg["seed"])
        torch.manual_seed(cfg["seed"])
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(cfg["seed"])
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        model = RB_DINO(Psi, Phi, hidden_dim=cfg["hidden_dim"],
                        activation='softplus').float().to(dev)
        model.set_means(inp_tr.mean(dim=0), tgt_tr.mean(dim=0))
        n_params = sum(p.numel() for p in model.parameters())
        print(f"  Model: {n_params:,} params, {n_jac_actual} J_rr samples")

        best_va, best_ep = train_model(model, inp_tr, tgt_tr, J_rr_tr, inp_va, tgt_va, cfg_try, dev)

        model.eval()
        with torch.no_grad():
            te_rel = (torch.norm(model(inp_te) - tgt_te) / torch.norm(tgt_te)).item()

        sweep_results[lam_try] = {"best_va": best_va, "best_epoch": best_ep, "test_rel": te_rel}
        print(f"  λ={lam_try}: best_va={best_va:.4e} @ ep {best_ep}, test_rel={te_rel:.4e}")

        if best_va < best_overall_va:
            best_overall_va = best_va
            best_overall_lam = lam_try
            best_overall_ep = best_ep
            best_overall_state = {k: v.clone() for k, v in model.state_dict().items()}

    torch.save({"model": best_overall_state, "config": {**cfg, "lambda_jac": best_overall_lam},
                "epoch": best_overall_ep, "validation_relative_state": best_overall_va,
                "r_U": Psi.shape[1], "r_Y": Phi.shape[1]}, ckpt_path)
    print(f"\n  Best λ = {best_overall_lam}, va_rel = {best_overall_va:.4e}")
    print(f"  Sweep results: {sweep_results}")
    print(f"  Saved: {ckpt_path}")

    metadata = {
        "r_f": cfg["r_f"], "r_Y": Phi.shape[1], "r_U": Psi.shape[1],
        "n_free": n_free, "n_sources": cfg["n_sources"],
        "hidden_dim": cfg["hidden_dim"],
        "reaction": cfg["reaction"], "seed": cfg["seed"],
        "lambda_jac": best_overall_lam,
        "best_val_rel": float(best_overall_va),
        "n_params": n_params,
        "sweep_results": {str(k): v for k, v in sweep_results.items()},
        "finite_difference_checks": checks,
    }
    with open(ckpt_path.replace(".pt", ".json"), "w") as f:
        json.dump(metadata, f, indent=2)
    if args.name == "semilinear_dino":
        with open(os.path.join(data_dir, "semilinear_metadata.json"), "w") as f:
            json.dump(metadata, f, indent=2)

    print(f"\n{'=' * 60}")
    print(f"Training complete!")
    print(f"  Best λ={best_overall_lam}, Model: {ckpt_path}")
    print(f"  Bases: {data_dir}/semilinear_Psi.npy, semilinear_Phi.npy")
    print(f"  J_rr:  {J_path}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
