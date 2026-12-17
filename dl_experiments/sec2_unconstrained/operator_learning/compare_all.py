#!/usr/bin/env python3

"""Compare all methods by the FEM objective (Newton-CG state solve) of their control."""




import sys, os, time, argparse
import numpy as np; import torch; import torch.nn as nn
from scipy.optimize import minimize
_FILE = os.path.abspath(__file__)
_PROJECT_ROOT = os.path.dirname(_FILE)
while not os.path.exists(os.path.join(_PROJECT_ROOT, 'fem')) and _PROJECT_ROOT != '/':
    _PROJECT_ROOT = os.path.dirname(_PROJECT_ROOT)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)
_DL_EXP = os.path.join(_PROJECT_ROOT, 'dl_experiments')
if _DL_EXP not in sys.path:
    sys.path.insert(0, _DL_EXP)
_PARENT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
from fem.mesh import CoarsePartition, Mesh, initial_mesh
from fem.mg import MgTorch
from fem.assembly import galerkin_project
from krylov.cg import CGBatch
from utils import _sparse_diag, _build_mui

CFG = {"alpha": 1e-3, "gs": 33, "max_iter": 100}
CFG["h2"] = (1.0 / (CFG["gs"] - 1)) ** 2
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJ = _SCRIPT_DIR
while not os.path.exists(os.path.join(_PROJ, 'fem')) and _PROJ != '/':
    _PROJ = os.path.dirname(_PROJ)
GRID_DATA = os.path.join(_PROJ, "neural_operator", "data")
CKPT_GRID = os.path.join(_PROJ, "neural_operator", "checkpoints")

def build_fem_solver(mg, dev):
    dtype = torch.float64; dev_t = torch.device(dev)
    K = mg.S_free.to(dev_t); M = mg.M_free.to(dev_t)
    R_list = [R.to(dev_t) for R in mg.R_free_list]; lvl = mg.level
    K_lv = galerkin_project(K, R_list); Kd = [_sparse_diag(K) for K in K_lv]
    invKc = torch.linalg.inv(K_lv[-1].to_dense().to(dtype))
    mui = _build_mui(lvl)
    def vcycle(r):
        jac = [0.5 / Kd[j].clamp(min=1e-15) for j in range(lvl + 1)]
        ri = [r]; ei = []
        for j in range(lvl):
            Kj, ja, mu = K_lv[j], jac[j], mui[j]
            e = ri[j] * ja.unsqueeze(1)
            for _ in range(mu - 1): e += (ri[j] - torch.sparse.mm(Kj, e)) * ja.unsqueeze(1)
            ei.append(e); ri.append(torch.sparse.mm(R_list[j].T, ri[j] - torch.sparse.mm(Kj, ei[j])))
        ei.append(invKc @ ri[-1])
        for j in reversed(range(lvl)):
            Kj, ja, mu = K_lv[j], jac[j], mui[j]
            e = ei[j] + torch.sparse.mm(R_list[j], ei[j + 1])
            for _ in range(mu): e += (ri[j] - torch.sparse.mm(Kj, e)) * ja.unsqueeze(1)
            ei[j] = e
        return ei[0]
    class _Op:
        zero = None
        def inner_product(s, a, b): return (a * b).sum(dim=0)
        def norm(s, a): return s.inner_product(a, a).sqrt()
        def add_vec(s, a, b): return a + b
        def vec_minus(s, a, b): return a - b
        def scalar_vec_mult(s, sc, a): return sc * a
    Op = _Op()
    return dev_t, dtype, K, M, vcycle, Op, M.cpu().to_dense().numpy().astype(np.float64)

def solve_fem_state(f_np, u_np):
    global _S
    f_t = torch.from_numpy(f_np.astype(np.float64)).to(_S[0]).unsqueeze(1)
    u_t = torch.from_numpy(u_np.astype(np.float64)).to(_S[0]).unsqueeze(1)
    rhs = torch.sparse.mm(_S[3], f_t) + torch.sparse.mm(_S[3], u_t)
    y = torch.zeros(len(f_np), 1, dtype=_S[1], device=_S[0])
    for _ in range(15):
        y2 = y * y
        F = torch.sparse.mm(_S[2], y) + torch.sparse.mm(_S[3], y2 * y) - rhs
        if F.norm().item() < 1e-10: break
        def H(v): return torch.sparse.mm(_S[2], v) + 3.0 * torch.sparse.mm(_S[3], y2 * v)
        dy, _, _ = CGBatch(H, -F, pre_fun=_S[4], Op=_S[5],
                           tol=1e-8, max_iter=50, initial=torch.zeros_like(F)).solve()
        y += dy
    return y.squeeze(1).cpu().numpy()

_S = None  # global solver state

def grid2fem(g, mg):
    if g.ndim == 2: g = g[None, ...]
    freeDOF = mg.freeDOF_op.cpu().to_dense().numpy()
    free_idx = np.where(freeDOF.sum(axis=0) > 0)[0]
    nodes = mg.node if isinstance(mg.node, np.ndarray) else mg.node.cpu().numpy()
    fnodes = nodes[free_idx]; gs = 33
    out = np.zeros((g.shape[0], len(free_idx)), dtype=np.float64)
    for j, (fx, fy) in enumerate(fnodes):
        ix = np.clip(int(fx * (gs - 1)), 0, gs - 2); iy = np.clip(int(fy * (gs - 1)), 0, gs - 2)
        tx = fx * (gs - 1) - ix; ty = fy * (gs - 1) - iy
        for s in range(g.shape[0]):
            out[s, j] = ((1 - tx) * (1 - ty) * g[s, ix, iy] + tx * (1 - ty) * g[s, ix + 1, iy] +
                         (1 - tx) * ty * g[s, ix, iy + 1] + tx * ty * g[s, ix + 1, iy + 1])
    return out

def fem_objective(f_fem, yd_fem, u_fem, alpha=1e-3):
    y = solve_fem_state(f_fem, u_fem)
    M = _S[6]; diff = y - yd_fem
    return float(0.5 * diff @ M @ diff + 0.5 * alpha * u_fem @ M @ u_fem), y

def solve_gold(f_fem, yd_fem, alpha=1e-3, max_iter=100):
    n = len(f_fem); dev_t, dtype, K, M, vcycle_f, Op, M_np = _S
    def obj(u):
        u = u.astype(np.float64)
        y = solve_fem_state(f_fem, u)
        diff = y - yd_fem; J = float(0.5 * diff @ M_np @ diff + 0.5 * alpha * u @ M_np @ u)
        y_t = torch.from_numpy(y).to(dev_t).unsqueeze(1)
        yd_t = torch.from_numpy(yd_fem).to(dev_t).unsqueeze(1)
        rhs = torch.sparse.mm(M, y_t - yd_t); y2 = y_t * y_t
        def H(v): return torch.sparse.mm(K, v) + 3.0 * torch.sparse.mm(M, y2 * v)
        p, _, _ = CGBatch(H, rhs, pre_fun=vcycle_f, Op=Op, tol=1e-8, max_iter=50, initial=torch.zeros_like(rhs)).solve()
        p_np = p.squeeze(1).cpu().numpy()
        g = alpha * (M_np @ u) + M_np @ p_np
        return J, g
    res = minimize(obj, np.zeros(n), method='L-BFGS-B', jac=True,
                   options={'maxiter': max_iter, 'gtol': 1e-6, 'ftol': 1e-10})
    y_opt = solve_fem_state(f_fem, res.x)
    diff = y_opt - yd_fem
    J_final = float(0.5 * diff @ _S[6] @ diff + 0.5 * alpha * res.x @ _S[6] @ res.x)
    return res.x, J_final, y_opt, res.nit

def _patch_trunk(model, out_dim):
    model.trunk.out_dim = out_dim
    old = list(model.trunk.net.children())
    ld = model.trunk.latent_dim
    model.trunk.net = nn.Sequential(*old[:-1], nn.Linear(old[-1].in_features, ld * out_dim))
    return model

def load_deeponet_direct(dev):
    from neural_operator.deeponet import DeepONet
    gs = CFG["gs"]
    m = DeepONet(gs * gs, latent_dim=56, branch_hidden=[300]*3, trunk_hidden=[300]*3, alpha=CFG["alpha"])
    m = _patch_trunk(m, 2).float().to(dev)
    m.load_state_dict(torch.load(f"{CKPT_GRID}/deeponet_grid.pt", weights_only=True, map_location=dev))
    return m.eval()

def load_fedonet_direct(dev):
    from neural_operator.deeponet import FEDONet
    gs = CFG["gs"]
    m = FEDONet(gs * gs, latent_dim=56, branch_hidden=[300]*3, trunk_hidden=[300]*3, alpha=CFG["alpha"])
    m = _patch_trunk(m, 2).float().to(dev)
    m.load_state_dict(torch.load(f"{CKPT_GRID}/fedonet_grid.pt", weights_only=True, map_location=dev))
    return m.eval()

def load_fno_direct(dev):
    from neural_operator.fno import FNO2d
    m = FNO2d(modes=12, width=32, n_layers=4, in_channels=2, out_channels=2)
    m.load_state_dict(torch.load(f"{CKPT_GRID}/fno_grid.pt", weights_only=True, map_location=dev))
    return m.float().to(dev).eval()

def load_fedonet_state(dev):
    from neural_operator.deeponet import FEDONet
    gs = CFG["gs"]
    m = FEDONet(gs * gs, latent_dim=56, branch_hidden=[300]*3, trunk_hidden=[300]*3, alpha=CFG["alpha"])
    m = _patch_trunk(m, 1).float().to(dev)
    m.load_state_dict(torch.load(f"{CKPT_GRID}/fedonet_pde.pt", weights_only=True, map_location=dev))
    return m.eval()

def main():
    global _S
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--n-test", type=int, default=None)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    n_test = args.n_test or (5 if args.smoke else 50)
    dev = args.device; gs = CFG["gs"]; alpha = CFG["alpha"]

    print("=" * 70)
    print("Fair Comparison: Neural Operator Methods for Semilinear OCP")
    print(f"  ALL evaluated via FEM Newton-CG (same objective)")
    print("=" * 70)

    print("\n[0] FEM infrastructure...")
    mesh0 = initial_mesh(CoarsePartition(), Mesh())
    mg = MgTorch(mesh0, refinement_n=5)
    _S = build_fem_solver(mg, dev)

    print(f"\n[1] Loading {n_test} test instances...")
    te = np.load(f"{GRID_DATA}/grid_semilinear_test.npz")
    n_avail = min(n_test, len(te["f"]))
    coords_t = torch.from_numpy(np.stack([
        np.meshgrid(np.linspace(0,1,gs), np.linspace(0,1,gs), indexing='ij')
    ]).reshape(2, -1).T.astype(np.float32)).to(dev)

    print("\n[2] Loading models...")
    methods = {}
    for nm, ld in [("DeepONet-Direct", load_deeponet_direct),
                   ("FEDONet-Direct",  load_fedonet_direct),
                   ("FNO-Direct",      load_fno_direct),
                   ("FEDONet-State+LBFGS", load_fedonet_state)]:
        try:
            methods[nm] = ld(dev); print(f"  ✓ {nm}")
        except Exception as e:
            print(f"  ✗ {nm}: {e}")

    print(f"\n[3] Gold: FEM-LBFGS-Exact...")
    gold_J = []; t0 = time.perf_counter()
    for i in range(n_avail):
        f_fem = grid2fem(te["f"][i], mg).ravel()
        yd_fem = grid2fem(te["yd"][i], mg).ravel()
        _, J, _, _ = solve_gold(f_fem, yd_fem, alpha, CFG["max_iter"])
        gold_J.append(J)
    t_gold = time.perf_counter() - t0
    print(f"  J_gold: {np.mean(gold_J):.4e} ± {np.std(gold_J):.4e}  ({t_gold:.1f}s)")

    print(f"\n[4] Evaluating {len(methods)} methods...")
    all_results = {"FEM-LBFGS-Exact": gold_J}
    sa = np.sqrt(alpha)

    for mname, model in methods.items():
        print(f"\n  --- {mname} ---")
        is_direct = "Direct" in mname; is_grid = "FNO" not in mname
        J_vals = []; t0 = time.perf_counter()

        for i in range(n_avail):
            f_g = te["f"][i]; yd_g = te["yd"][i]
            f_fem = grid2fem(f_g, mg).ravel()
            yd_fem = grid2fem(yd_g, mg).ravel()
            f_t = torch.from_numpy(f_g.ravel().astype(np.float32)).to(dev)
            yd_t = torch.from_numpy(yd_g.ravel().astype(np.float32)).to(dev)

            if is_direct:
                with torch.no_grad():
                    if is_grid:
                        pred = model(f_t.unsqueeze(0), yd_t.unsqueeze(0), coords_t)
                        pt = pred[0, :, 1].cpu().numpy()
                    else:
                        inp = torch.stack([f_t.reshape(gs, gs), yd_t.reshape(gs, gs)], 0).unsqueeze(0)
                        pt = model(inp)[0, 1].cpu().numpy().ravel()
                u_grid = (-pt / sa).reshape(gs, gs).astype(np.float64)
            else:
                u_t = torch.zeros(gs * gs, dtype=torch.float64, device=dev, requires_grad=True)
                opt = torch.optim.LBFGS([u_t], lr=1.0, max_iter=20, history_size=50,
                                        line_search_fn='strong_wolfe')
                f_d = f_t.double(); yd_d = yd_t.double()
                def closure():
                    opt.zero_grad()
                    with torch.no_grad(): u_t.clamp_(-200, 200)
                    if is_grid:
                        y_flat = model(f_d.unsqueeze(0).float(),
                                       u_t.unsqueeze(0).float(),
                                       coords_t.float())[0, :, 0].double()
                    else:
                        inp = torch.stack([f_d.reshape(gs,gs).float(), u_t.reshape(gs,gs).float()], 0).unsqueeze(0)
                        y_flat = model(inp.float()).reshape(-1).double()
                    diff = y_flat - yd_d
                    J = CFG["h2"] * (0.5 * (diff @ diff) + 0.5 * alpha * (u_t @ u_t))
                    J.backward(); return J
                opt.step(closure)
                u_grid = u_t.detach().cpu().numpy().reshape(gs, gs).astype(np.float64)

            u_fem = grid2fem(u_grid, mg).ravel()
            J, _ = fem_objective(f_fem, yd_fem, u_fem, alpha)
            J_vals.append(J)

        t_elapsed = time.perf_counter() - t0
        ratios = np.array(J_vals) / np.array(gold_J)
        all_results[mname] = J_vals
        print(f"  J/J_gold: {ratios.mean():.4f} ± {ratios.std():.4f}  "
              f"[{ratios.min():.4f}, {ratios.max():.4f}]  ({t_elapsed:.1f}s)")

    print(f"\n{'=' * 70}\nSUMMARY\n{'=' * 70}")
    print(f"  {'Method':<30s} {'mean':>8s} {'std':>8s} {'min':>8s} {'max':>8s}")
    print(f"  {'-'*30} {'-'*8} {'-'*8} {'-'*8} {'-'*8}")
    for nm in ["FEM-LBFGS-Exact"] + list(methods.keys()):
        r = np.array(all_results[nm]) / np.array(gold_J)
        print(f"  {nm:<30s} {r.mean():8.4f} {r.std():8.4f} {r.min():8.4f} {r.max():8.4f}")
    print()

if __name__ == "__main__":
    main()
