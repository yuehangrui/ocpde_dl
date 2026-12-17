#!/usr/bin/env python3
"""Generate training data for the semilinear problem with 49-source control.

PDE:      -Δy + y³ = f + u,   u = Σ_{i=1}^{49} z_i · source_i(x)
Domain:   (0,1)², homogeneous Dirichlet BC
Control:  z ∈ [-4, 4]^49 (Gaussian source coefficients)
Forcing:  f ~ truncated Fourier random field

FEM hierarchy refinement_n=5 (n_free=961); 49 Gaussian sources on a 7×7 grid
(σ=0.08); states by damped Newton with a weak-residual check; an independent
(f, yd) test set for the OCP.

Usage:
    python dl_experiments/data_generation/gen_rb_semilinear_fem.py [--smoke]

Output:
    data_files/semilinear_{train,val,test}.npz
"""

import argparse, os, sys, time
import numpy as np
import torch

_PARENT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _PARENT_DIR not in sys.path:
    sys.path.insert(0, _PARENT_DIR)

from fem.mesh import CoarsePartition, Mesh, initial_mesh
from fem.mg import MgTorch
from rb_dino.source_basis import build_source_basis
from data_gen._semilinear_ncg import SemilinearFEM

CFG = {
    "discret_level": 5,       # → 961 free DOFs
    "n_sources": 49,          # 7×7 Gaussian sources
    "source_sigma": 0.08,     # Gaussian width
    "f_n_modes": 16,          # Fourier modes per dimension (16²=256 basis functions)
    "f_tau": 3.0,             # Spectral correlation length
    "f_alpha_spec": 3.0,      # Spectral decay exponent
    "z_range": (-4.0, 4.0),   # Control bounds
    "newton_max_iter": 15,
    "seed": 42,
}

SPLITS = {"train": 4096, "val": 500, "test": 100}

_MODULE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_DIR = os.path.join(_MODULE_DIR, "data_files")


def build_fem(level=5):
    """Build FEM hierarchy and return MgTorch instance."""
    mesh0 = initial_mesh(CoarsePartition(), Mesh())
    mg = MgTorch(mesh0, refinement_n=level)
    return mg


def generate_fourier_fields(n_samples, mg, n_modes=16, tau=3.0, alpha_spec=3.0,
                            seed=42):
    """Generate f fields via truncated Fourier series.

    The cosine series is evaluated at the FEM nodes and restricted to the free
    DOFs without mass projection: f_fem holds nodal values, and the RHS
    M @ f_fem is formed during the PDE solves.

    Returns
    -------
    f_fem : (n_samples, n_free) float64 — nodal values, globally normalized to unit std
    """
    rng = np.random.default_rng(seed)
    n_free = mg.n_free
    nodes_np = mg.node  # (n_nodes, 2)
    n_nodes = nodes_np.shape[0]

    kx, ky = np.meshgrid(np.arange(1, n_modes + 1), np.arange(1, n_modes + 1))
    kx_flat = kx.ravel().astype(np.float64)
    ky_flat = ky.ravel().astype(np.float64)
    n_basis = n_modes * n_modes

    decay = (kx_flat**2 + ky_flat**2 + (tau / np.pi)**2) ** (-0.5 * alpha_spec)

    cos_basis = np.zeros((n_basis, n_nodes), dtype=np.float64)
    for idx in range(n_basis):
        cos_basis[idx] = (
            np.cos((kx_flat[idx] - 1) * np.pi * nodes_np[:, 0]) *
            np.cos((ky_flat[idx] - 1) * np.pi * nodes_np[:, 1])
        )

    free_dof_op_np = mg.freeDOF_op.cpu().to_dense().numpy()

    f_data = np.zeros((n_samples, n_free), dtype=np.float64)
    for s in range(n_samples):
        coeffs_f = rng.standard_normal(n_basis)
        f_spatial = (coeffs_f * decay) @ cos_basis      # (n_nodes,)
        f_data[s] = free_dof_op_np @ f_spatial           # restrict to free DOFs

    # Normalize globally to unit std so f is O(1), like z
    f_std = f_data.std()
    if f_std > 1e-15:
        f_data /= f_std
    print(f"  f nodal values: mean={f_data.mean():.4e}, std={f_data.std():.4f} "
          f"(raw std={f_std:.4e})")

    return f_data


def solve_forward_batched(mg, fh, newton_max_iter=15, cg_max_iter=None, cg_tol=None,
                          device="cpu", verbose=True):
    """Solve K y + M y³ = fh by damped Newton with sparse LU (CPU, float64).

    ``fh`` holds weak-form loads, shape (B, n_free); cg_max_iter, cg_tol,
    device and verbose are ignored.
    """
    solver = SemilinearFEM.from_hierarchy(mg)
    loads = np.asarray(fh, dtype=np.float64)
    if loads.ndim != 2 or loads.shape[1] != solver.n_free:
        raise ValueError("Expected a batch of weak loads with shape (batch, n_free)")
    states = np.empty_like(loads)
    for index, load in enumerate(loads):
        states[index] = solver.solve_state(load, max_iterations=newton_max_iter)
    return states


def verify_pde_residual(mg, f_fem, z, source_fem, y_fem, device="cpu"):
    """Return the relative weak residual of K y + M y³ = M (f + zᵀ S) per sample."""
    solver = SemilinearFEM.from_hierarchy(mg)
    sources = np.asarray(source_fem, dtype=np.float64)
    residuals = []
    for forcing, coefficients, state in zip(f_fem, z, y_fem):
        rhs = solver.mass @ (np.asarray(forcing, dtype=np.float64)
                             + np.asarray(coefficients, dtype=np.float64) @ sources)
        residual = solver.stiffness @ state + solver.mass @ state ** 3 - rhs
        residuals.append(float(np.linalg.norm(residual) / max(np.linalg.norm(rhs), 1e-12)))
    return residuals


def verify_data_statistics(f_fem, z, y_fem, source_fem):
    """Print summary statistics of the generated data."""
    u_fem = z @ source_fem  # (N, n_free)
    print(f"\n  Data statistics ({len(f_fem)} samples):")
    print(f"    f_fem:  mean={f_fem.mean():.4e}, std={f_fem.std():.4e}, "
          f"range=[{f_fem.min():.3e}, {f_fem.max():.3e}]")
    print(f"    u_fem:  mean={u_fem.mean():.4e}, std={u_fem.std():.4e}, "
          f"range=[{u_fem.min():.3e}, {u_fem.max():.3e}]")
    print(f"    y_fem:  mean={y_fem.mean():.4e}, std={y_fem.std():.4e}, "
          f"range=[{y_fem.min():.3e}, {y_fem.max():.3e}]")
    print(f"    z:      mean={z.mean():.4e}, std={z.std():.4e}, "
          f"range=[{z.min():.3e}, {z.max():.3e}]")

    rhs = f_fem + u_fem
    ratio = np.linalg.norm(y_fem, axis=1) / (np.linalg.norm(rhs, axis=1) + 1e-30)
    print(f"    ||y||/||f+u||: mean={ratio.mean():.3f}, std={ratio.std():.3f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--device", default="cpu",
                        help="ignored; the sparse solves run on CPU")
    parser.add_argument("--out-dir", default=DATA_DIR)
    args = parser.parse_args()

    expected = [os.path.join(args.out_dir, f"semilinear_{split}.npz") for split in SPLITS]
    expected.append(os.path.join(args.out_dir, "semilinear_ocp_test.npz"))
    if any(os.path.exists(path) for path in expected):
        raise FileExistsError("Choose a fresh --out-dir; existing data are preserved")
    os.makedirs(args.out_dir, exist_ok=True)

    if args.smoke:
        SPLITS.update({"train": 64, "val": 32, "test": 16})

    print("=" * 60)
    print("Semilinear OCP Data Generation (49-source control)")
    print(f"  PDE: -Δy + y³ = f + Σz_i·source_i")
    print(f"  FEM level: {CFG['discret_level']}")
    print(f"  Splits: train={SPLITS['train']}, val={SPLITS['val']}, test={SPLITS['test']}")
    print("=" * 60)

    print("\n[Stage 1/4] Building FEM hierarchy...")
    t0 = time.perf_counter()
    mg = build_fem(CFG["discret_level"])
    n_free = mg.n_free
    print(f"  n_free={n_free}, n_nodes={mg.node.shape[0]}, "
          f"n_elem={mg.elem.shape[0]}, levels={mg.level}")
    print(f"  Done: {time.perf_counter() - t0:.1f}s")

    print(f"\n[Stage 2/4] Building {CFG['n_sources']} Gaussian source basis...")
    t0 = time.perf_counter()
    source_fem = build_source_basis(mg, n_sources=CFG["n_sources"],
                                    sigma=CFG["source_sigma"]).astype(np.float64)
    # Scale each source to unit maximum
    sb_max = source_fem.max(axis=1, keepdims=True)
    sb_max = np.maximum(sb_max, 1e-10)
    source_fem = source_fem / sb_max
    print(f"  Source basis: {source_fem.shape}, normalized to max=1")
    print(f"  Source overlap (max off-diag): ", end="")
    overlap = source_fem @ source_fem.T
    np.fill_diagonal(overlap, 0)
    print(f"{abs(overlap).max():.4f}")
    print(f"  Done: {time.perf_counter() - t0:.1f}s")

    for mode in ["train", "val", "test"]:
        n_samples = SPLITS[mode]
        seed = {"train": CFG["seed"], "val": CFG["seed"] + 100,
                "test": CFG["seed"] + 200}[mode]

        print(f"\n[Stage 3/4] Generating {mode} data ({n_samples} samples, seed={seed})...")
        t0 = time.perf_counter()

        f_fem = generate_fourier_fields(
            n_samples, mg,
            n_modes=CFG["f_n_modes"],
            tau=CFG["f_tau"],
            alpha_spec=CFG["f_alpha_spec"],
            seed=seed,
        )
        f_fem = f_fem.astype(np.float32)
        print(f"  f fields: mean={f_fem.mean():.4e}, std={f_fem.std():.4e}")

        rng = np.random.default_rng(seed + 1)
        z = rng.uniform(CFG["z_range"][0], CFG["z_range"][1],
                        (n_samples, CFG["n_sources"])).astype(np.float32)
        print(f"  z: range=[{z.min():.2f}, {z.max():.2f}]")

        u_fem = z.astype(np.float64) @ source_fem.astype(np.float64)  # (N, n_free)

        # One mass projection: f_fem and u_fem are nodal values
        M_np = mg.M_free.cpu().to_dense().numpy().astype(np.float64)
        fh = (M_np @ f_fem.T).T + (M_np @ u_fem.T).T  # (N, n_free)
        print(f"  RHS (M-projected): range=[{fh.min():.4e}, {fh.max():.4e}]")

        chunk_size = 128
        y_fem = np.zeros((n_samples, n_free), dtype=np.float64)
        for start in range(0, n_samples, chunk_size):
            end = min(start + chunk_size, n_samples)
            if start == 0 or end >= n_samples:
                print(f"  Solving PDE [{start}:{end}]...")
            y_fem[start:end] = solve_forward_batched(
                mg, fh[start:end],
                newton_max_iter=CFG["newton_max_iter"],
                device=args.device, verbose=(start == 0),
            )

        t_gen = time.perf_counter() - t0
        print(f"  Generated in {t_gen:.1f}s ({n_samples/t_gen:.1f} samples/s)")

        print(f"\n  Verification ({mode}):")
        res = verify_pde_residual(mg, f_fem, z, source_fem, y_fem, args.device)
        print(f"    PDE residual (rel), max over {len(res)} samples: {max(res):.2e}")
        if not np.all(np.isfinite(res)) or max(res) > 1e-9:
            raise RuntimeError("Generated states failed the weak-residual check")

        verify_data_statistics(f_fem, z, y_fem, source_fem)

        out_path = os.path.join(args.out_dir, f"semilinear_{mode}.npz")
        np.savez(
            out_path,
            f_fem=f_fem.astype(np.float32),
            z=z.astype(np.float32),
            y_fem=y_fem,
            fh=fh,
        )
        size_mb = os.path.getsize(out_path) / 1024**2
        print(f"  Saved: {out_path} ({size_mb:.1f} MB)")

    print(f"\n[Stage 4/4] Generating test OCP pairs (f, yd)...")
    t0 = time.perf_counter()
    n_test = SPLITS["test"]
    seed_test = CFG["seed"] + 200

    # f from the test split; yd an independent sine series (zero Dirichlet BC)
    rng = np.random.default_rng(seed_test + 300)

    nodes_np = mg.node
    n_nodes = nodes_np.shape[0]
    n_modes = CFG["f_n_modes"]
    kx, ky = np.meshgrid(np.arange(1, n_modes + 1), np.arange(1, n_modes + 1))
    kx_flat = kx.ravel().astype(np.float64)
    ky_flat = ky.ravel().astype(np.float64)
    n_basis = n_modes * n_modes
    decay = (kx_flat**2 + ky_flat**2 + (CFG["f_tau"] / np.pi)**2) ** (-0.5 * CFG["f_alpha_spec"])

    sin_basis = np.zeros((n_basis, n_nodes), dtype=np.float64)
    for idx in range(n_basis):
        sin_basis[idx] = (
            np.sin(kx_flat[idx] * np.pi * nodes_np[:, 0]) *
            np.sin(ky_flat[idx] * np.pi * nodes_np[:, 1])
        )

    free_dof_op_np = mg.freeDOF_op.cpu().to_dense().numpy()
    yd_data = np.zeros((n_test, n_free), dtype=np.float64)
    for s in range(n_test):
        coeffs_yd = rng.standard_normal(n_basis)
        yd_spatial = (coeffs_yd * decay) @ sin_basis   # (n_nodes,)
        yd_data[s] = free_dof_op_np @ yd_spatial       # restrict to free DOFs

    test_data = np.load(os.path.join(args.out_dir, "semilinear_test.npz"))
    ocp_test_path = os.path.join(args.out_dir, "semilinear_ocp_test.npz")
    np.savez(
        ocp_test_path,
        f_fem=test_data["f_fem"][:n_test],
        yd_fem=yd_data.astype(np.float32),
    )
    print(f"  {n_test} OCP test pairs (f, yd)")
    print(f"  yd: mean={yd_data.mean():.4e}, std={yd_data.std():.4e}")
    print(f"  Saved: {ocp_test_path}")

    print(f"\n{'=' * 60}")
    print("Done! Output files:")
    for mode in ["train", "val", "test"]:
        p = os.path.join(args.out_dir, f"semilinear_{mode}.npz")
        print(f"  {p}  ({os.path.getsize(p)/1024**2:.1f} MB)")
    print(f"  {ocp_test_path}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
