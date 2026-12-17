"""Numerical invariants of the hybrid Uzawa solvers."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import torch

from MG_TORCH.active_set import (
    apply_projected_diagonal,
    cumulative_prolongations,
    projected_dense_matrices,
    projected_diagonal,
)


ROOT = Path(__file__).resolve().parents[1]
C9 = ROOT.parent / "dl_experiments/sec3_constrained/hybrid_inuzawa"


def load_variant(relative_path: str):
    path = ROOT / relative_path
    spec = importlib.util.spec_from_file_location(path.parent.name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module.IterativeUzawa


def test_projected_active_operator_matches_dense():
    MG = torch.load(C9 / "femdata/MG_8.pt", map_location="cpu", weights_only=False)
    prolongations = [item.coalesce() for item in MG["R_free_list"]]
    cumulative = cumulative_prolongations(prolongations)
    fine_diagonal = torch.rand(3, MG["lumped"].numel(), dtype=torch.float64)
    for C in cumulative:
        dense_C = C.to_dense()
        exact = torch.stack([
            dense_C.T @ torch.diag(diagonal) @ dense_C for diagonal in fine_diagonal
        ])
        expected_diag = torch.diagonal(exact, dim1=-2, dim2=-1)
        assert torch.allclose(projected_diagonal(fine_diagonal, C), expected_diag)
        x = torch.randn(3, C.shape[1], dtype=torch.float64)
        expected_apply = torch.bmm(x.unsqueeze(1), exact).squeeze(1)
        assert torch.allclose(apply_projected_diagonal(x, fine_diagonal, C), expected_apply)
    assert torch.allclose(projected_dense_matrices(fine_diagonal, cumulative[-1]), exact)


def test_h3_batch_matches_individual_samples_and_has_finite_gradients():
    MG = torch.load(C9 / "femdata/MG_8.pt", map_location="cpu", weights_only=False)
    Solver = load_variant("Adap-iUzawa-H3/i_uzawa.py")
    model = Solver(MG, torch.tensor(1.0e-3, dtype=torch.float64), train_iter=2)
    n = MG["lumped"].numel()
    yd = torch.randn(3, n, dtype=torch.float64)
    f = torch.randn(3, n, dtype=torch.float64)
    lower = torch.full_like(f, -1.0)
    upper = torch.full_like(f, 1.0)
    batched = model(yd, f, lower, upper)
    individual = torch.cat([
        model(yd[i:i + 1], f[i:i + 1], lower[i:i + 1], upper[i:i + 1])
        for i in range(3)
    ])
    assert torch.allclose(batched, individual, atol=1.0e-10, rtol=1.0e-10)
    batched.square().mean().backward()
    for parameter in model.parameters():
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()


def test_parameter_maps_and_counts():
    MG = torch.load(C9 / "femdata/MG_8.pt", map_location="cpu", weights_only=False)
    alpha = torch.tensor(1.0e-3, dtype=torch.float64)
    expected = {"H1": 6, "H2": 12, "H3": 13}
    for suffix, count in expected.items():
        Solver = load_variant(f"Adap-iUzawa-{suffix}/i_uzawa.py")
        model = Solver(MG, alpha)
        assert sum(parameter.numel() for parameter in model.parameters()) == count
        eigenvalues = torch.linalg.eigvalsh(model.Se)
        assert torch.all(eigenvalues >= model.ELLIPTIC_BOUNDS[0])
        assert torch.all(eigenvalues <= model.ELLIPTIC_BOUNDS[1])
        assert torch.all(model.stepsize > 0)
        assert model.ce1 >= 0 and model.ce2 > 0 and model.omega > 0


def test_residual_stopped_algorithm_attains_samplewise_test():
    MG = torch.load(C9 / "femdata/MG_8.pt", map_location="cpu", weights_only=False)
    Solver = load_variant("Adap-iUzawa/i_uzawa.py")
    model = Solver(MG, torch.tensor(1.0e-3, dtype=torch.float64), n_iter=2)
    n = MG["lumped"].numel()
    yd = torch.randn(4, n, dtype=torch.float64)
    f = torch.randn(4, n, dtype=torch.float64)
    lower = torch.full_like(f, -2.0)
    upper = torch.full_like(f, 2.0)
    output, counts, attained = model.residual_stopped_forward(
        yd, f, lower, upper, outer_iterations=2, sigma=0.5, max_inner=100
    )
    assert output.shape == f.shape
    assert counts.shape == (4, 2)
    assert torch.all((counts >= 1) & (counts <= 100))
    assert attained.all()
    assert torch.isfinite(output).all()
