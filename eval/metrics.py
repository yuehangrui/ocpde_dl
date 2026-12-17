"""Evaluation metrics for PDE-constrained optimal control."""

import torch
import numpy as np


def relative_l2_error(pred, ref):
    """||pred - ref||_2 / ||ref||_2. Works on torch or numpy."""
    if isinstance(pred, torch.Tensor):
        return (torch.norm(pred - ref) / torch.norm(ref).clamp(min=1e-30)).item()
    else:
        pred, ref = np.asarray(pred).ravel(), np.asarray(ref).ravel()
        return float(np.linalg.norm(pred - ref) / max(np.linalg.norm(ref), 1e-30))


def relative_m_norm_error(pred, ref, M_sp):
    """||pred - ref||_M / ||ref||_M.

    M_sp: sparse mass matrix (torch sparse COO).
    """
    if isinstance(M_sp, torch.Tensor):
        diff = pred - ref
        M_diff = torch.sparse.mm(M_sp, diff.T).T if diff.ndim == 2 else \
                 torch.sparse.mm(M_sp, diff.unsqueeze(1)).squeeze(1)
        M_ref = torch.sparse.mm(M_sp, ref.T).T if ref.ndim == 2 else \
                torch.sparse.mm(M_sp, ref.unsqueeze(1)).squeeze(1)
        num = torch.sqrt((diff * M_diff).sum(dim=-1) + 1e-30)
        den = torch.sqrt((ref * M_ref).sum(dim=-1) + 1e-30)
        return (num / den).mean().item()
    else:
        M = np.asarray(M_sp)
        diff, ref = np.asarray(pred), np.asarray(ref)
        num = np.sqrt(diff @ M @ diff + 1e-30)
        den = np.sqrt(ref @ M @ ref + 1e-30)
        return float(num / den)


def kkt_residual_linear(y_pred, p_pred, f, yd, K_sp, M_sp, alpha,
                         a=None, b=None):
    """KKT residuals for linear elliptic constrained OCP, with u = clip(-p/α, a, b).

    R_state = ||K y - M u - M f|| / ||M f||, R_adjoint = ||K p - M(y - yd)|| / ||M yd||,
    R_gradient = ||αu + p|| on the inactive set / ||αu + p||.
    """
    u_pred = torch.clamp(-p_pred / alpha, a if a is not None else -float('inf'),
                         b if b is not None else float('inf'))
    n_total = u_pred.numel()

    Ky = torch.sparse.mm(K_sp, y_pred.T).T
    Mu = torch.sparse.mm(M_sp, u_pred.T).T
    Mf = torch.sparse.mm(M_sp, f.T).T if isinstance(f, torch.Tensor) else \
          torch.sparse.mm(M_sp, torch.as_tensor(f, dtype=y_pred.dtype, device=y_pred.device).T).T
    R_s = torch.norm(Ky - Mu - Mf) / torch.norm(Mf).clamp(min=1e-30)

    Kp = torch.sparse.mm(K_sp, p_pred.T).T
    yd_t = torch.as_tensor(yd, dtype=y_pred.dtype, device=y_pred.device) \
           if not isinstance(yd, torch.Tensor) else yd
    My = torch.sparse.mm(M_sp, y_pred.T).T
    Myd = torch.sparse.mm(M_sp, yd_t.T).T
    R_a = torch.norm(Kp - My + Myd) / torch.norm(Myd).clamp(min=1e-30)

    g = alpha * u_pred + p_pred
    if a is not None and b is not None:
        inactive = (u_pred > a + 1e-12) & (u_pred < b - 1e-12)
    else:
        inactive = torch.ones_like(g, dtype=torch.bool)
    R_g = torch.norm(g[inactive]) / max(torch.norm(g), 1e-30) if inactive.any() else 0.0

    if a is not None and b is not None:
        viol = ((u_pred < a - 1e-10) | (u_pred > b + 1e-10)).sum().item()
    else:
        viol = 0

    return {
        "R_state": R_s.item() if isinstance(R_s, torch.Tensor) else R_s,
        "R_adjoint": R_a.item() if isinstance(R_a, torch.Tensor) else R_a,
        "R_gradient": R_g.item() if isinstance(R_g, torch.Tensor) else R_g,
        "violation": viol,
        "violation_pct": viol / max(n_total, 1) * 100,
    }


def constraint_violation(u_pred, a, b):
    """Count and percentage of constraint violations."""
    u = np.asarray(u_pred)
    a_val = np.asarray(a) if not isinstance(a, (int, float)) else a
    b_val = np.asarray(b) if not isinstance(b, (int, float)) else b
    n = u.size
    viol = int(((u < a_val - 1e-10) | (u > b_val + 1e-10)).sum())
    return {"count": viol, "pct": viol / n * 100}


def compute_all_metrics(y_pred, p_pred, f, yd, K_sp, M_sp, alpha, a, b,
                        y_ref=None, u_ref=None, p_ref=None):
    """Compute reference errors (when given) and KKT residuals in one call."""
    result = {}

    if y_ref is not None:
        result["rel_L2_y"] = relative_l2_error(
            torch.as_tensor(y_pred), torch.as_tensor(y_ref))
    if p_ref is not None:
        result["rel_L2_p"] = relative_l2_error(
            torch.as_tensor(p_pred), torch.as_tensor(p_ref))

    u_pred = torch.clamp(-torch.as_tensor(p_pred) / alpha,
                         a if a is not None else -float('inf'),
                         b if b is not None else float('inf'))
    if u_ref is not None:
        result["rel_L2_u"] = relative_l2_error(u_pred, torch.as_tensor(u_ref))
        result["rel_M_u"] = relative_m_norm_error(u_pred, torch.as_tensor(u_ref), M_sp)

    kkt = kkt_residual_linear(
        torch.as_tensor(y_pred), torch.as_tensor(p_pred),
        torch.as_tensor(f), torch.as_tensor(yd),
        K_sp, M_sp, alpha, a, b)
    result.update(kkt)

    return result


def batch_statistics(metric_list, keys=None):
    """Compute mean, std, min and max of each key over a list of metric dicts."""
    if keys is None and metric_list:
        keys = metric_list[0].keys()
    result = {}
    for k in keys:
        vals = [m[k] for m in metric_list if k in m]
        if vals:
            result[k] = {
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals)),
                "min": float(np.min(vals)),
                "max": float(np.max(vals)),
            }
    return result
