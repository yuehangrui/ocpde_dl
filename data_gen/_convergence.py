"""Per-sample convergence check for reference-solution generators.

With ``--strict``, the calling generator drops non-converged samples.
"""

import numpy as np

# Default convergence thresholds per problem type
THRESHOLDS = {
    "linear_uzawa": 1e-2,            # linear control-constrained OCP
    "semilinear_ncg": 1e-2,          # semilinear OCP
    "semilinear_newton": 1e-8,       # semilinear forward PDE
}


def check_convergence(grad_rel, threshold, label="", strict=False):
    """Return the per-sample pass mask ``grad_rel < threshold`` and a summary.

    Parameters
    ----------
    grad_rel : ndarray (n_samples,) — relative gradient norm per sample
    threshold : float               — convergence threshold
    label : str                     — for log messages
    strict : bool                   — if True, warn about failures

    Returns
    -------
    passed : ndarray (n_samples,) bool — True if converged
    summary : dict                     — counts and grad_rel statistics
    """
    passed = grad_rel < threshold
    n_total = len(grad_rel)
    n_good = passed.sum()
    n_bad = n_total - n_good

    summary = {
        "n_total": n_total,
        "n_good": int(n_good),
        "n_bad": int(n_bad),
        "grad_rel_median": float(np.median(grad_rel)),
        "grad_rel_max": float(grad_rel.max()),
        "threshold": threshold,
    }

    tag = f"[{label}] " if label else ""
    if n_bad == 0:
        print(f"  {tag}✓ ALL {n_total} converged (grad_rel < {threshold:.1e})")
    else:
        pct = n_bad / n_total * 100
        print(f"  {tag}⚠ {n_bad}/{n_total} ({pct:.1f}%) NOT converged "
              f"(median={summary['grad_rel_median']:.2e}, max={summary['grad_rel_max']:.2e})")
        if strict:
            print(f"  {tag}  → STRICT mode: excluding {n_bad} samples")

    return passed, summary
