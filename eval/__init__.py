"""Evaluation metrics for PDE-constrained optimal control."""

from eval.metrics import (
    relative_l2_error,
    relative_m_norm_error,
    kkt_residual_linear,
    constraint_violation,
    compute_all_metrics,
)

__all__ = [
    "relative_l2_error",
    "relative_m_norm_error",
    "kkt_residual_linear",
    "constraint_violation",
    "compute_all_metrics",
]
