"""Batched Krylov subspace solvers and optimizers.

Provides torch-native batched CG, MINRES, GMRES, NCG, and L-BFGS,
all operating on tensors of shape ``(n, batch_size)`` for simultaneous
solution of multiple independent problem instances on GPU.
"""

from .cg import CGBatch
from .minres import MinresBatch
from .gmres import GmresBatch
from .optim import NCGSolver, LBFGSSolver

__all__ = [
    "CGBatch",
    "MinresBatch",
    "GmresBatch",
    "NCGSolver",
    "LBFGSSolver",
]
