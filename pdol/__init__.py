"""PDOL: primal-dual method with operator-learning PDE surrogates.

``PrimalDual`` is the linear-quadratic case, ``PrimalDualNonlinear`` the
nonlinear-state version, whose adjoint operator takes the linearization point
as a second argument. The neural surrogates are FNOs from the ``iuzawa_net``
package; the experiments live in dl_experiments/sec3_constrained/pdol/.
"""

from pdol.solver import PrimalDual, PrimalDualNonlinear, step_sigma

__all__ = ["PrimalDual", "PrimalDualNonlinear", "step_sigma"]
