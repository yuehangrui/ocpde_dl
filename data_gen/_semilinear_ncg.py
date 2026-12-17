"""Semilinear unconstrained OCP labels by sparse KKT Newton.

min ½‖y − yd‖²_M + (α/2)‖u‖²_M  s.t.  K y + M(y³) = M u + fh  (nodal reaction).
The Jacobian H = K + 3·M·diag(y²) is generally nonsymmetric: state increments
use H and discrete adjoints use Hᵀ, both by sparse LU in float64 on CPU.
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dataclasses import dataclass
import numpy as np
import torch
from scipy import sparse
from scipy.sparse.linalg import splu
from fem.mesh import CoarsePartition, Mesh, initial_mesh
from fem.mg import MgTorch


def scipy_sparse(tensor):
    """Copy a PyTorch sparse matrix into a float64 SciPy CSC matrix."""
    tensor = tensor.to_sparse_coo().coalesce().detach().cpu()
    return (
        sparse.coo_matrix(
            (tensor.values().numpy(), tensor.indices().numpy()), shape=tensor.shape
        )
        .astype(np.float64)
        .tocsc()
    )


@dataclass
class OptimalSolution:
    """Discrete stationary solution and solver diagnostics."""

    state: np.ndarray
    control: np.ndarray
    adjoint: np.ndarray
    iterations: int
    state_relative_residual: float
    adjoint_relative_residual: float
    stationarity_relative_residual: float


class SemilinearFEM:
    """Reusable sparse direct solvers with an explicit discrete adjoint."""

    def __init__(self, stiffness, mass):
        self.stiffness = sparse.csc_matrix(stiffness, dtype=np.float64)
        self.mass = sparse.csc_matrix(mass, dtype=np.float64)
        if self.stiffness.shape != self.mass.shape:
            raise ValueError("Stiffness and mass dimensions must match")
        if any(
            sparse.linalg.norm(matrix - matrix.T) > 1e-12
            for matrix in [self.stiffness, self.mass]
        ):
            raise ValueError(
                "Stiffness and mass matrices must be symmetric"
            )
        self.reaction_mass = self.mass
        self.n_free = self.mass.shape[0]
        self._linear_kkt = {}

    @classmethod
    def from_hierarchy(cls, hierarchy):
        return cls(scipy_sparse(hierarchy.S_free), scipy_sparse(hierarchy.M_free))

    def state_jacobian(self, state):
        return self.stiffness + 3 * self.reaction_mass @ sparse.diags(np.asarray(state) ** 2)

    def mass_norm(self, values):
        return float(np.sqrt(max(values @ (self.mass @ values), 0)))

    def solve_state(
        self,
        forcing_load,
        control=None,
        initial=None,
        tolerance=1e-11,
        max_iterations=30,
    ):
        """Solve the state equation by damped Newton for a weak-form forcing_load."""
        rhs = np.asarray(forcing_load, dtype=np.float64).copy()
        if control is not None:
            rhs += self.mass @ np.asarray(control, dtype=np.float64)
        state = (
            np.zeros(self.n_free) if initial is None else np.array(initial, dtype=float)
        )
        scale = max(np.linalg.norm(rhs), 1e-12)
        for _ in range(max_iterations):
            residual = self.stiffness @ state + self.reaction_mass @ state**3 - rhs
            residual_norm = np.linalg.norm(residual)
            if residual_norm <= tolerance * scale + 1e-14:
                return state
            step = self.solve_linearized(state, -residual)
            step_size = 1.0
            for _ in range(24):
                trial = state + step_size * step
                trial_residual = self.stiffness @ trial + self.reaction_mass @ trial**3 - rhs
                if (
                    np.linalg.norm(trial_residual)
                    <= (1 - 1e-4 * step_size) * residual_norm
                ):
                    state = trial
                    break
                step_size *= 0.5
            else:
                raise RuntimeError("State Newton line search failed")
        raise RuntimeError("State Newton iteration budget exhausted")

    def solve_adjoint(self, state, desired):
        """Solve H(state).T*p=M*(state-desired) in float64."""
        return self.solve_linearized(state, self.mass @ (state - desired), transpose=True)

    def solve_linearized(self, state, rhs, transpose=False):
        """Solve one or many directional systems with a single factorization."""
        factor = splu(self.state_jacobian(state).tocsc())
        return factor.solve(
            np.asarray(rhs, dtype=np.float64), trans="T" if transpose else "N"
        )

    def objective_gradient(self, control, forcing_load, desired, alpha):
        """Return the objective, Euclidean gradient, state and physical adjoint."""
        state = self.solve_state(forcing_load, control)
        adjoint = self.solve_adjoint(state, desired)
        error = state - desired
        objective = 0.5 * (
            error @ (self.mass @ error) + alpha * control @ (self.mass @ control)
        )
        gradient = self.mass @ (alpha * control + adjoint)
        return float(objective), gradient, state, adjoint

    def solve_optimality(
        self, forcing_load, desired, alpha=1e-3, tolerance=1e-10, max_iterations=30
    ):
        """Solve the discrete KKT system by damped sparse Newton iterations.

        Control is eliminated as u=-p/alpha; the result is a stationary point, not
        necessarily a global minimum. Initial guesses come from a linear KKT
        factorization cached per alpha.
        """
        if alpha <= 0:
            raise ValueError("alpha must be positive")
        forcing_load = np.asarray(forcing_load, dtype=np.float64)
        desired_load = self.mass @ np.asarray(desired, dtype=np.float64)
        if alpha not in self._linear_kkt:
            matrix = sparse.bmat(
                [[self.stiffness, self.mass / alpha], [-self.mass, self.stiffness.T]],
                format="csc",
            )
            self._linear_kkt[alpha] = splu(matrix)
        solution = self._linear_kkt[alpha].solve(np.r_[forcing_load, -desired_load])
        state, adjoint = solution[: self.n_free], solution[self.n_free :]
        scale_state = max(np.linalg.norm(forcing_load), 1e-12)
        scale_adjoint = max(np.linalg.norm(desired_load), 1e-12)

        def residuals(y, p):
            state_residual = (
                self.stiffness @ y
                + self.reaction_mass @ y**3
                + self.mass @ p / alpha
                - forcing_load
            )
            adjoint_residual = (
                self.state_jacobian(y).T @ p - self.mass @ y + desired_load
            )
            return state_residual, adjoint_residual

        def merit(first, second):
            return (
                np.linalg.norm(first / scale_state) ** 2
                + np.linalg.norm(second / scale_adjoint) ** 2
            )

        for iteration in range(max_iterations + 1):
            state_residual, adjoint_residual = residuals(state, adjoint)
            state_relative = np.linalg.norm(state_residual) / scale_state
            adjoint_relative = np.linalg.norm(adjoint_residual) / scale_adjoint
            if max(state_relative, adjoint_relative) < tolerance:
                return OptimalSolution(
                    state,
                    -adjoint / alpha,
                    adjoint,
                    iteration,
                    float(state_relative),
                    float(adjoint_relative),
                    0.0,
                )
            if iteration == max_iterations:
                break
            jacobian = self.state_jacobian(state)
            lower_left = sparse.diags(6 * state * (self.reaction_mass.T @ adjoint)) - self.mass
            kkt = sparse.bmat(
                [[jacobian, self.mass / alpha], [lower_left, jacobian.T]], format="csc"
            )
            direction = splu(kkt).solve(-np.r_[state_residual, adjoint_residual])
            old_merit = merit(state_residual, adjoint_residual)
            step_size = 1.0
            for _ in range(24):
                next_state = state + step_size * direction[: self.n_free]
                next_adjoint = adjoint + step_size * direction[self.n_free :]
                if (
                    merit(*residuals(next_state, next_adjoint))
                    < (1 - 1e-4 * step_size) * old_merit
                ):
                    state, adjoint = next_state, next_adjoint
                    break
                step_size *= 0.5
            else:
                raise RuntimeError(
                    "KKT Newton line search failed"
                )
        raise RuntimeError(
            "KKT Newton iteration budget exhausted"
        )


def _build_grid_to_fem_mapping(discret_level=5):
    """Build mapping from 33×33 grid coords to FEM free DOF indices.

    Returns (nodes, free_idx, free_xy, free_grid_i, free_grid_j, M_full,
    free_dof_op); free_grid_i/j are the grid row/col of each of the 961 free DOFs.
    """
    mesh0 = initial_mesh(CoarsePartition(), Mesh())
    mg = MgTorch(mesh0, refinement_n=discret_level)
    free_dof_op = mg.freeDOF_op.coalesce()
    free_dof_indices = free_dof_op.indices()[1].unique().cpu().numpy()
    free_xy = mg.node[free_dof_indices, :]  # (961, 2)

    # Grid: 33×33 on [0,1]²
    grid_size = 33
    h = 1.0 / (grid_size - 1)
    # Map FEM coordinates → grid (i,j)
    free_grid_i = np.round(free_xy[:, 1] / h).astype(int)
    free_grid_j = np.round(free_xy[:, 0] / h).astype(int)

    assert free_grid_i.min() >= 1 and free_grid_i.max() <= grid_size - 2
    assert free_grid_j.min() >= 1 and free_grid_j.max() <= grid_size - 2

    # Build full nodal mass matrix for weak-form projection
    elem_0 = mg.elem - 1
    rows = torch.from_numpy(elem_0[:, :, None].repeat(3, axis=2).ravel())
    cols = torch.from_numpy(elem_0[:, None, :].repeat(3, axis=1).ravel())
    indices_full = torch.stack([rows, cols])

    device = mg.det_J.device
    det_J = mg.det_J.to(device)
    Me_ini = mg.Me_ini.to(device)
    dtype = torch.float64
    data_M = torch.outer(det_J / 2.0, Me_ini.reshape(-1)).reshape(-1)

    M_full = torch.sparse_coo_tensor(
        indices_full.to(device), data_M,
        size=(mg.node.shape[0], mg.node.shape[0]),
        dtype=dtype, device=device).coalesce()

    return (mg.node, free_dof_indices, free_xy,
            free_grid_i, free_grid_j, M_full, free_dof_op)


def generate_semilinear_chunk(
    f_data,
    yd_data,
    discret_level=5,
    alpha_reg=1e-3,
    ncg_max_iter=50,
    newton_max_iter=6,
    cg_max_iter=50,
    cg_tol=1e-8,
    device=None,
    verbose=True,
):
    """Generate discrete stationary labels from weak forcing loads.

    ``ncg_max_iter`` caps the KKT Newton iterations; ``newton_max_iter``,
    ``cg_max_iter``, ``cg_tol`` and ``device`` are ignored (sparse direct solves
    run on CPU in float64). A failed sample raises instead of becoming a label.
    """
    hierarchy = MgTorch(
        initial_mesh(CoarsePartition(), Mesh()), refinement_n=discret_level
    )
    solver = SemilinearFEM.from_hierarchy(hierarchy)
    if f_data.shape != yd_data.shape or f_data.shape[1] != solver.n_free:
        raise ValueError(
            "Data must contain one weak load and desired state per free DOF"
        )
    solutions = [
        solver.solve_optimality(
            forcing, desired, alpha_reg, max_iterations=ncg_max_iter
        )
        for forcing, desired in zip(f_data, yd_data)
    ]
    result = {
        name: np.asarray(
            [getattr(row, attribute) for row in solutions], dtype=np.float64
        )
        for name, attribute in [("y", "state"), ("u", "control"), ("p", "adjoint")]
    }
    result.update(
        grad_rel=np.array([row.stationarity_relative_residual for row in solutions]),
        state_residual=np.array([row.state_relative_residual for row in solutions]),
        adjoint_residual=np.array([row.adjoint_relative_residual for row in solutions]),
        n_converged=len(solutions),
        n_nan=0,
        solver="transpose_consistent_sparse_kkt_newton",
    )
    if verbose:
        print(
            f"Sparse KKT Newton: {len(solutions)} verified labels; "
            f"max state/adjoint residual={max(result['state_residual'].max(), result['adjoint_residual'].max()):.3e}"
        )
    return result
