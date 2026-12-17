"""Training loop for PINN: Adam (10k) → L-BFGS (1k; 4k with unified_lbfgs).

Adam uses the full collocation set each iteration (deterministic loss).  For
large grids, pass a smaller adam_batch to switch to mini-batch training.
"""

import torch
from torch import nn

# Shared PINN budget (KKT, Direct and the ALM inner solves).
ADAM_UPDATES = 10_000
LBFGS_ITERATIONS = 4_000
LBFGS_SETTINGS = {
    "lr": 1.0,
    "history_size": 50,
    "tolerance_grad": 1e-7,
    "tolerance_change": 1e-9,
    "line_search_fn": "strong_wolfe",
}


class TrainPINN:
    """Two-stage training: Adam pre-training then L-BFGS refinement."""

    def __init__(self, model, quiet=False, unified_lbfgs=False):
        self.quiet = quiet
        self.model = model
        self.loss_fn = nn.MSELoss()
        self.optimizer_Adam = torch.optim.Adam(model.parameters(), lr=1e-3)
        self.epochs_Adam = 10000
        if unified_lbfgs:
            self.optimizer_BFGS = torch.optim.LBFGS(
                model.parameters(), max_iter=LBFGS_ITERATIONS, **LBFGS_SETTINGS)
        else:
            self.optimizer_BFGS = torch.optim.LBFGS(
                model.parameters(),
                lr=1.0,
                max_iter=1000,
                max_eval=None,
                tolerance_grad=1e-9,
                tolerance_change=1e-9,
                history_size=100,
                line_search_fn="strong_wolfe",
            )
        self.epochs_BFGS = 1

    def _closure(self, x, Ex, error_fun):
        self.optimizer_BFGS.zero_grad()
        Error = error_fun(x, Ex)
        loss = self.loss_fn(Error, torch.zeros_like(Error))
        loss.backward()
        return loss

    def train(self, x_full, Ex, error_fun, adam_batch=None, bfgs_batch=None):
        """Run the Adam and L-BFGS phases.

        Parameters
        ----------
        x_full : Tensor (N, d)  Full collocation grid.
        adam_batch : int or None
            Batch size for Adam.  None (default) → use ALL points.
            Pass an integer < N for stochastic mini-batch training.
        bfgs_batch : int or None
            Fixed subset size for BFGS.  None (default) → use ALL points.
        """
        n_total = x_full.shape[0]
        device = x_full.device

        adam_n = n_total if adam_batch is None else min(adam_batch, n_total)
        bfgs_n = n_total if bfgs_batch is None else min(bfgs_batch, n_total)

        for t in range(self.epochs_Adam):
            self.optimizer_Adam.zero_grad()

            if adam_n >= n_total:
                xb = x_full.detach().requires_grad_(True)
            else:
                idx = torch.randint(0, n_total, (adam_n,), device=device)
                xb = x_full[idx].detach().requires_grad_(True)

            error = error_fun(xb, Ex)
            loss = self.loss_fn(error, torch.zeros_like(error))
            loss.backward()
            self.optimizer_Adam.step()

            if not self.quiet and (t + 1) % max(1, self.epochs_Adam // 10) == 0:
                print(f"Adam  {t+1:5d}/{self.epochs_Adam}: loss={loss.item():.6e}")

        gen = torch.Generator(device=device).manual_seed(42)
        if bfgs_n >= n_total:
            x_bfgs = x_full.detach().requires_grad_(True)
        else:
            idx_bfgs = torch.randint(0, n_total, (bfgs_n,), device=device, generator=gen)
            x_bfgs = x_full[idx_bfgs].detach().requires_grad_(True)

        for t in range(self.epochs_BFGS):
            if not self.quiet:
                print(f"BFGS {t+1}/{self.epochs_BFGS} ...")
            self.optimizer_BFGS.step(
                lambda: self._closure(x_bfgs, Ex, error_fun)
            )

        final_error = error_fun(x_bfgs, Ex)
        final = (final_error ** 2).mean().detach()
        state = next(iter(self.optimizer_BFGS.state.values()), {})
        self.training_counts = {
            "actual_adam_updates": self.epochs_Adam,
            "actual_lbfgs_iterations": state.get("n_iter", 0),
            "actual_lbfgs_function_evaluations": state.get("func_evals", 0),
        }
        print(f"Training complete.  Final MSE: {final.item():.6e}")
