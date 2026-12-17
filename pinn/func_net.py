"""Neural network modules for PINN-based optimal control.

Default architecture: 6 hidden layers x 64 neurons (Tanh) for both
spatial (2D elliptic) and space-time (3D parabolic) problems.

``hard_constraint(Ex)`` wraps the raw network outputs with boundary/time
factors so that the conditions hold exactly.

Two PINN variants are supported:
  - KKT:     parametrises (y, p̃) with u = -p̃ hard-wired
  - Direct:  parametrises (y, u) and minimises PDE residual + J
"""

import torch
from torch import nn


def _mlp(in_dim: int, hidden_dim: int = 64, n_layers: int = 6, out_dim: int = 1):
    """Build n_layers (Linear+Tanh) hidden layers and a Linear(hidden->out)."""
    layers = [nn.Linear(in_dim, hidden_dim), nn.Tanh()]
    for _ in range(n_layers - 1):
        layers.extend([nn.Linear(hidden_dim, hidden_dim), nn.Tanh()])
    layers.append(nn.Linear(hidden_dim, out_dim))
    return nn.Sequential(*layers)


class Space2dNN(nn.Module):
    """Dual-network for elliptic OCP:  y(x) and p̃(x) = p(x)/α.

    After ``hard_constraint(Ex)``, y|∂Ω = p̃|∂Ω = 0 hold exactly via a
    boundary factor that vanishes on ∂Ω.
    """

    def __init__(self, hidden_dim: int = 64, n_layers: int = 6):
        super().__init__()
        self.y_layer = _mlp(2, hidden_dim, n_layers, 1)
        self.p_layer = _mlp(2, hidden_dim, n_layers, 1)
        # default: raw NN output (no BC enforcement)
        self.y = lambda x: self.y_layer(x)
        self.p = lambda x: self.p_layer(x)    # "p" here stores p̃

    def hard_constraint(self, Ex):
        """Enforce y|∂Ω = p̃|∂Ω = 0 via factor(x)."""
        factor = lambda x: (
            (x[:, :1] - Ex.a) * (Ex.b - x[:, :1])
            * (x[:, 1:2] - Ex.c) * (Ex.d - x[:, 1:2])
        ) * 16.0
        self.y = lambda x: factor(x) * self.y_layer(x)
        self.p = lambda x: factor(x) * self.p_layer(x)

    def laplace(self, f_val, x):
        """Δf = ∂²f/∂x₁² + ∂²f/∂x₂² via double autograd."""
        df = torch.autograd.grad(
            f_val, x,
            grad_outputs=torch.ones_like(f_val),
            create_graph=True,
        )[0]
        d2f_x1 = torch.autograd.grad(
            df[:, :1], x,
            grad_outputs=torch.ones_like(df[:, :1]),
            create_graph=True,
        )[0][:, :1]
        d2f_x2 = torch.autograd.grad(
            df[:, 1:2], x,
            grad_outputs=torch.ones_like(df[:, 1:2]),
            create_graph=True,
        )[0][:, 1:2]
        return d2f_x1 + d2f_x2


class Space2dxTimeNN(nn.Module):
    """Dual-network for parabolic OCP:  y(x,t) and p̃(x,t) = p(x,t)/α.

    After ``hard_constraint(Ex)`` is called:
      - y|∂Ω = 0   (spatial boundary)
      - y|t=t₀ = y₀ (initial condition)
      - p̃|∂Ω = 0   (spatial boundary)
      - p̃|t=T = 0   (terminal condition)
    """

    def __init__(self, hidden_dim: int = 64, n_layers: int = 6):
        super().__init__()
        self.y_layer = _mlp(3, hidden_dim, n_layers, 1)
        self.p_layer = _mlp(3, hidden_dim, n_layers, 1)
        self.y = lambda x: self.y_layer(x)
        self.p = lambda x: self.p_layer(x)    # "p" here stores p̃

    def hard_constraint(self, Ex):
        """Enforce all boundary/initial/terminal conditions."""
        factor = lambda x: (
            (x[:, :1] - Ex.a) * (Ex.b - x[:, :1])
            * (x[:, 1:2] - Ex.c) * (Ex.d - x[:, 1:2])
        ) * 16.0

        self.y = lambda x: (
            factor(x) * self.y_layer(x) * (x[:, 2:3] - Ex.t0) * 2.0
            + Ex.y_ini_fun(x).reshape(-1, 1)
        )
        self.p = lambda x: (
            factor(x) * self.p_layer(x) * (Ex.t1 - x[:, 2:3]) * 2.0
        )

    def laplace_partial_t(self, f_val, x):
        """Return (Δf, ∂f/∂t) via double autograd."""
        df = torch.autograd.grad(
            f_val, x,
            grad_outputs=torch.ones_like(f_val),
            create_graph=True,
        )[0]
        d2f_x1 = torch.autograd.grad(
            df[:, :1], x,
            grad_outputs=torch.ones_like(df[:, :1]),
            create_graph=True,
        )[0][:, :1]
        d2f_x2 = torch.autograd.grad(
            df[:, 1:2], x,
            grad_outputs=torch.ones_like(df[:, 1:2]),
            create_graph=True,
        )[0][:, 1:2]
        laplace = d2f_x1 + d2f_x2
        partial_t = df[:, 2:3]
        return laplace, partial_t


class Space2dNN_Direct(nn.Module):
    """Dual-network for elliptic OCP (Direct PINN):  y(x), u(x).

    After ``hard_constraint(Ex)``, the Dirichlet BC y|∂Ω = 0 is
    enforced exactly.  The control u is unconstrained (L² control).
    """

    def __init__(self, hidden_dim: int = 64, n_layers: int = 6):
        super().__init__()
        self.y_layer = _mlp(2, hidden_dim, n_layers, 1)
        self.u_layer = _mlp(2, hidden_dim, n_layers, 1)
        # default: raw NN output (no BC enforcement)
        self.y = lambda x: self.y_layer(x)
        self.u = lambda x: self.u_layer(x)

    def hard_constraint(self, Ex):
        """Enforce y|∂Ω = 0 via boundary factor.  u stays unconstrained."""
        factor = lambda x: (
            (x[:, :1] - Ex.a) * (Ex.b - x[:, :1])
            * (x[:, 1:2] - Ex.c) * (Ex.d - x[:, 1:2])
        ) * 16.0
        self.y = lambda x: factor(x) * self.y_layer(x)

    def laplace(self, f_val, x):
        """Δf = ∂²f/∂x₁² + ∂²f/∂x₂² via double autograd."""
        df = torch.autograd.grad(
            f_val, x,
            grad_outputs=torch.ones_like(f_val),
            create_graph=True,
        )[0]
        d2f_x1 = torch.autograd.grad(
            df[:, :1], x,
            grad_outputs=torch.ones_like(df[:, :1]),
            create_graph=True,
        )[0][:, :1]
        d2f_x2 = torch.autograd.grad(
            df[:, 1:2], x,
            grad_outputs=torch.ones_like(df[:, 1:2]),
            create_graph=True,
        )[0][:, 1:2]
        return d2f_x1 + d2f_x2


class Space2dxTimeNN_Direct(nn.Module):
    """Dual-network for parabolic OCP (Direct PINN):  y(x,t), u(x,t).

    After ``hard_constraint(Ex)``:
      - y|∂Ω = 0   (spatial boundary)
      - y|t=t₀ = y₀ (initial condition)
      - u is unconstrained (no BC/IC/terminal condition)
    """

    def __init__(self, hidden_dim: int = 64, n_layers: int = 6):
        super().__init__()
        self.y_layer = _mlp(3, hidden_dim, n_layers, 1)
        self.u_layer = _mlp(3, hidden_dim, n_layers, 1)
        self.y = lambda x: self.y_layer(x)
        self.u = lambda x: self.u_layer(x)

    def hard_constraint(self, Ex):
        """Enforce spatial BC + initial condition on y.  u stays free."""
        factor = lambda x: (
            (x[:, :1] - Ex.a) * (Ex.b - x[:, :1])
            * (x[:, 1:2] - Ex.c) * (Ex.d - x[:, 1:2])
        ) * 16.0

        self.y = lambda x: (
            factor(x) * self.y_layer(x) * (x[:, 2:3] - Ex.t0) * 2.0
            + Ex.y_ini_fun(x).reshape(-1, 1)
        )

    def laplace_partial_t(self, f_val, x):
        """Return (Δf, ∂f/∂t) via double autograd."""
        df = torch.autograd.grad(
            f_val, x,
            grad_outputs=torch.ones_like(f_val),
            create_graph=True,
        )[0]
        d2f_x1 = torch.autograd.grad(
            df[:, :1], x,
            grad_outputs=torch.ones_like(df[:, :1]),
            create_graph=True,
        )[0][:, :1]
        d2f_x2 = torch.autograd.grad(
            df[:, 1:2], x,
            grad_outputs=torch.ones_like(df[:, 1:2]),
            create_graph=True,
        )[0][:, 1:2]
        laplace = d2f_x1 + d2f_x2
        partial_t = df[:, 2:3]
        return laplace, partial_t
