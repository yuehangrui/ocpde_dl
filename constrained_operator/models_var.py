"""Variable-bound operator learning models for control-constrained OCP.

The networks learn (f, yd, ua, ub) → (y, p̃), then u = clamp(-p̃/√α, ua, ub).

  DeepONet/FEDONet:      branches branch_ua, branch_ub, additive fusion
  MIMOONet/MIMO-FEDONet: one branch on [ua, ub] per output (branch_yc,
                         branch_pc), multiplicative fusion
  FNO:                   FNO2d with input channels (f, yd, ua, ub)
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                'neural_operator'))

import torch
import torch.nn as nn
import numpy as np


class VarDeepONet(nn.Module):
    """DeepONet with variable constraint bounds: (f, yd, ua, ub) → (y, p̃).

    Fusion: latent = branch_f(f) + branch_yd(yd) + branch_ua(ua) + branch_ub(ub)
    """

    def __init__(self, n_sensors, latent_dim=100,
                 branch_hidden=(128, 128, 128), trunk_hidden=(128, 128, 128),
                 alpha=1e-3):
        super().__init__()
        from deeponet import _Branch, _Trunk

        q = latent_dim
        self.branch_f  = _Branch(n_sensors, branch_hidden, q)
        self.branch_yd = _Branch(n_sensors, branch_hidden, q)
        self.branch_ua = _Branch(n_sensors, branch_hidden, q)
        self.branch_ub = _Branch(n_sensors, branch_hidden, q)
        self.trunk = _Trunk(trunk_hidden, q, out_dim=2)
        self.alpha = alpha

    def forward(self, f_s, yd_s, ua_s, ub_s, x):
        """Return (B, M, 2) — (y, p̃)."""
        b = (self.branch_f(f_s) + self.branch_yd(yd_s) +
             self.branch_ua(ua_s) + self.branch_ub(ub_s))
        t = self.trunk(x)  # (M, 2, q)
        out = torch.einsum('bq,mcq->bmc', b, t)
        # Hard Dirichlet BC for y
        xc, yc = x[:, 0], x[:, 1]
        out[:, :, 0] *= (xc * (1 - xc) * yc * (1 - yc)) * 16
        return out


class VarFEDONet(nn.Module):
    """FEDONet with variable constraint bounds: (f, yd, ua, ub) → (y, p̃)."""

    def __init__(self, n_sensors, latent_dim=100,
                 branch_hidden=(128, 128, 128), trunk_hidden=(128, 128, 128),
                 alpha=1e-3, n_freq=64, sigma=1.0):
        super().__init__()
        from deeponet import _Branch, _FEDONetTrunk

        q = latent_dim
        self.branch_f  = _Branch(n_sensors, branch_hidden, q)
        self.branch_yd = _Branch(n_sensors, branch_hidden, q)
        self.branch_ua = _Branch(n_sensors, branch_hidden, q)
        self.branch_ub = _Branch(n_sensors, branch_hidden, q)
        self.trunk = _FEDONetTrunk(trunk_hidden, q, out_dim=2,
                                   n_freq=n_freq, sigma=sigma)
        self.alpha = alpha

    def forward(self, f_s, yd_s, ua_s, ub_s, x):
        b = (self.branch_f(f_s) + self.branch_yd(yd_s) +
             self.branch_ua(ua_s) + self.branch_ub(ub_s))
        t = self.trunk(x)
        out = torch.einsum('bq,mcq->bmc', b, t)
        xc, yc = x[:, 0], x[:, 1]
        out[:, :, 0] *= (xc * (1 - xc) * yc * (1 - yc)) * 16
        return out


class VarMIMOONet(nn.Module):
    """MIMOONet with variable constraint bounds: (f, yd, ua, ub) → (y, p̃).

    The constraint branches branch_yc and branch_pc take the concatenated
    [ua, ub]. Multiplicative fusion:
      b_y = branch_yf(f) * branch_yd(yd) * branch_yc(ua, ub)
      b_p = branch_pf(f) * branch_pd(yd) * branch_pc(ua, ub)
    """

    def __init__(self, n_sensors, latent_dim=100,
                 branch_hidden=(128, 128, 128), trunk_hidden=(128, 128, 128),
                 alpha=1e-3):
        super().__init__()
        from deeponet import _Branch, _Trunk

        q = latent_dim
        self.branch_yf = _Branch(n_sensors, branch_hidden, q)
        self.branch_yd = _Branch(n_sensors, branch_hidden, q)
        self.branch_pf = _Branch(n_sensors, branch_hidden, q)
        self.branch_pd = _Branch(n_sensors, branch_hidden, q)
        self.branch_yc = _Branch(2 * n_sensors, branch_hidden, q)
        self.branch_pc = _Branch(2 * n_sensors, branch_hidden, q)
        self.trunk = _Trunk(trunk_hidden, q, out_dim=1)
        self.alpha = alpha

    def forward(self, f_s, yd_s, ua_s, ub_s, x):
        c_s = torch.cat([ua_s, ub_s], dim=-1)  # (B, 2*n_sensors)

        b_y = (self.branch_yf(f_s) * self.branch_yd(yd_s) *
               self.branch_yc(c_s))
        b_p = (self.branch_pf(f_s) * self.branch_pd(yd_s) *
               self.branch_pc(c_s))

        t = self.trunk(x).squeeze(1)  # (M, q)

        y_out = torch.einsum('bq,mq->bm', b_y, t)
        p_out = torch.einsum('bq,mq->bm', b_p, t)
        out = torch.stack([y_out, p_out], dim=-1)

        xc, yc = x[:, 0], x[:, 1]
        out[:, :, 0] *= (xc * (1 - xc) * yc * (1 - yc)) * 16
        return out


class VarMIMOFEDONet(nn.Module):
    """MIMO-FEDONet with variable constraint bounds."""

    def __init__(self, n_sensors, latent_dim=100,
                 branch_hidden=(128, 128, 128), trunk_hidden=(128, 128, 128),
                 alpha=1e-3, n_freq=64, sigma=1.0):
        super().__init__()
        from deeponet import _Branch, _FEDONetTrunk

        q = latent_dim
        self.branch_yf = _Branch(n_sensors, branch_hidden, q)
        self.branch_yd = _Branch(n_sensors, branch_hidden, q)
        self.branch_pf = _Branch(n_sensors, branch_hidden, q)
        self.branch_pd = _Branch(n_sensors, branch_hidden, q)
        self.branch_yc = _Branch(2 * n_sensors, branch_hidden, q)
        self.branch_pc = _Branch(2 * n_sensors, branch_hidden, q)
        self.trunk = _FEDONetTrunk(trunk_hidden, q, out_dim=1,
                                   n_freq=n_freq, sigma=sigma)
        self.alpha = alpha

    def forward(self, f_s, yd_s, ua_s, ub_s, x):
        c_s = torch.cat([ua_s, ub_s], dim=-1)
        b_y = (self.branch_yf(f_s) * self.branch_yd(yd_s) *
               self.branch_yc(c_s))
        b_p = (self.branch_pf(f_s) * self.branch_pd(yd_s) *
               self.branch_pc(c_s))
        t = self.trunk(x).squeeze(1)
        y_out = torch.einsum('bq,mq->bm', b_y, t)
        p_out = torch.einsum('bq,mq->bm', b_p, t)
        out = torch.stack([y_out, p_out], dim=-1)
        xc, yc = x[:, 0], x[:, 1]
        out[:, :, 0] *= (xc * (1 - xc) * yc * (1 - yc)) * 16
        return out


def _smoke():
    print("Variable-bounds models smoke test...")
    B, M, q = 4, 1089, 56
    f = torch.randn(B, M); yd = torch.randn(B, M)
    ua = torch.randn(B, M) * 5 - 10
    ub = torch.randn(B, M) * 5 + 5
    x = torch.rand(M, 2)

    for name, cls in [
        ("VarDeepONet", VarDeepONet),
        ("VarFEDONet", VarFEDONet),
        ("VarMIMOONet", VarMIMOONet),
        ("VarMIMOFEDONet", VarMIMOFEDONet),
    ]:
        m = cls(M, latent_dim=q, branch_hidden=[128, 128], trunk_hidden=[128, 128])
        out = m(f, yd, ua, ub, x)
        n_p = sum(p.numel() for p in m.parameters())
        print(f"  {name:<20s}: {str(out.shape):>15s}  params={n_p:>10,}  ✓")
    print("Done!\n")


if __name__ == "__main__":
    _smoke()
