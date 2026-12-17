"""Batched MINRES solver for symmetric (possibly indefinite) systems."""

import torch


class MinresBatch:
    """Batched MINRES solver. All per-sample scalars (alpha, beta, cs, sn, etc.)
    are tensors of shape (batch_size,) or broadcastable to (batch_size,).
    Block vectors are lists of 3 tensors of shape (n, batch_size)."""

    def __init__(self, Afun, b, Op, pre_fun=None, tol=1e-6, max_iter=50, debug=False):
        self.Afun = Afun
        self.b = b
        self.pre_fun = pre_fun if pre_fun is not None else lambda x: x
        self.tol = tol
        self.max_iter = max_iter
        self.debug = debug
        self.inner_prod = Op.inner_product
        self.add_vec = Op.add_vec
        self.vec_minus = Op.vec_minus
        self.norm = Op.norm
        self.scalar_vec_mult = Op.scalar_vec_mult
        self.zero = Op.zero

    def solve(self):
        B = self.b[0].shape[-1]
        device = self.b[0].device
        dtype = self.b[0].dtype

        x = self.zero
        r = self.vec_minus(self.b, self.Afun(x))
        Pre_r = self.pre_fun(r)
        beta1 = torch.sqrt(self.inner_prod(r, Pre_r))

        if beta1.max().item() < self.tol:
            return x, -1, torch.zeros(B, dtype=torch.int32)

        beta = beta1
        dbar = torch.zeros(B, dtype=dtype, device=device)
        epsln = torch.zeros(B, dtype=dtype, device=device)
        cs = torch.full((B,), -1.0, dtype=dtype, device=device)
        sn = torch.zeros(B, dtype=dtype, device=device)
        phibar = beta1

        w = self.zero
        w2 = self.zero
        v = self.scalar_vec_mult(1.0 / beta, r)
        z = self.scalar_vec_mult(1.0 / beta, Pre_r)

        for k in range(self.max_iter):
            if k == 0:
                q = self.Afun(z)
            else:
                q = self.vec_minus(
                    self.Afun(z),
                    self.scalar_vec_mult(beta, v_old),
                )
            alpha = self.inner_prod(z, q)
            q = self.vec_minus(q, self.scalar_vec_mult(alpha, v))
            g = self.pre_fun(q)
            beta_old = beta
            beta = torch.sqrt(self.inner_prod(q, g))

            z_old = z
            z = self.scalar_vec_mult(1.0 / beta, g)
            v_old = v
            v = self.scalar_vec_mult(1.0 / beta, q)

            oldeps = epsln
            delta = cs * dbar + sn * alpha
            gbar = sn * dbar - cs * alpha
            epsln = sn * beta
            dbar = -cs * beta
            gamma = torch.sqrt(gbar ** 2 + beta ** 2)
            cs = gbar / gamma
            sn = beta / gamma
            phi = cs * phibar
            phibar = sn * phibar
            denom = 1.0 / gamma

            w1 = w2
            w2 = w
            tmp1 = self.scalar_vec_mult(-oldeps, w1)
            tmp2 = self.scalar_vec_mult(-delta, w2)
            tmp3 = self.add_vec(z_old, self.add_vec(tmp1, tmp2))
            w = self.scalar_vec_mult(denom, tmp3)
            x = self.add_vec(x, self.scalar_vec_mult(phi, w))

            current_residual = torch.abs(phibar) / beta1
            if k % 5 == 0 and self.debug:
                res = current_residual
                print(f"  iter {k}: residual max={res.max().item():.3e} min={res.min().item():.3e}")
            if current_residual.max().item() < self.tol:
                return x, 1, torch.full((B,), k, dtype=torch.int32)

        if self.debug:
            print(f"  iter {self.max_iter - 1}: residual max={current_residual.max().item():.3e}")
        return x, 0, torch.full((B,), self.max_iter, dtype=torch.int32)
