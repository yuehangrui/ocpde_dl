"""Batched Conjugate Gradient with M-inner product support."""

import torch


class CGBatch:
    """Batched CG solver. All per-sample scalars (alpha, beta, ry, etc.)
    are tensors of shape (batch_size,) or broadcastable to (batch_size,).
    State vectors are tensors of shape (n, batch_size)."""

    def __init__(self, Afun, b, Op, pre_fun=None, initial=None, tol=1e-6, max_iter=20, debug=False):
        if max_iter < 1 or tol <= 0:
            raise ValueError("Positive iteration budget and tolerance are required")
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
        self.initial = initial if initial is not None else Op.zero

    def solve(self):
        B = self.b.shape[-1]
        device = self.b.device
        dtype = self.b.dtype

        x = self.initial
        r = self.vec_minus(self.b, self.Afun(x))
        y = self.pre_fun(r)
        p = self.scalar_vec_mult(1.0, y)
        ry = self.inner_prod(r, y)
        ini_residual = self.norm(r)
        tiny = torch.finfo(dtype).tiny
        active = ini_residual > 0
        iterations = torch.zeros(B, dtype=torch.int32, device=device)

        if not active.any():
            return x, -1, torch.zeros(B, dtype=torch.int32, device=device)

        for k in range(self.max_iter):
            Ap = self.Afun(p)
            pAp = self.inner_prod(p, Ap)
            if ((pAp <= 0) & active).any():
                raise ValueError("nonpositive CG curvature on an unconverged sample")
            alpha = torch.where(active, ry / pAp.clamp_min(tiny), torch.zeros_like(ry))
            x = self.add_vec(x, self.scalar_vec_mult(alpha, p))
            r_new = self.vec_minus(r, self.scalar_vec_mult(alpha, Ap))
            y_new = self.pre_fun(r_new)
            ry_old = ry
            ry = self.inner_prod(r_new, y_new)
            residual = self.norm(self.vec_minus(self.b, self.Afun(x)))
            relative = residual / ini_residual.clamp_min(tiny)
            newly_done = active & (relative <= self.tol)
            iterations[newly_done] = k + 1
            active = relative > self.tol

            if self.debug and k % 5 == 0:
                rel_res = relative
                print(f"  iter {k}: rel residual max={rel_res.max().item():.3e} min={rel_res.min().item():.3e}")

            if not active.any():
                return x, 1, iterations

            beta = torch.where(active, ry / ry_old.clamp_min(tiny), torch.zeros_like(ry))
            p = self.add_vec(y_new, self.scalar_vec_mult(beta, p))
            p = self.scalar_vec_mult(active.to(dtype), p)
            r = r_new
            y = y_new

        if self.debug:
            rel_res = self.norm(r) / ini_residual.clamp_min(tiny)
            print(f"  iter {self.max_iter - 1}: rel residual max={rel_res.max().item():.3e}")
        iterations[active] = self.max_iter
        return x, 0, iterations
