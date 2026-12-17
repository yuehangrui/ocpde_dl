"""Batched restarted GMRES(m) with right preconditioning.

Solves  A * P^{-1} * z = b,  x = P^{-1} * z
for non-symmetric block-vector systems. Each sample independently tracks
its own Hessenberg matrix and Givens rotations.
"""

import torch


class GmresBatch:
    def __init__(self, Afun, b, Op, pre_fun=None, tol=1e-6, max_iter=50,
                 restart=30, debug=False):
        self.Afun = Afun
        self.b = b
        self.pre_fun = pre_fun if pre_fun is not None else lambda x: x
        self.tol = tol
        self.max_iter = max_iter
        self.restart = min(restart, max_iter)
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
        total_iter = 0
        ini_beta_global = None  # initial residual norm for convergence check

        while total_iter < self.max_iter:
            # Unpreconditioned residual r = b - A*x
            r = self.vec_minus(self.b, self.Afun(x))
            beta = self.norm(r)
            if ini_beta_global is None:
                ini_beta_global = beta.clone()

            if beta.max().item() < self.tol:
                return x, 1, torch.full((B,), total_iter, dtype=torch.int32, device=device)

            m = min(self.restart, self.max_iter - total_iter)

            # v_1 = r / beta  (Krylov basis for A*P^{-1})
            V = [self.scalar_vec_mult(1.0 / beta, r)]
            H_cols = []  # H_cols[j] = [h_{0,j}, ..., h_{j+1,j}] as (B,) tensors

            g = torch.zeros(m + 1, B, dtype=dtype, device=device)
            g[0] = beta

            cs_hist = []  # Givens cosine per step
            sn_hist = []  # Givens sine per step

            converged = torch.zeros(B, dtype=torch.bool, device=device)

            for j in range(m):
                # w = A * P^{-1} * v_j  (action of preconditioned operator)
                w = self.Afun(self.pre_fun(V[j]))

                # Modified Gram-Schmidt
                col = []
                for i in range(j + 1):
                    hij = self.inner_prod(w, V[i])
                    col.append(hij)
                    w = self.vec_minus(w, self.scalar_vec_mult(hij, V[i]))

                h_next = self.norm(w)
                col.append(h_next)
                H_cols.append(col)

                h_next_safe = h_next.clamp(min=1e-15)
                V.append(self.scalar_vec_mult(1.0 / h_next_safe, w))

                # Apply previous Givens rotations to column j
                for i in range(j):
                    cs = cs_hist[i]
                    sn = sn_hist[i]
                    h_i = H_cols[j][i]
                    h_i1 = H_cols[j][i + 1]
                    H_cols[j][i] = cs * h_i + sn * h_i1
                    H_cols[j][i + 1] = -sn * h_i + cs * h_i1

                # Form new Givens rotation to eliminate H[j+1,j]
                hj = H_cols[j][j]
                hj1 = H_cols[j][j + 1]
                denom = torch.sqrt(hj ** 2 + hj1 ** 2)
                cs_new = torch.where(denom > 1e-15, hj / denom, torch.ones_like(denom))
                sn_new = torch.where(denom > 1e-15, hj1 / denom, torch.zeros_like(denom))
                cs_hist.append(cs_new)
                sn_hist.append(sn_new)

                # Apply G_j to column j
                H_cols[j][j] = cs_new * hj + sn_new * hj1
                H_cols[j][j + 1] = -sn_new * hj + cs_new * hj1

                # Apply G_j to RHS g
                gj = g[j].clone()
                gj1 = g[j + 1].clone()
                g[j] = cs_new * gj + sn_new * gj1
                g[j + 1] = -sn_new * gj + cs_new * gj1

                # Residual estimate
                rel_res = torch.abs(g[j + 1]) / ini_beta_global

                if self.debug and j % 5 == 0:
                    print(f"  GMRES inner {j}: rel_res max={rel_res.max().item():.3e}")

                if rel_res.max().item() < self.tol:
                    m = j + 1
                    break

            # Back-substitution: R * y = g[0:m]
            y_coeffs = torch.zeros(m, B, dtype=dtype, device=device)
            for i in range(m - 1, -1, -1):
                s = g[i].clone()
                for j in range(i + 1, m):
                    s = s - H_cols[j][i] * y_coeffs[j]
                diag = H_cols[i][i].clone()
                y_coeffs[i] = s / diag.clamp(min=1e-15)

            # Correction: dx = P^{-1} * (sum y_j * v_j)
            dz = self.zero
            for j in range(m):
                dz = self.add_vec(dz, self.scalar_vec_mult(y_coeffs[j], V[j]))
            dx = self.pre_fun(dz)
            x = self.add_vec(x, dx)
            total_iter += m

            if self.debug:
                r_new = self.norm(self.vec_minus(self.b, self.Afun(x)))
                rel = r_new / ini_beta_global
                print(f"  GMRES restart done: total={total_iter}, "
                      f"rel_res max={rel.max().item():.3e}")

            if (self.norm(self.vec_minus(self.b, self.Afun(x))) / ini_beta_global).max().item() < self.tol:
                return x, 1, torch.full((B,), total_iter, dtype=torch.int32, device=device)

        return x, 0, torch.full((B,), total_iter, dtype=torch.int32, device=device)
