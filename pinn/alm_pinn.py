r"""ALM-hPINN: augmented Lagrangian method with hard-constrained PINNs.

  1. Hard BC: y = φ(x)·N_y(x),  φ|∂Ω ≡ 0
  2. Parametrization (y_net, u_net),  u ∈ L² (no BC)
  3. ALM loss:  L(θ; λ, μ) = J + μ·mean(F²) + mean(λ·F)
  4. Capped geometric penalty growth:  μᵏ = min(β·μᵏ⁻¹, μ_max)
  5. Multiplier update:  λᵏ = λᵏ⁻¹ + 2·μᵏ⁻¹·F(θᵏ⁻¹)   [uses the old μᵏ⁻¹]
  6. Warm-start inner optimisation: Adam from θᵏ⁻¹
  7. Stopping: sqrt(mean(F²)) < tol

At a KKT point λ = αu = −p, with p the adjoint.
"""

from __future__ import annotations

import hashlib, json, math, os, platform, sys, time, traceback
from datetime import datetime, timezone
from pathlib import Path

# Allow imports from pinn/ whether run directly or imported as a submodule.
_srcdir = os.path.dirname(os.path.abspath(__file__))
if _srcdir not in sys.path:
    sys.path.insert(0, _srcdir)

import torch
from torch import nn

from func_net import _mlp
from train import ADAM_UPDATES, LBFGS_ITERATIONS, LBFGS_SETTINGS


class ALMhPINN2d(nn.Module):
    r"""ALM-hPINN for 2D elliptic optimal control.

    ``y_net(x₁, x₂)`` is the state with hard Dirichlet BC, ``u_net(x₁, x₂)`` the
    control (u ∈ L², no BC).  The constraint is E = -Δy - u - f, or
    E = -Δy + y³ - u - f when ``nonlinear``.
    """

    def __init__(self, hidden_dim=64, n_layers=6, alpha=1e-3,
                 nonlinear=False):
        super().__init__()
        self.y_net = _mlp(2, hidden_dim, n_layers, 1)
        self.u_net = _mlp(2, hidden_dim, n_layers, 1)
        self.alpha = alpha
        self.nonlinear = nonlinear
        self._constrained = False

    def hard_constraint(self, Ex):
        factor = lambda x: (
            (x[:, :1] - Ex.a) * (Ex.b - x[:, :1])
            * (x[:, 1:2] - Ex.c) * (Ex.d - x[:, 1:2])
        ) * 16.0
        self._y_raw = lambda x: self.y_net(x)
        self.y = lambda x: factor(x) * self._y_raw(x)
        self._constrained = True

    def laplace(self, f, x):
        df = torch.autograd.grad(
            f, x, grad_outputs=torch.ones_like(f), create_graph=True)[0]
        d2f_x1 = torch.autograd.grad(
            df[:, :1], x,
            grad_outputs=torch.ones_like(df[:, :1]),
            create_graph=True)[0][:, :1]
        d2f_x2 = torch.autograd.grad(
            df[:, 1:2], x,
            grad_outputs=torch.ones_like(df[:, 1:2]),
            create_graph=True)[0][:, 1:2]
        return d2f_x1 + d2f_x2

    def pde_residual(self, x, f_val):
        r"""E = -Δy + [y³] - u - f."""
        y_pred = self.y(x)
        u_pred = self.u_net(x)
        lap_y = self.laplace(y_pred, x)
        f_val = f_val.view(-1, 1) if f_val.ndim == 1 else f_val
        if self.nonlinear:
            return -lap_y + y_pred ** 3 - u_pred - f_val
        else:
            return -lap_y - u_pred - f_val

    def objective(self, x, yd_val):
        r"""J = ½||y - yd||² + α/2·||u||²."""
        y_pred = self.y(x)
        u_pred = self.u_net(x)
        ydv = yd_val.view(-1, 1) if yd_val.ndim == 1 else yd_val
        j_data = 0.5 * ((y_pred - ydv) ** 2).mean()
        j_reg = 0.5 * self.alpha * (u_pred ** 2).mean()
        return j_data + j_reg

    def alm_loss(self, x, f_val, yd_val, lambda_pde, mu):
        r"""L(θ; λ, μ) = J + μ·mean(F²) + mean(λ·F)."""
        F = self.pde_residual(x, f_val)               # (N, 1)
        obj = self.objective(x, yd_val)
        L_F = (F ** 2).mean()
        lagrangian = (lambda_pde * F).mean()
        return obj + mu * L_F + lagrangian

    def diagnostics(self, x, f_val, yd_val):
        E = self.pde_residual(x, f_val)              # needs grad for laplace
        with torch.no_grad():
            obj = self.objective(x, yd_val)
        return {
            'obj': obj.item(),
            'pde_rms': E.pow(2).mean().sqrt().item(),
            'pde_max': E.abs().max().item(),
        }

    @torch.no_grad()
    def predict(self, x):
        return self.y(x), self.u_net(x)


class ALMhPINN3d(nn.Module):
    r"""ALM-hPINN for 3D space-time parabolic optimal control.

    ``y_net(x₁, x₂, t)`` is the state with hard BC and IC, ``u_net(x₁, x₂, t)``
    the control (u ∈ L², no BC).  The constraint is E = ∂_t y - Δy - u - f, or
    E = ∂_t y - Δy + R(y) - u - f when ``nonlinear``.
    """

    def __init__(self, hidden_dim=64, n_layers=6, alpha=1e-3,
                 nonlinear=False):
        super().__init__()
        self.y_net = _mlp(3, hidden_dim, n_layers, 1)
        self.u_net = _mlp(3, hidden_dim, n_layers, 1)
        self.alpha = alpha
        self.nonlinear = nonlinear
        self._constrained = False

    def hard_constraint(self, Ex):
        factor = lambda x: (
            (x[:, :1] - Ex.a) * (Ex.b - x[:, :1])
            * (x[:, 1:2] - Ex.c) * (Ex.d - x[:, 1:2])
        ) * 16.0
        # y|∂Ω = 0,  y|t=t₀ = y₀
        self.y = lambda x: (
            factor(x) * self.y_net(x) * (x[:, 2:3] - Ex.t0) * 2.0
            + Ex.y_ini_fun(x).reshape(-1, 1)
        )
        self._constrained = True

    def laplace_partial_t(self, f, x):
        df = torch.autograd.grad(
            f, x, grad_outputs=torch.ones_like(f), create_graph=True)[0]
        d2f_x1 = torch.autograd.grad(
            df[:, :1], x,
            grad_outputs=torch.ones_like(df[:, :1]),
            create_graph=True)[0][:, :1]
        d2f_x2 = torch.autograd.grad(
            df[:, 1:2], x,
            grad_outputs=torch.ones_like(df[:, 1:2]),
            create_graph=True)[0][:, 1:2]
        return d2f_x1 + d2f_x2, df[:, 2:3]

    def pde_residual(self, x, f_val):
        r"""E = ∂_t y - Δy + [R(y)] - u - f."""
        y_pred = self.y(x)
        u_pred = self.u_net(x)
        y_xx, y_t = self.laplace_partial_t(y_pred, x)
        f_val = f_val.view(-1, 1) if f_val.ndim == 1 else f_val
        if self.nonlinear:
            R = y_pred * (y_pred - 0.25) * (y_pred + 1.0)
            return y_t - y_xx + R - f_val - u_pred
        else:
            return y_t - y_xx - f_val - u_pred

    def objective(self, x, yd_val):
        r"""J = ½||y - yd||² + α/2·||u||²."""
        y_pred = self.y(x)
        u_pred = self.u_net(x)
        ydv = yd_val.view(-1, 1) if yd_val.ndim == 1 else yd_val
        j_data = 0.5 * ((y_pred - ydv) ** 2).mean()
        j_reg = 0.5 * self.alpha * (u_pred ** 2).mean()
        return j_data + j_reg

    def alm_loss(self, x, f_val, yd_val, lambda_pde, mu):
        r"""L(θ; λ, μ) = J + μ·mean(F²) + mean(λ·F)."""
        F = self.pde_residual(x, f_val)               # (N, 1)
        obj = self.objective(x, yd_val)
        L_F = (F ** 2).mean()
        lagrangian = (lambda_pde * F).mean()
        return obj + mu * L_F + lagrangian

    def diagnostics(self, x, f_val, yd_val):
        E = self.pde_residual(x, f_val)              # needs grad for laplace
        with torch.no_grad():
            obj = self.objective(x, yd_val)
        return {
            'obj': obj.item(),
            'pde_rms': E.pow(2).mean().sqrt().item(),
            'pde_max': E.abs().max().item(),
        }

    @torch.no_grad()
    def predict(self, x):
        return self.y(x), self.u_net(x)


def train_alm(model, f_fun, yd_fun, Ex,
              n_colloc=5000, n_test=2000,
              mu_init=0.01, beta_growth=1.0, mu_max=None,
              n_outer=15, n_inner=2000,
              lr_adam=1e-3,
              tol_pde=1e-4, verbose=True,
              record_callback=None, lbfgs_steps=0, unified_budget=False):
    r"""Train an ALM-hPINN.

    Algorithm
    ---------
      θ⁰ ← argmin L(θ; λ⁰=0, μ⁰)              # from random init

      for k = 1, 2, …, n_outer:
          F ← F(θᵏ⁻¹)
          λᵏ ← λᵏ⁻¹ + 2·μᵏ⁻¹ · F              # old μᵏ⁻¹
          μᵏ ← min(β_growth · μᵏ⁻¹, μ_max)
          θᵏ ← argmin L(θ; λᵏ, μᵏ)            # warm start from θᵏ⁻¹
          if sqrt(mean(F²)) < tol_pde: break

    λ must use μᵏ⁻¹: using μᵏ overshoots the dual step by β.  μ is fixed by
    default (``beta_growth=1``): F contains Δy, so a growing μ buries the
    objective gradient and ALM converges to a feasible, non-optimal point.

    Parameters
    ----------
    model : ALMhPINN2d | ALMhPINN3d
    f_fun, yd_fun : callable  (x) → Tensor
    Ex : problem object
    mu_init : float           μ⁰, initial penalty coefficient
    beta_growth : float        β ≥ 1, penalty growth factor
    mu_max : float or None     cap on μ (None → uncapped)
    n_outer : int              max ALM outer iterations
    n_inner : int              Adam iterations per inner solve
    lr_adam : float            Adam learning rate
    tol_pde : float            PDE residual convergence tolerance
    verbose : bool
    record_callback : callable or None   receives the diagnostics of every inner solve
    lbfgs_steps : int          L-BFGS iterations after Adam in each inner solve
    unified_budget : bool      every inner solve uses the unified PINN budget
                               (ADAM_UPDATES Adam + LBFGS_ITERATIONS L-BFGS)
    """
    if not model._constrained:
        model.hard_constraint(Ex)

    device = next(model.parameters()).device
    history = []
    mu = mu_init

    from domain import Space2d, Space2dxTime
    is_spacetime = hasattr(Ex, 't0') and hasattr(Ex, 't1')
    space = Space2d(Ex.a, Ex.b, Ex.c, Ex.d)

    if is_spacetime:
        st_domain = Space2dxTime(space, Ex.t0, Ex.t1)
        n_t = max(10, int(math.sqrt(n_colloc / 4)))
        n_s = max(50, n_colloc // n_t)
        x_col = st_domain.random_points(n_s, n_t).to(device)
        n_tt = max(5, int(math.sqrt(n_test / 4)))
        n_st = max(20, n_test // n_tt)
        x_test = st_domain.random_points(n_st, n_tt).to(device)
    else:
        n_side = max(10, int(math.sqrt(n_colloc)))
        x_col = space.random_points(n_side * n_side).to(device)
        n_side_t = max(5, int(math.sqrt(n_test)))
        x_test = space.random_points(n_side_t * n_side_t).to(device)

    f_col = f_fun(x_col);   yd_col = yd_fun(x_col)
    f_test = f_fun(x_test); yd_test = yd_fun(x_test)
    n_col = x_col.shape[0]

    lambda_pde = torch.zeros(n_col, 1, dtype=torch.float32, device=device)

    def _test_diag():
        x_t = x_test.detach().requires_grad_(True)
        return model.diagnostics(x_t, f_test, yd_test)

    def _inner_train():
        adam_steps, bfgs_steps = ((ADAM_UPDATES, LBFGS_ITERATIONS)
                                  if unified_budget else (n_inner, lbfgs_steps))
        opt = torch.optim.Adam(model.parameters(), lr=lr_adam)
        x_full = x_col.detach().requires_grad_(True)
        for _ in range(adam_steps):
            opt.zero_grad()
            loss = model.alm_loss(x_full, f_col, yd_col, lambda_pde, mu)
            loss.backward()
            opt.step()
        state = {}
        if bfgs_steps:
            opt_bfgs = torch.optim.LBFGS(
                model.parameters(),
                max_iter=bfgs_steps,
                **(LBFGS_SETTINGS if unified_budget else {
                    "lr": 1.0, "tolerance_grad": 1e-9, "tolerance_change": 1e-12,
                    "history_size": 100, "line_search_fn": "strong_wolfe",
                }),
            )

            def closure():
                opt_bfgs.zero_grad()
                loss = model.alm_loss(x_full, f_col, yd_col, lambda_pde, mu)
                loss.backward()
                return loss

            opt_bfgs.step(closure)
            state = next(iter(opt_bfgs.state.values()), {})
        return {
            "actual_adam_updates": adam_steps,
            "actual_lbfgs_iterations": state.get("n_iter", 0),
            "actual_lbfgs_function_evaluations": state.get("func_evals", 0),
        }

    diag0 = _test_diag()
    if verbose:
        print(f"  [k=0, init]   obj={diag0['obj']:.4e}  "
              f"|F|_rms={diag0['pde_rms']:.4e}  μ={mu:.1e}")

    initial_start = time.perf_counter()
    initial_counts = _inner_train()

    diag = _test_diag()
    if record_callback is not None:
        record_callback(dict(diag, **initial_counts, k=0, mu=mu, lambda_rms=0.0,
                             time=time.perf_counter() - initial_start))
    if verbose:
        print(f"  [k=0, trained] obj={diag['obj']:.4e}  "
              f"|F|_rms={diag['pde_rms']:.4e}")

    for k in range(1, n_outer + 1):
        t_start = time.perf_counter()

        # λᵏ uses μᵏ⁻¹, so it must be updated before μ.
        x_col.requires_grad_(True)
        F_col = model.pde_residual(x_col, f_col)
        lambda_pde = lambda_pde + 2.0 * mu * F_col.detach()

        mu = beta_growth * mu
        if mu_max is not None:
            mu = min(mu, mu_max)

        counts = _inner_train()

        diag = _test_diag()
        diag.update(counts)
        diag['k'] = k
        diag['mu'] = mu
        diag['lambda_rms'] = lambda_pde.pow(2).mean().sqrt().item()
        diag['time'] = time.perf_counter() - t_start
        history.append(diag)
        if record_callback is not None:
            record_callback(dict(diag))

        if verbose:
            print(f"  [k={k}] μ={mu:.1e}  obj={diag['obj']:.4e}  "
                  f"|F|_rms={diag['pde_rms']:.4e}  "
                  f"|λ|_rms={diag['lambda_rms']:.4e}  "
                  f"{diag['time']:.1f}s")

        if diag['pde_rms'] < tol_pde:
            if verbose:
                print(f"  Converged: |F|_rms={diag['pde_rms']:.4e} < tol={tol_pde}")
            break

    return history


# Sobol-ALM: fixed scrambled Sobol points, persistent multipliers.  The loss is
# (J - mean(y_d**2)/2)/alpha + c*mean(F**2) + mean(eta*F) with mu = c*alpha and
# eta = lambda/alpha, a constant shift and positive rescaling of the augmented
# Lagrangian of train_alm.  Exact solutions are used only in the final
# evaluation, never for checkpoint selection.
def _sobol_sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _sobol_errors(model, problem, points, batch_size=4096):
    sums = torch.zeros(4, dtype=torch.float64, device=points.device)
    with torch.no_grad():
        for x in points.split(batch_size):
            y = model.y(x).double()
            u = model.u_net(x).double()
            yr = problem.y_fun(x).reshape(-1, 1).double()
            ur = problem.u_fun(x).reshape(-1, 1).double()
            sums += torch.stack((
                (y - yr).square().sum(),
                yr.square().sum(),
                (u - ur).square().sum(),
                ur.square().sum(),
            ))
    return {
        "err_y": float((sums[0] / sums[1]).sqrt()),
        "err_u": float((sums[2] / sums[3]).sqrt()),
    }


def _sobol_save_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def _sobol_digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _sobol_points(n, seed, dtype, device):
    return (torch.quasirandom.SobolEngine(3, scramble=True, seed=seed)
            .draw(n, dtype=dtype).to(device))


def _sobol_fields(model, problem, x):
    y, u = model.y(x), model.u_net(x)
    lap_y, dt_y = model.laplace_partial_t(y, x)
    residual = dt_y - lap_y + problem.R(y) - u - problem.f_fun(x).detach()
    return y, u, residual


def _sobol_loss_backward(model, problem, points, desired, eta, c, chunk):
    """Accumulate the exact full-sample gradient using bounded-size graphs."""
    total = torch.zeros((), device=points.device, dtype=points.dtype)
    alpha = float(problem.alpha)
    for start in range(0, len(points), chunk):
        x = points[start:start + chunk].detach().requires_grad_(True)
        y, u, residual = _sobol_fields(model, problem, x)
        objective = (0.5 * y.square() - y * desired[start:start + chunk]) / alpha + 0.5 * u.square()
        value = (objective + c * residual.square()
                 + eta[start:start + chunk] * residual).sum() / len(points)
        value.backward()
        total += value.detach()
    return total


def _sobol_pde_values(model, problem, points, chunk):
    values = []
    for x in points.split(chunk):
        values.append(_sobol_fields(model, problem, x.detach().requires_grad_(True))[2].detach())
    return torch.cat(values)


def _sobol_diagnostics(model, problem, points, boundary, chunk):
    alpha = float(problem.alpha)
    state_ss = adjoint_ss = obj = 0.0
    for x in points.split(chunk):
        x = x.detach().requires_grad_(True)
        y, u, residual = _sobol_fields(model, problem, x)
        lap_u, dt_u = model.laplace_partial_t(u, x)
        yd = problem.yd_fun(x).detach()
        adjoint = y - yd + alpha * (-dt_u - lap_u + problem.Rp(y) * u)
        state_ss += residual.detach().double().square().sum().item()
        adjoint_ss += adjoint.detach().double().square().sum().item()
        obj += (0.5 * (y - yd).square() + 0.5 * alpha * u.square()).detach().double().sum().item()
    with torch.no_grad():
        # u=-p/alpha implies the homogeneous adjoint boundary/terminal traces.
        trace_ss = sum(model.u_net(x).double().square().sum().item() for x in boundary.split(chunk))
    pde_rms = math.sqrt(state_ss / len(points))
    adjoint_rms = math.sqrt(adjoint_ss / len(points))
    trace_rms = math.sqrt(trace_ss / len(boundary))
    merit = pde_rms ** 2 + adjoint_rms ** 2 / alpha + alpha * trace_rms ** 2
    return {
        "pde_rms": pde_rms,
        "eliminated_adjoint_rms": adjoint_rms,
        "scaled_adjoint_rms": adjoint_rms / math.sqrt(alpha),
        "control_trace_rms": trace_rms,
        "objective": obj / len(points),
        "validation_merit": merit,
    }


def _sobol_boundary(seed, dtype, device):
    base = _sobol_points(1024, seed, dtype, device)
    faces = []
    for axis, value in [(0, 0.0), (0, 1.0), (1, 0.0), (1, 1.0), (2, 1.0)]:
        points = base.clone()
        points[:, axis] = value
        faces.append(points)
    return torch.cat(faces)


def train_alm_sobol(args, alpha, seed):
    """Train Sobol-ALM on the semilinear parabolic problem.

    ``args`` carries output_dir, device/cpu, dtype, n_colloc, chunk_size,
    validation_points, adam_steps, adam_lr, outer_steps, lbfgs_steps,
    lbfgs_chunk_steps, gradient_tolerance and mu_factor (c = mu/alpha).
    Records go to ``output_dir/alpha_<alpha>/seed_<seed>``; returns the result dict.
    """
    from domain import Space2d, Space2dxTime
    from semilinear_parabolic_uc import SemilinearParabolicUc

    root = Path(__file__).resolve().parents[1]
    out = args.output_dir / f"alpha_{alpha:g}" / f"seed_{seed}"
    out.mkdir(parents=True, exist_ok=False)
    device = torch.device(getattr(args, "device", None) or ("cpu" if args.cpu else "cuda:0"))
    dtype = torch.float64 if args.dtype == "float64" else torch.float32
    torch.set_default_dtype(dtype)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    problem = SemilinearParabolicUc(alpha=alpha)
    model = ALMhPINN3d(64, 6, alpha, True).to(device)
    model.hard_constraint(problem)
    sources = [root / "pinn/alm_pinn.py", root / "pinn/func_net.py",
               root / "pinn/domain.py", root / "pinn/semilinear_parabolic_uc.py"]
    config = dict(
        protocol="sobol_continuous_alm",
        alpha=alpha,
        seed=seed,
        n_colloc=args.n_colloc,
        dtype=args.dtype,
        mu_factor=args.mu_factor,
        initial_adam_steps=args.adam_steps,
        adam_lr=args.adam_lr,
        outer_updates=args.outer_steps,
        lbfgs_steps=args.lbfgs_steps,
        lbfgs_chunk_steps=args.lbfgs_chunk_steps,
        chunk_size=args.chunk_size,
        gradient_tolerance=args.gradient_tolerance,
        validation_points=args.validation_points,
        hidden_layers=6,
        hidden_width=64,
        initial_multiplier="zero",
        multiplier_update="eta += 2*c*F; mu=c*alpha fixed",
        optimizer_transition="Multipliers persist; new L-BFGS history only when the ALM subproblem changes.",
        selection="Minimum validation merit: PDE_RMS^2 + adjoint_RMS^2/alpha + alpha*control_trace_RMS^2; no reference solution errors.",
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        python=sys.version,
        platform=platform.platform(),
        device_name="cpu" if args.cpu else torch.cuda.get_device_name(device),
        source_sha256={p.relative_to(root).as_posix(): _sobol_digest(p) for p in sources},
        started_utc=datetime.now(timezone.utc).isoformat(),
        status="running",
    )
    _sobol_save_json(out / "config.json", config)
    points = _sobol_points(args.n_colloc, seed + 1700, dtype, device)
    validation = _sobol_points(args.validation_points, seed + 2700, dtype, device)
    boundary = _sobol_boundary(seed + 3700, dtype, device)
    desired = problem.yd_fun(points).detach()
    eta = torch.zeros((len(points), 1), device=device, dtype=dtype)
    c = args.mu_factor
    sample_path = out / "samples.pt"
    torch.save({
        "x_collocation": points.cpu(),
        "x_validation": validation.cpu(),
        "x_validation_boundary": boundary.cpu(),
        "yd_collocation": desired.cpu(),
        "f_collocation": problem.f_fun(points).detach().cpu(),
    }, sample_path)
    config["samples_sha256"] = _sobol_digest(sample_path)
    torch.save({
        "state_dict": model.state_dict(),
        "eta": eta,
        "config": config,
        "cpu_rng_state": torch.get_rng_state(),
        "cuda_rng_states": torch.cuda.get_rng_state_all() if device.type == "cuda" else [],
    }, out / "initial.pt")
    best_merit = math.inf
    best_path = None
    rows = []
    stage_training = 0.0
    command_start = time.perf_counter()
    try:
        for outer in range(args.outer_steps + 1):
            _sobol_sync(device)
            start = time.perf_counter()
            if outer:
                eta += 2 * c * _sobol_pde_values(model, problem, points, args.chunk_size)
            adam = None
            if outer == 0 and args.adam_steps:
                adam = torch.optim.Adam(model.parameters(), lr=args.adam_lr)
                for step in range(args.adam_steps):
                    adam.zero_grad(set_to_none=True)
                    loss = _sobol_loss_backward(model, problem, points, desired, eta, c, args.chunk_size)
                    if not torch.isfinite(loss):
                        raise FloatingPointError("Nonfinite Adam loss")
                    adam.step()
                    if (step + 1) % 500 == 0:
                        print(json.dumps({"alpha": alpha, "outer": outer,
                                          "adam_step": step + 1, "loss": float(loss)}), flush=True)
            optimizer = torch.optim.LBFGS(
                model.parameters(),
                lr=1.0,
                max_iter=args.lbfgs_chunk_steps,
                max_eval=2 * args.lbfgs_chunk_steps,
                history_size=100,
                line_search_fn="strong_wolfe",
                tolerance_grad=args.gradient_tolerance,
                tolerance_change=1e-14 if dtype == torch.float64 else 1e-9,
            )
            calls = 0

            def closure():
                nonlocal calls
                calls += 1
                optimizer.zero_grad(set_to_none=True)
                value = _sobol_loss_backward(model, problem, points, desired, eta, c, args.chunk_size)
                if not torch.isfinite(value):
                    raise FloatingPointError("Nonfinite L-BFGS loss")
                return value

            for _ in range(math.ceil(args.lbfgs_steps / args.lbfgs_chunk_steps)):
                optimizer.step(closure)
                # Re-evaluate: the line search may end on a trial point.
                loss = closure()
                grad_inf = max(p.grad.detach().abs().max().item() for p in model.parameters())
                if grad_inf <= args.gradient_tolerance:
                    break
            train_residual = _sobol_pde_values(model, problem, points, args.chunk_size)
            with torch.no_grad():
                u = model.u_net(points)
                control_stationarity = (u - eta).square().mean().sqrt().item()
                inner_control_stationarity = (u - eta - 2 * c * train_residual).square().mean().sqrt().item()
            diag = _sobol_diagnostics(model, problem, validation, boundary, args.chunk_size)
            _sobol_sync(device)
            elapsed = time.perf_counter() - start
            stage_training += elapsed
            row = dict(
                alpha=alpha,
                seed=seed,
                outer=outer,
                **diag,
                train_pde_rms=train_residual.square().mean().sqrt().item(),
                scaled_control_stationarity_rms=control_stationarity,
                inner_control_stationarity_rms=inner_control_stationarity,
                eta_rms=eta.square().mean().sqrt().item(),
                loss=float(loss),
                gradient_inf=grad_inf,
                lbfgs_iterations=optimizer.state[next(iter(model.parameters()))].get("n_iter", 0),
                closure_calls=calls,
                round_seconds=elapsed,
                training_seconds=stage_training,
            )
            rows.append(row)
            with (out / "history.jsonl").open("a") as f:
                f.write(json.dumps(row, allow_nan=False) + "\n")
            checkpoint = out / f"outer_{outer:03d}.pt"
            # Network/dual state at every outer step; optimizer state only at the end.
            torch.save({"state_dict": model.state_dict(), "eta": eta, "c": c,
                        "config": config, "diagnostics": row}, checkpoint)
            if adam is not None:
                torch.save(adam.state_dict(), out / "initial_adam_optimizer.pt")
            if diag["validation_merit"] < best_merit:
                best_merit, best_path = diag["validation_merit"], checkpoint
            print("TRACE " + json.dumps(row, allow_nan=False), flush=True)
            if max(diag["pde_rms"], diag["scaled_adjoint_rms"],
                   math.sqrt(alpha) * diag["control_trace_rms"]) < 1e-4:
                break
        torch.save(optimizer.state_dict(), out / "last_lbfgs_optimizer.pt")
        final_path = out / "final.pt"
        torch.save({"state_dict": model.state_dict(), "eta": eta, "c": c, "config": config,
                    "training_seconds": stage_training, "selected_by": "last_completed_outer"},
                   final_path)
        best = torch.load(best_path, map_location=device, weights_only=True)
        model.load_state_dict(best["state_dict"])
        selected_path = out / "selected.pt"
        torch.save({"state_dict": model.state_dict(), "eta": best["eta"], "c": c, "config": config,
                    "selected_outer": best["diagnostics"]["outer"], "training_seconds": stage_training,
                    "selected_by": "minimum_independent_physics_validation_merit"}, selected_path)
        grid = Space2dxTime(Space2d(0.0, 1.0, 0.0, 1.0), 0.0, 1.0).uniform_points(100, 100).to(device)
        selected_errors = _sobol_errors(model, problem, grid)
        test = _sobol_points(20000, 20261118, dtype, device)
        test_boundary = _sobol_boundary(20261119, dtype, device)
        holdout = dict(**_sobol_errors(model, problem, test),
                       **_sobol_diagnostics(model, problem, test, test_boundary, args.chunk_size))
        model.load_state_dict(torch.load(final_path, map_location=device, weights_only=True)["state_dict"])
        last_errors = _sobol_errors(model, problem, grid)
        result = dict(
            alpha=alpha,
            seed=seed,
            protocol=config["protocol"],
            **selected_errors,
            holdout=holdout,
            last_outer_errors=last_errors,
            selected_outer=best["diagnostics"]["outer"],
            selected_validation=best["diagnostics"],
            last_validation=rows[-1],
            training_seconds=stage_training,
            wall_seconds=time.perf_counter() - command_start,
            timing_scope="Synchronized optimization, dual updates and in-loop diagnostics; excludes checkpoint writes, initial sample setup and final tests. Includes rounds after the selected checkpoint.",
            selected_checkpoint_sha256=_sobol_digest(selected_path),
            final_checkpoint_sha256=_sobol_digest(final_path),
            samples_sha256=_sobol_digest(sample_path),
            outer_updates_completed=len(rows) - 1,
            finished_utc=datetime.now(timezone.utc).isoformat(),
        )
        _sobol_save_json(out / "result.json", result)
        config.update(status="completed", finished_utc=result["finished_utc"])
        _sobol_save_json(out / "config.json", config)
        print("RESULT " + json.dumps(result, allow_nan=False), flush=True)
        return result
    except BaseException:
        config.update(status="failed", traceback=traceback.format_exc())
        _sobol_save_json(out / "config.json", config)
        raise
