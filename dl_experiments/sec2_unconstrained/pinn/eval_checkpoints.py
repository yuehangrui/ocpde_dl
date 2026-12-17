#!/usr/bin/env python3
"""Evaluate saved PINN checkpoints — metrics only (no training)."""
import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../..")))

from pathlib import Path
_PROJECT_ROOT = Path(__file__).resolve().parents[3]

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "garbage_collection_threshold:0.6,max_split_size_mb:128"
os.environ["CUDA_MODULE_LOADING"] = "EAGER"

import torch
from pinn.domain import Space2d, Space2dxTime
from pinn.func_net import Space2dNN, Space2dxTimeNN
from pinn.elliptic_uc import EllipticUc
from pinn.parabolic_uc import ParabolicUc
from pinn.semilinear_parabolic_uc import SemilinearParabolicUc

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print(f"[device] {device}")
# Checkpoints are saved to project root's checkpoints/ by training scripts
_ckpt_local = _PROJECT_ROOT / "pinn" / "checkpoints"
_ckpt_root = _PROJECT_ROOT / "checkpoints"
ckpt_dir = _ckpt_root if _ckpt_root.exists() and any(_ckpt_root.iterdir()) else _ckpt_local

print("\n" + "=" * 60)
print("  1. Elliptic OCP  —  elliptic_uc_pinn.pth")
print("=" * 60)

Ex1 = EllipticUc()
nx = 100
x_ell = (
    Space2d(Ex1.a, Ex1.b, Ex1.c, Ex1.d)
    .uniform_points(nx)
    .requires_grad_(True)
    .to(device)
)
model_ell = Space2dNN(hidden_dim=64, n_layers=6).to(device)
model_ell.hard_constraint(Ex1)
ckpt = torch.load(str(ckpt_dir / "elliptic_uc_pinn.pth"), map_location=device, weights_only=True)
model_ell.load_state_dict(ckpt)
model_ell.eval()

with torch.no_grad():
    yh = model_ell.y(x_ell).detach()
    uh = -model_ell.p(x_ell).detach()
    y_ref = Ex1.y_fun(x_ell).reshape(-1, 1).detach()
    u_ref = Ex1.u_fun(x_ell).reshape(-1, 1).detach()
    err_y = (torch.norm(yh - y_ref) / torch.norm(y_ref)).item()
    err_u = (torch.norm(uh - u_ref) / torch.norm(u_ref)).item()

# KKT residual (needs grad)
x_ell.requires_grad_(True)
sqrt_alpha = torch.sqrt(Ex1.alpha)
y_val = model_ell.y(x_ell)
p_tilde = model_ell.p(x_ell)
state_err = -model_ell.laplace(y_val, x_ell) - Ex1.f_fun(x_ell).reshape(-1, 1) + p_tilde
adjoint_err = (
    -Ex1.alpha * model_ell.laplace(p_tilde, x_ell) - y_val + Ex1.yd_fun(x_ell).reshape(-1, 1)
) / sqrt_alpha
error = torch.cat((state_err, adjoint_err), dim=0)
mse = (error ** 2).mean().item()

print(f"  y  rel L2 : {err_y:.6e}")
print(f"  u  rel L2 : {err_u:.6e}")
print(f"  MSE(KKT)  : {mse:.6e}")

print("\n" + "=" * 60)
print("  2. Parabolic OCP  —  parabolic_uc_pinn.pth")
print("=" * 60)

Ex2 = ParabolicUc()
spacedom = Space2d(Ex2.a, Ex2.b, Ex2.c, Ex2.d)
x_par = (
    Space2dxTime(spacedom, Ex2.t0, Ex2.t1)
    .uniform_points(100, 100)
    .requires_grad_(True)
    .to(device)
)
model_par = Space2dxTimeNN(hidden_dim=64, n_layers=6).to(device)
model_par.hard_constraint(Ex2)
ckpt = torch.load(str(ckpt_dir / "parabolic_uc_pinn.pth"), map_location=device, weights_only=True)
model_par.load_state_dict(ckpt)
model_par.eval()

with torch.no_grad():
    yh = model_par.y(x_par).detach()
    uh = -model_par.p(x_par).detach()
    y_ref = Ex2.y_fun(x_par).reshape(-1, 1).detach()
    u_ref = Ex2.u_fun(x_par).reshape(-1, 1).detach()
    err_y = (torch.norm(yh - y_ref) / torch.norm(y_ref)).item()
    err_u = (torch.norm(uh - u_ref) / torch.norm(u_ref)).item()

# KKT residual (subset to avoid OOM)
x_eval = x_par[:5000].detach().requires_grad_(True)
sqrt_alpha = torch.sqrt(Ex2.alpha)
y_val = model_par.y(x_eval)
p_tilde = model_par.p(x_eval)
y_xx, y_t = model_par.laplace_partial_t(y_val, x_eval)
p_xx, p_t = model_par.laplace_partial_t(p_tilde, x_eval)
state_err = y_t - y_xx + p_tilde
adjoint_err = (
    -Ex2.alpha * p_t - Ex2.alpha * p_xx - y_val + Ex2.yd_fun(x_eval).reshape(-1, 1)
) / sqrt_alpha
error = torch.cat((state_err, adjoint_err), dim=0)
mse = (error ** 2).mean().item()

print(f"  y  rel L2 : {err_y:.6e}")
print(f"  u  rel L2 : {err_u:.6e}")
print(f"  MSE(KKT)  : {mse:.6e}")

print("\n" + "=" * 60)
print("  3. Semilinear Parabolic OCP  —  semilinear_parabolic_uc_pinn.pth")
print("=" * 60)

Ex3 = SemilinearParabolicUc()
spacedom3 = Space2d(Ex3.a, Ex3.b, Ex3.c, Ex3.d)
x_sp = (
    Space2dxTime(spacedom3, Ex3.t0, Ex3.t1)
    .uniform_points(100, 100)
    .requires_grad_(True)
    .to(device)
)
model_sp = Space2dxTimeNN(hidden_dim=64, n_layers=6).to(device)
model_sp.hard_constraint(Ex3)
ckpt = torch.load(str(ckpt_dir / "semilinear_parabolic_uc_pinn.pth"), map_location=device, weights_only=True)
model_sp.load_state_dict(ckpt)
model_sp.eval()

def R(y):
    return y * (y - 0.25) * (y + 1.0)

def Rp(y):
    return 3.0 * y ** 2 + 1.5 * y - 0.25

with torch.no_grad():
    yh = model_sp.y(x_sp).detach()
    uh = -model_sp.p(x_sp).detach()
    y_ref = Ex3.y_fun(x_sp).reshape(-1, 1).detach()
    u_ref = Ex3.u_fun(x_sp).reshape(-1, 1).detach()
    err_y = (torch.norm(yh - y_ref) / torch.norm(y_ref)).item()
    err_u = (torch.norm(uh - u_ref) / torch.norm(u_ref)).item()

# KKT residual (subset to avoid OOM)
x_eval = x_sp[:5000].detach().requires_grad_(True)
sqrt_alpha = torch.sqrt(Ex3.alpha)
y_val = model_sp.y(x_eval)
p_tilde = model_sp.p(x_eval)
y_xx, y_t = model_sp.laplace_partial_t(y_val, x_eval)
p_xx, p_t = model_sp.laplace_partial_t(p_tilde, x_eval)
state_err = y_t - y_xx + R(y_val) - Ex3.f_fun(x_eval).reshape(-1, 1) + p_tilde
adjoint_err = (
    -Ex3.alpha * p_t - Ex3.alpha * p_xx
    + Ex3.alpha * Rp(y_val) * p_tilde
    - y_val + Ex3.yd_fun(x_eval).reshape(-1, 1)
) / sqrt_alpha
error = torch.cat((state_err, adjoint_err), dim=0)
mse = (error ** 2).mean().item()

print(f"  y  rel L2 : {err_y:.6e}")
print(f"  u  rel L2 : {err_u:.6e}")
print(f"  MSE(KKT)  : {mse:.6e}")

print("\n" + "=" * 60)
print("  Done.")
print("=" * 60)
