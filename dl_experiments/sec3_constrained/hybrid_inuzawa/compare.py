"""Train the four hybrid Uzawa variants.

Uses 14,336 training and 2,048 held-out instances at resolution 64,
30 epochs and six outer iterations; eval_table.py evaluates on 2,048
instances at resolution 128. The recorded time includes the validation
pass of each epoch.
"""

import copy
import importlib.util
import os
from pathlib import Path
import sys
import time

import torch

BASE = os.path.dirname(os.path.abspath(__file__))
SOLVERS = str(Path(BASE).parents[2] / 'hybrid_inuzawa')
sys.path.insert(0, SOLVERS)

N_TOTAL = 16384
N_TEST = 2048
N_TRAIN = N_TOTAL - N_TEST

CHECKPOINT_DIR = Path(BASE) / "checkpoints"

BATCH = 64
EPOCHS = 30
LR = 0.001

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("=" * 60)
print("iUzawa vs iUzawa-H vs Adap-iUzawa-H3 — Full Comparison")
print(f"  {N_TOTAL} total, {N_TRAIN} train, {N_TEST} test, {EPOCHS} epochs")
print("=" * 60)

print("\n[1] Loading MG_64.pt...")
MG = torch.load(f'{BASE}/femdata/MG_64.pt', weights_only=False, map_location=device)
alpha = torch.tensor(1e-3, dtype=torch.float64, device=device)
M_mass = MG['M_free']


def norm_M(v):
    return torch.sqrt(torch.sum(v * (v @ M_mass), dim=-1))


print(f"[2] Loading {N_TOTAL} samples...")
data_path = f'{BASE}/data/elliptic_cc_res64.pth'
if not os.path.exists(data_path):
    raise FileNotFoundError(
        f"Missing generated training data: {data_path}. "
        "Run data_gen/regenerate_all.py before training."
    )
data = torch.load(data_path, weights_only=False, map_location=device)
if data['f_torch'].shape[0] < N_TOTAL:
    raise ValueError(f"Expected at least {N_TOTAL} samples in {data_path}")
f_all = data['f_torch'][:N_TOTAL]; yd_all = data['yd_torch'][:N_TOTAL]
a_all = data['a_torch'][:N_TOTAL]; b_all = data['b_torch'][:N_TOTAL]
u_ref = data['u_torch'][:N_TOTAL]

torch.manual_seed(42)
idx = torch.randperm(N_TOTAL)
train_idx = idx[:N_TRAIN]; test_idx = idx[N_TRAIN:N_TRAIN + N_TEST]

f_train, yd_train = f_all[train_idx], yd_all[train_idx]
a_train, b_train = a_all[train_idx], b_all[train_idx]
u_train = u_ref[train_idx]

f_test, yd_test = f_all[test_idx], yd_all[test_idx]
a_test, b_test = a_all[test_idx], b_all[test_idx]
u_test = u_ref[test_idx]
test_norm = norm_M(u_test).clamp_min(1e-15)


@torch.no_grad()
def validation_error(model):
    total = 0.0
    for start in range(0, N_TEST, BATCH):
        batch = slice(start, start + BATCH)
        predicted = model(yd_test[batch], f_test[batch], a_test[batch], b_test[batch])
        total += (norm_M(predicted - u_test[batch]) / test_norm[batch]).sum().item()
    return total / N_TEST

print("[3] iUzawa 6-iter baseline...")
spec = importlib.util.spec_from_file_location('iuzawa', f'{SOLVERS}/iUzawa/i_uzawa.py')
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
model_iu = mod.IterativeUzawa(MG, alpha)
iuzawa_rel = validation_error(model_iu)
print(f"  iUzawa: {iuzawa_rel:.6e}")

results = {}


def train_model(name, module_path, cls_name):
    print(f"\n[{'4' if len(results)==0 else '5'}] {name}...")
    spec = importlib.util.spec_from_file_location(name, f'{SOLVERS}/{module_path}')
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    model = getattr(mod, cls_name)(MG, alpha).to(device)
    n_p = sum(p.numel() for p in model.parameters())
    print(f"  Params: {n_p}")

    model.eval(); model.eval_iter = 6
    pre_rel = validation_error(model)
    print(f"  Pre-train: {pre_rel:.6e}")

    opt = torch.optim.AdamW(model.parameters(), lr=LR)
    best_rel = pre_rel; best_ep = 0
    best_state = copy.deepcopy(model.state_dict())
    t0 = time.perf_counter()

    for ep in range(EPOCHS):
        model.train(); model.eval_iter = None
        perm = torch.randperm(N_TRAIN)
        for k in range(0, N_TRAIN, BATCH):
            bi = perm[k:k + BATCH]
            opt.zero_grad()
            predicted = model(yd_train[bi], f_train[bi], a_train[bi], b_train[bi])
            loss = (norm_M(predicted - u_train[bi]) / norm_M(u_train[bi]).clamp_min(1e-15)).mean()
            loss.backward(); opt.step()

        model.eval(); model.eval_iter = 6
        test_rel = validation_error(model)

        if test_rel < best_rel:
            best_rel = test_rel; best_ep = ep + 1
            best_state = copy.deepcopy(model.state_dict())

        if ep % 5 == 0 or ep == EPOCHS - 1:
            print(f"  ep {ep+1:2d}: {test_rel:.6e}  best={best_rel:.6e}", flush=True)

    model.load_state_dict(best_state)
    dt = time.perf_counter() - t0
    results[name] = {'pre': pre_rel, 'best': best_rel, 'best_ep': best_ep,
                     'params': n_p, 'time': dt, 'model': model}
    print(f"  Done: {pre_rel:.6e} -> {best_rel:.6e} ({pre_rel/best_rel:.1f}x) [{dt:.0f}s]")
    return model


CHECKPOINT_DIR.mkdir(exist_ok=True)

model_h = train_model('iUzawa-H', 'iUzawa-H/i_uzawa.py', 'IterativeUzawa')
torch.save(model_h.state_dict(), CHECKPOINT_DIR / "iUzawa-H.pt")

model_h1 = train_model('Adap-iUzawa-H1', 'Adap-iUzawa-H1/i_uzawa.py', 'IterativeUzawa')
torch.save(model_h1.state_dict(), CHECKPOINT_DIR / "Adap-iUzawa-H1.pt")

model_h2 = train_model('Adap-iUzawa-H2', 'Adap-iUzawa-H2/i_uzawa.py', 'IterativeUzawa')
torch.save(model_h2.state_dict(), CHECKPOINT_DIR / "Adap-iUzawa-H2.pt")

model_h3 = train_model('Adap-iUzawa-H3', 'Adap-iUzawa-H3/i_uzawa.py', 'IterativeUzawa')
torch.save(model_h3.state_dict(), CHECKPOINT_DIR / "Adap-iUzawa-H3.pt")

print()
print("=" * 65)
print("FINAL RESULTS")
print("=" * 65)
print(f"  {'Method':<22} {'Pre-train':<12} {'Trained':<12} {'Improv':<8} {'vs iUzawa':<10} {'Params':<8}")
print(f"  {'-' * 72}")
print(f"  {'iUzawa':<22} {'-':<12} {iuzawa_rel:<12.6e} {'-':<8} {'1.00x':<10} {'-':<8}")
for name in ['iUzawa-H', 'Adap-iUzawa-H1', 'Adap-iUzawa-H2', 'Adap-iUzawa-H3']:
    r = results[name]
    imp = r['pre'] / r['best']
    vs_iu = r['best'] / iuzawa_rel
    print(f"  {name:<22} {r['pre']:<12.6e} {r['best']:<12.6e} {imp:<8.1f}x {vs_iu:<10.2f}x {r['params']:<8}")
print(f"  {'-' * 72}")
print(f"  iUzawa-H learned: Se={model_h.Se.detach().flatten().tolist()} c_m={model_h.c_m.item():.4f} omega={model_h.omega.item():.4f}")
print(f"  H1 learned:       stepsize={model_h1.stepsize.detach().flatten().tolist()}")
print(f"  H2 learned:       Se={model_h2.Se.detach().flatten().tolist()} ce1={model_h2.ce1.item():.4f} ce2={model_h2.ce2.item():.4f} stepsize_mean={model_h2.stepsize.detach().mean().item():.4f}")
print(f"  H3 learned:       Se={model_h3.Se.detach().flatten().tolist()} ce1={model_h3.ce1.item():.4f} ce2={model_h3.ce2.item():.4f} omega={model_h3.omega.item():.4f}")
torch.save(
    {
        'config': {
            'seed': 42, 'n_total': N_TOTAL, 'n_train': N_TRAIN,
            'n_test': N_TEST, 'batch_size': BATCH, 'epochs': EPOCHS,
            'learning_rate': LR,
        },
        'iUzawa_rel': iuzawa_rel,
        'methods': {
            name: {key: value for key, value in record.items() if key != 'model'}
            for name, record in results.items()
        },
    },
    CHECKPOINT_DIR / "training_results.pth",
)
print()
print("Done.")
