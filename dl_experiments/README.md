# Deep Learning Experiments for PDE-Constrained Optimal Control

Experiment scripts for deep learning methods on unconstrained (Section 2) and
control-constrained (Section 3) optimal control problems.

## Structure

```
dl_experiments/
├── sec2_unconstrained/              # Section 2: Unconstrained OCP
│   ├── pinn/                        #   PINN α-sweep, single-problem scripts
│   ├── operator_learning/           #   5-architecture operator learning
│   └── rb_dino/                     #   RB-DINO / RB-NO training and evaluation
│
├── sec3_constrained/                # Section 3: Control-Constrained OCP
│   ├── solution_learning/           #   C7: OSNN vs ADMM-PINN, CNP
│   ├── operator_learning/           #   C8: 5-architecture constrained operators
│   ├── hybrid_inuzawa/              #   C9: Hybrid adaptive Inexact Uzawa
│   │   ├── gen_mg_resolutions.py    #     Multigrid hierarchies
│   │   ├── data_gen/                #     GRF data + reference controls
│   │   ├── compare.py               #     Train the four hybrid variants
│   │   ├── eval_table.py            #     Evaluate the six methods
│   │   └── run_c9.sh                #     Full pipeline
│   ├── iuzawa_net/                  #   C10: iUzawa-Net
│   │   ├── problems.py              #     Benchmarks, GRF distribution, model cfg
│   │   ├── generate_data.py         #     GRF data + reference solves
│   │   ├── train.py                 #     Train -F / -S variants
│   │   └── eval_exact.py            #     Test-set + exact-instance evaluation
│   └── pdol/                        #   C11: Primal-dual + operator learning
│       ├── problems.py              #     PD parameters, surrogate distributions, exact ops
│       ├── generate_data.py         #     Operator training pairs + --calibrate
│       ├── train.py                 #     Train state / adjoint FNO surrogates
│       └── eval_exact.py            #     Surrogates + PD-OL + PD-FEM evaluation
│
├── data_generation/                 # Section 2 and C8 data generation
└── README.md
```

## Dependencies

The scripts import these packages from the project root:
- `pinn/` — PINN architectures and trainers
- `neural_operator/` — DeepONet, FEDONet, FNO, MIMOONet
- `fem/`, `krylov/` — FEM discretization and Krylov solvers
- `constrained_operator/` — Pre-trained checkpoints and training data
- `data_gen/` — Random field generation and batch solvers
- `rb_dino/` — RB-DINO model
- `hybrid_inuzawa/` — Hybrid adaptive inexact Uzawa solvers, one folder per variant
- `iuzawa_net/`, `pdol/` — iUzawa-Net models, primal-dual iteration

## Quick Start

```bash
# Set up Python path (from project root)
export PYTHONPATH=.

# === Section 2 Experiments ===

# PINN α-sweep (unconstrained semilinear parabolic)
python dl_experiments/sec2_unconstrained/pinn/run_pinn_uc.py --smoke

# Operator learning training (unconstrained)
python dl_experiments/sec2_unconstrained/operator_learning/train_fno.py --smoke

# RB-DINO: see the project README

# === Section 3 Experiments ===

# C7: OSNN vs ADMM-PINN
python dl_experiments/sec3_constrained/solution_learning/run_osnn_vs_admm.py --smoke

# C8: Operator learning — data, the five models, evaluation
python dl_experiments/data_generation/gen_cc_linear_grid.py
for m in deeponet fedonet fno mimoonet mimofedonet; do
    python dl_experiments/sec3_constrained/operator_learning/train_all.py --model $m
done
PYTHONPATH=. python dl_experiments/sec3_constrained/operator_learning/eval_operators.py

# C9: Hybrid Adaptive Inexact Uzawa
bash dl_experiments/sec3_constrained/hybrid_inuzawa/run_c9.sh

# C10: iUzawa-Net (algorithm-unrolled solution operator)
# Step 1: Generate GRF training data (solves the reference OCPs on GPU)
python dl_experiments/sec3_constrained/iuzawa_net/generate_data.py --problem both

# Step 2: Train (variant: full = iUzawa-Net-F, shared = iUzawa-Net-S)
python dl_experiments/sec3_constrained/iuzawa_net/train.py --problem elliptic --variant full
python dl_experiments/sec3_constrained/iuzawa_net/train.py --problem parabolic --variant shared

# Step 3: Evaluate on the test split and the exact-solution instance
#         (incl. zero-shot super-resolution)
python dl_experiments/sec3_constrained/iuzawa_net/eval_exact.py

# C11: PDOL, a primal-dual method with enlarged step sizes and FNO surrogates
# for the state/adjoint solves. Evaluation reuses the C10 instance test sets
# (C10 Step 1 above).
# Step 0 (optional): step sizes, PD-FEM validation, distribution coverage
python dl_experiments/sec3_constrained/pdol/generate_data.py --calibrate

# Step 1: Generate operator training pairs (state: v -> Sv, adjoint: w -> S*w)
python dl_experiments/sec3_constrained/pdol/generate_data.py --problem both

# Step 2: Train one FNO surrogate per (problem, role)
python dl_experiments/sec3_constrained/pdol/train.py --problem elliptic --role state
python dl_experiments/sec3_constrained/pdol/train.py --problem elliptic --role adjoint
python dl_experiments/sec3_constrained/pdol/train.py --problem parabolic --role state
python dl_experiments/sec3_constrained/pdol/train.py --problem parabolic --role adjoint

# Step 3: Evaluate surrogate accuracy, PD-OL on the instance test split and
#         the exact instance (with PD-FEM and zero-shot super-resolution)
python dl_experiments/sec3_constrained/pdol/eval_exact.py
```
