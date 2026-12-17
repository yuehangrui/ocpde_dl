# Deep Learning Experiments for PDE-Constrained Optimal Control

Experiment scripts for deep learning methods on unconstrained (Section 2) and
control-constrained (Section 3) optimal control problems.

This is a self-contained package — all dependent source code is included.

## Structure

```
dl_ocp_experiments/
├── pyproject.toml                    # pip-installable package config
├── requirements.txt                  # Python dependencies
├── utils.py                          # Shared utilities
├── fem/                              # Torch-native FEM backend
├── krylov/                           # Batched Krylov solvers
├── pinn/                             # PINN architectures and trainers
├── neural_operator/                  # DeepONet, FEDONet, FNO, MIMOONet
├── data_gen/                         # Random field generation
├── constrained_operator/             # Constrained operator models
├── rb_dino/                          # RB-DINO model
├── hybrid_inuzawa/                   # Hybrid adaptive inexact Uzawa solvers
├── iuzawa_net/                       # iUzawa-Net models
├── pdol/                             # Primal-dual + operator learning
├── eval/                             # Evaluation metrics
├── tables/                           # Generated LaTeX tables
└── dl_experiments/                   # Experiment scripts
    ├── sec2_unconstrained/           # Section 2: Unconstrained OCP
    │   ├── pinn/                     #   PINN α-sweep, single-problem scripts
    │   ├── operator_learning/        #   5-architecture operator learning
    │   └── rb_dino/                  #   RB-DINO / RB-NO training and evaluation
    ├── sec3_constrained/             # Section 3: Control-Constrained OCP
    │   ├── solution_learning/        #   C7: OSNN vs ADMM-PINN, CNP
    │   ├── operator_learning/        #   C8: 5-architecture constrained operators
    │   ├── hybrid_inuzawa/           #   C9: Hybrid adaptive Inexact Uzawa
    │   ├── iuzawa_net/               #   C10: iUzawa-Net solution operator
    │   └── pdol/                     #   C11: Primal-dual with operator learning
    └── data_generation/              # Section 2 and C8 data generation
```

## Quick Start

```bash
# Install in development mode
pip install -e .

# Or set PYTHONPATH
export PYTHONPATH=.

# === Section 2 Experiments ===

# PINN α-sweep (unconstrained semilinear parabolic)
python dl_experiments/sec2_unconstrained/pinn/run_pinn_uc.py --problem semilinear \
    --methods kkt,direct,alm --mode sweep --values 1,1e-1,1e-2,1e-3,1e-4,1e-5 --output-dir runs/pinn

# Operator learning: data, training (seeds 42/43/44), float64 L-BFGS refinement
# of the branch/trunk models, evaluation
python dl_experiments/data_generation/gen_uc_semilinear_grid.py --mode train   # likewise --mode val, --mode test
python dl_experiments/sec2_unconstrained/operator_learning/train_deeponet.py --seed 42 --out-dir runs/ol_seed42
python dl_experiments/sec2_unconstrained/operator_learning/train_deeponet.py --out-dir runs/ol_seed42 --refine-from runs/ol_seed42/deeponet_grid.pt
python dl_experiments/sec2_unconstrained/operator_learning/evaluate_models.py --data-dir neural_operator/data --ckpt-dir runs/ol_seed42

# RB-DINO and RB-NO (same architecture, no derivative information): data, training,
# evaluation with the z-penalty alpha = 0 (likewise --alpha 1e-5
# --match-reference-iterations), operator accuracy, LaTeX tables
# (tables/rb_dino_results.tex, tables/rb_dino_operator_accuracy.tex)
python dl_experiments/data_generation/gen_rb_semilinear_fem.py
python dl_experiments/sec2_unconstrained/rb_dino/train.py --seed 42
python dl_experiments/sec2_unconstrained/rb_dino/train.py --seed 42 --skip-jrr --lam 0 --name semilinear_nojac
python dl_experiments/sec2_unconstrained/rb_dino/solve_ocp.py --alpha 0 --maxiter 3000 --match-reference-iterations --workers 20 --output runs/rb_eval_alpha0
python dl_experiments/sec2_unconstrained/rb_dino/solve_ocp.py --name semilinear_nojac --alpha 0 --maxiter 3000 --match-reference-iterations \
    --output runs/rb_nojac_alpha0 --reference-cache runs/rb_eval_alpha0
python dl_experiments/sec2_unconstrained/rb_dino/solve_ocp.py --operator-accuracy --output runs/rb_acc_dino   # RB-NO: add --name semilinear_nojac
python dl_experiments/sec2_unconstrained/rb_dino/solve_ocp.py --table runs/rb_eval_alpha0 runs/rb_nojac_alpha0 runs/rb_acc_dino runs/rb_acc_nojac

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

# C10: iUzawa-Net, an unrolled network for the map (y_d, f) -> u* on the linear
# elliptic/parabolic problems
python dl_experiments/sec3_constrained/iuzawa_net/generate_data.py --problem both
python dl_experiments/sec3_constrained/iuzawa_net/train.py --problem elliptic --variant full
python dl_experiments/sec3_constrained/iuzawa_net/train.py --problem parabolic --variant shared
python dl_experiments/sec3_constrained/iuzawa_net/eval_exact.py

# C11: PDOL, a primal-dual method with enlarged step sizes and FNO surrogates for
# the state/adjoint solves on the linear elliptic/parabolic problems. Evaluation
# reuses the C10 instance test sets (generate them first, see above).
python dl_experiments/sec3_constrained/pdol/generate_data.py --problem both
python dl_experiments/sec3_constrained/pdol/train.py --problem elliptic --role state
python dl_experiments/sec3_constrained/pdol/train.py --problem elliptic --role adjoint
python dl_experiments/sec3_constrained/pdol/train.py --problem parabolic --role state
python dl_experiments/sec3_constrained/pdol/train.py --problem parabolic --role adjoint
python dl_experiments/sec3_constrained/pdol/eval_exact.py

# C11 (nonlinear PDE constraint): the same method on the semilinear parabolic
# benchmark, ∂t y - Δy + y(y-0.25)(y+1) = u + f. The state surrogate learns the
# nonlinear map u+f -> y and the adjoint surrogate the two-argument operator
# A(y, p) = (S'(u))*p. Its evaluation instances are generated here.
python dl_experiments/sec3_constrained/pdol/generate_data.py --problem semilinear --role state
python dl_experiments/sec3_constrained/pdol/generate_data.py --problem semilinear --role adjoint
python dl_experiments/sec3_constrained/pdol/generate_data.py --problem semilinear --role instances
python dl_experiments/sec3_constrained/pdol/train.py --problem semilinear --role state
python dl_experiments/sec3_constrained/pdol/train.py --problem semilinear --role adjoint
python dl_experiments/sec3_constrained/pdol/eval_exact.py --problem semilinear
```
