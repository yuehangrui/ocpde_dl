#!/bin/bash
# Full reproduction of all experiments.
set -e

cd /home/yhr/Desktop/dl_ocp_experiments
export PYTHONPATH=/home/yhr/Desktop/dl_ocp_experiments
export CUDA_VISIBLE_DEVICES=0
export PYTORCH_CUDA_ALLOC_CONF=garbage_collection_threshold:0.6,max_split_size_mb:128
export PYTHONUNBUFFERED=1

LOG_FILE="/home/yhr/Desktop/dl_ocp_experiments/master_run.log"
PROGRESS_FILE="/home/yhr/Desktop/dl_ocp_experiments/master_progress.txt"

log() {
    echo "[$(date '+%H:%M:%S')] $*" | tee -a "$LOG_FILE"
}

progress() {
    echo "[$(date '+%H:%M:%S')] $*" > "$PROGRESS_FILE"
    log "$*"
}

progress "Phase 1/3: Generating training data..."

# 1a: Unconstrained semilinear grid data → neural_operator/data/
progress "1a: Generating UC semilinear grid data (train=10000, val=1000, test=500)..."
for mode in train val test; do
    log "Running: dl_experiments/data_generation/gen_uc_semilinear_grid.py --mode $mode"
    python dl_experiments/data_generation/gen_uc_semilinear_grid.py --mode "$mode" >> "$LOG_FILE" 2>&1
    log "1a $mode done."
done
log "1a all done."

# 1b: Constrained grid data → constrained_operator/data/
progress "1b: Generating CC linear grid data (train=10000, val=1000, test=500)..."
log "Running: dl_experiments/data_generation/gen_cc_linear_grid.py"
python dl_experiments/data_generation/gen_cc_linear_grid.py >> "$LOG_FILE" 2>&1
log "1b done."

# 1c: RB-DINO FEM data → data_files/
progress "1c: Generating RB-DINO semilinear FEM data (train=4096, val=500, test=100)..."
log "Running: dl_experiments/data_generation/gen_rb_semilinear_fem.py"
python dl_experiments/data_generation/gen_rb_semilinear_fem.py >> "$LOG_FILE" 2>&1
log "1c done."

progress "Phase 2/3: Training all models..."

progress "2a: E7 PINN semilinear α-sweep (6α × 3 methods)..."
log "Running: PINN semilinear sweep"
python dl_experiments/sec2_unconstrained/pinn/run_pinn_uc.py \
    --problem semilinear --mode sweep --axis alpha \
    --values 1e-5,1e-4,1e-3,1e-2,1e-1,1 \
    --methods kkt,direct,alm >> "$LOG_FILE" 2>&1
log "2a done."

progress "2b: E7 PINN elliptic α-sweep (6α × 3 methods)..."
log "Running: PINN elliptic sweep"
python dl_experiments/sec2_unconstrained/pinn/run_pinn_uc.py \
    --problem elliptic --mode sweep --axis alpha \
    --values 1e-5,1e-4,1e-3,1e-2,1e-1,1 \
    --methods kkt,direct,alm >> "$LOG_FILE" 2>&1
log "2b done."

progress "2c: E7 PINN parabolic α-sweep (6α × 3 methods)..."
log "Running: PINN parabolic sweep"
python dl_experiments/sec2_unconstrained/pinn/run_pinn_uc.py \
    --problem parabolic --mode sweep --axis alpha \
    --values 1e-5,1e-4,1e-3,1e-2,1e-1,1 \
    --methods kkt,direct,alm >> "$LOG_FILE" 2>&1
log "2c done."

# 2d: branch/trunk models are refined with float64 full-batch L-BFGS after training
progress "2d: E7 Unconstrained Operator Learning (5 models × 3 seeds)..."
for seed in 42 43 44; do
    out=neural_operator/checkpoints/seed${seed}
    for model in deeponet fedonet fno mimoonet mimofedonet; do
        progress "2d: Training $model (unconstrained, seed $seed)..."
        log "Running: train_${model} --seed $seed"
        case $model in
            deeponet|fedonet|fno)
                trainer=(python dl_experiments/sec2_unconstrained/operator_learning/train_${model}.py)
                ;;
            mimoonet|mimofedonet)
                trainer=(python dl_experiments/sec2_unconstrained/operator_learning/train_mimoonet.py --model $model)
                ;;
        esac
        "${trainer[@]}" --data-dir neural_operator/data --out-dir $out --seed $seed \
            >> "$LOG_FILE" 2>&1
        if [ "$model" != fno ]; then
            "${trainer[@]}" --data-dir neural_operator/data --out-dir $out \
                --refine-from $out/${model}_grid.pt >> "$LOG_FILE" 2>&1
        fi
        log "2d: $model (seed $seed) done."
    done
done

# 2e: RB-NO (no derivative information) replays the FEM reference of the RB-DINO run
progress "2e: RB-DINO / RB-NO training (49-source semilinear, 2400 epochs) and evaluation (alpha = 0, 1e-5)..."
log "Running: dl_experiments/sec2_unconstrained/rb_dino/train.py --seed 42"
python dl_experiments/sec2_unconstrained/rb_dino/train.py --seed 42 >> "$LOG_FILE" 2>&1
log "Running: dl_experiments/sec2_unconstrained/rb_dino/train.py --seed 42 --skip-jrr --lam 0 --name semilinear_nojac"
python dl_experiments/sec2_unconstrained/rb_dino/train.py --seed 42 --skip-jrr --lam 0 --name semilinear_nojac >> "$LOG_FILE" 2>&1
for alpha in 0 1e-5; do
    if [ "$alpha" = 0 ]; then budget="--maxiter 3000 --match-reference-iterations"; else budget="--match-reference-iterations"; fi
    log "Running: dl_experiments/sec2_unconstrained/rb_dino/solve_ocp.py --alpha $alpha $budget"
    python dl_experiments/sec2_unconstrained/rb_dino/solve_ocp.py --seed 42 --alpha $alpha $budget --workers 20 \
        --output checkpoints/rb_dino_eval_alpha$alpha >> "$LOG_FILE" 2>&1
    python dl_experiments/sec2_unconstrained/rb_dino/solve_ocp.py --seed 42 --name semilinear_nojac --alpha $alpha $budget \
        --output checkpoints/rb_nojac_eval_alpha$alpha \
        --reference-cache checkpoints/rb_dino_eval_alpha$alpha >> "$LOG_FILE" 2>&1
done
for name in dino nojac; do
    python dl_experiments/sec2_unconstrained/rb_dino/solve_ocp.py --seed 42 --name semilinear_$name --operator-accuracy \
        --output checkpoints/rb_${name}_operator_accuracy >> "$LOG_FILE" 2>&1
done
python dl_experiments/sec2_unconstrained/rb_dino/solve_ocp.py --table checkpoints/rb_dino_eval_alpha0 checkpoints/rb_nojac_eval_alpha0 \
    checkpoints/rb_dino_eval_alpha1e-5 checkpoints/rb_nojac_eval_alpha1e-5 \
    checkpoints/rb_dino_operator_accuracy checkpoints/rb_nojac_operator_accuracy >> "$LOG_FILE" 2>&1
log "2e done."

progress "2f: C7 OSNN vs ADMM-PINN..."
log "Running: run_osnn_vs_admm.py"
python dl_experiments/sec3_constrained/solution_learning/run_osnn_vs_admm.py \
    >> "$LOG_FILE" 2>&1
log "2f done."

progress "2g: C8 Constrained Operator Learning (5 models)..."
for model in deeponet fedonet fno mimoonet mimofedonet; do
    progress "2g: Training $model (constrained)..."
    log "Running: dl_experiments/sec3_constrained/operator_learning/train_all.py --model $model"
    python dl_experiments/sec3_constrained/operator_learning/train_all.py --model "$model" \
        >> "$LOG_FILE" 2>&1
    log "2g: $model done."
done

progress "Phase 3/3: C9 Hybrid iUzawa..."

bash dl_experiments/sec3_constrained/hybrid_inuzawa/run_c9.sh \
    >> "$LOG_FILE" 2>&1
log "C9 done."

progress "Phase 4: Generating LaTeX tables..."

log "Generating PINN tables/figures..."
python dl_experiments/sec2_unconstrained/pinn/plot_pinn_results.py >> "$LOG_FILE" 2>&1

log "Generating operator comparison tables..."
for seed in 42 43 44; do
    python dl_experiments/sec2_unconstrained/operator_learning/evaluate_models.py --data-dir neural_operator/data \
        --ckpt-dir neural_operator/checkpoints/seed${seed} >> "$LOG_FILE" 2>&1
done

progress "DONE: All experiments completed successfully!"
log "============================================"
log "ALL EXPERIMENTS COMPLETE"
log "============================================"
