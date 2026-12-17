"""Shared protocol of dl_experiments/sec2_unconstrained/operator_learning/.

Re-exports the operator networks and defines SurveyOperator, data loading, the
per-instance M-norm test metric and the float64 L-BFGS refinement of branch/trunk
networks.
"""

import os

from neural_operator.deeponet import DeepONet, FEDONet
from neural_operator.mimoonet import MIMOONet, MIMOFEDONet
from neural_operator.fno import FNO2d, SpectralConv2d, grid_to_fem
from iuzawa_net import FNO
from neural_operator.dino_loss import GridKKTLoss, ReducedJacobianLoss
from neural_operator.dino_basis import OutputPCABasis, InputPCABasis, InputDISBasis
try:
    from rb_dino import RB_DINO
except ImportError:
    RB_DINO = None  # optional; only evaluate_models.py uses it


import json
import math
import random
import time

import numpy as np
import torch
from torch import nn

SURVEY_ALPHA = 1e-3


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


class SurveyOperator(nn.Module):
    """Channel normalization around an explicitly configured operator network.

    Inputs (B, 2, 33, 33) = (f, y_d) are divided by their training RMS; the
    network predicts (y, p/sqrt(alpha)) / output RMS. Grid arrays use
    [row_y, column_x]; query coordinates are (x, y).
    """

    def __init__(self, name, input_scale, output_scale):
        super().__init__()
        self.name = name
        self.register_buffer(
            "input_scale",
            torch.as_tensor(input_scale, dtype=torch.float32).reshape(1, 2, 1, 1))
        self.register_buffer(
            "output_scale",
            torch.as_tensor(output_scale, dtype=torch.float32).reshape(1, 2, 1, 1))
        if name == "fno":
            self.network = FNO(domain_dim=2, input_channels=2, output_channels=2, layers=4,
                               modes=(12, 12), width=32, width_pre_proj=128,
                               train_res=(33, 33), padding=(3, 3))
        elif name in {"deeponet", "fedonet"}:
            cls = DeepONet if name == "deeponet" else FEDONet
            self.network = cls(1089, 56, (300,) * 3, (300,) * 3, alpha=SURVEY_ALPHA,
                               branch_mode="joint", out_dim=2)
        else:
            cls = {"mimoonet": MIMOONet, "mimofedonet": MIMOFEDONet}[name]
            self.network = cls(1089, 56, (300,) * 3, (300,) * 3, alpha=SURVEY_ALPHA,
                               branch_mode="shared_split")
        axis = torch.linspace(0, 1, 33)
        row, column = torch.meshgrid(axis, axis, indexing="ij")
        self.register_buffer("coordinates", torch.stack([column, row], -1).reshape(-1, 2))

    def forward(self, inputs):
        normalized = inputs / self.input_scale
        if self.name == "fno":
            prediction = self.network(normalized.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        else:
            prediction = self.network(normalized[:, 0].flatten(1),
                                      normalized[:, 1].flatten(1), self.coordinates)
            prediction = prediction.transpose(1, 2).reshape(-1, 2, 33, 33)
        return prediction * self.output_scale


def load_fields(data_dir, split, device, dtype=torch.float32, prefix="grid_semilinear"):
    """Return inputs (f, y_d) and targets (y, p/sqrt(alpha)), each (N, 2, 33, 33)."""
    data = np.load(os.path.join(data_dir, f"{prefix}_{split}.npz"))
    inputs = np.stack([data["f"], data["yd"]], axis=1)
    target = np.stack([data["y"], data["p"] / math.sqrt(SURVEY_ALPHA)], axis=1)
    return [torch.as_tensor(value, dtype=dtype, device=device) for value in (inputs, target)]


def predict(model, inputs, batch_size):
    with torch.no_grad():
        return torch.cat([model(part) for part in inputs.split(batch_size)])


def relative_channels(prediction, target):
    """Global relative L2 errors of the (y, p/sqrt(alpha)) channels."""
    return ((prediction - target).square().sum((0, 2, 3))
            / target.square().sum((0, 2, 3))).sqrt().tolist()


def evaluate_test(model, data_dir, device, batch_size, output_dir=None, prefix="grid_semilinear"):
    """Return per-instance relative M-norm and grid L2 test errors of y, u, p."""
    from data_gen._semilinear_ncg import SemilinearFEM, _build_grid_to_fem_mapping
    from fem.mesh import CoarsePartition, Mesh, initial_mesh
    from fem.mg import MgTorch

    inputs, _ = load_fields(data_dir, "test", device, next(model.parameters()).dtype, prefix)
    prediction = predict(model, inputs, batch_size).cpu().numpy().astype(float)
    target_file = np.load(os.path.join(data_dir, f"{prefix}_test.npz"))
    mapping = _build_grid_to_fem_mapping()
    rows, columns = mapping[3:5]
    solver = SemilinearFEM.from_hierarchy(
        MgTorch(initial_mesh(CoarsePartition(), Mesh()), refinement_n=5))
    metrics = {}
    for channel, key, scale in [(0, "y", 1), (1, "u", -1 / math.sqrt(SURVEY_ALPHA)),
                                (1, "p", math.sqrt(SURVEY_ALPHA))]:
        inferred = prediction[:, channel, rows, columns] * scale
        target = target_file[key][:, rows, columns]
        errors = np.array([solver.mass_norm(a - b) / max(solver.mass_norm(b), 1e-30)
                           for a, b in zip(inferred, target)])
        inferred_grid = prediction[:, channel] * scale
        target_grid = target_file[key]
        grid_errors = np.linalg.norm((inferred_grid - target_grid).reshape(len(prediction), -1), axis=1) \
            / np.maximum(np.linalg.norm(target_grid.reshape(len(prediction), -1), axis=1), 1e-30)
        metrics[key] = {
            "mean_relative_M_error": float(errors.mean()),
            "std_population": float(errors.std()),
            "maximum": float(errors.max()),
            "per_sample": errors.tolist(),
            "mean_relative_grid_l2_error": float(grid_errors.mean()),
            "std_relative_grid_l2_error": float(grid_errors.std()),
            "per_sample_grid_l2": grid_errors.tolist(),
        }
    if output_dir is not None:
        np.savez_compressed(os.path.join(output_dir, f"{model.name}_test_predictions.npz"),
                            prediction_y_p_over_sqrt_alpha=prediction)
    return metrics


def _refinement_objective(model, inputs, targets, batch_size, backward=False):
    """Accumulate the exact full-data mean and gradient in fixed-order chunks."""
    total = inputs.new_zeros(())
    for start in range(0, len(inputs), batch_size):
        stop = min(len(inputs), start + batch_size)
        prediction = model(inputs[start:stop])
        loss = ((prediction - targets[start:stop]) / model.output_scale).square().mean()
        loss = loss * ((stop - start) / len(inputs))
        if backward:
            loss.backward()
        total += loss.detach()
    return total


def _check_chunked_gradient(model, inputs, targets):
    """Check every gradient against a direct batch, plus a directional difference."""
    inputs, targets = inputs[:32], targets[:32]
    model.zero_grad(set_to_none=True)
    direct = ((model(inputs) - targets) / model.output_scale).square().mean()
    direct.backward()
    expected = torch.cat([p.grad.flatten() for p in model.parameters()])
    model.zero_grad(set_to_none=True)
    actual_loss = _refinement_objective(model, inputs, targets, 11, backward=True)
    actual = torch.cat([p.grad.flatten() for p in model.parameters()])
    relative = float((actual - expected).norm() / expected.norm().clamp_min(1e-30))
    loss_difference = float((actual_loss - direct.detach()).abs())
    parameters = list(model.parameters())
    original = torch.nn.utils.parameters_to_vector(parameters).detach().clone()
    generator = torch.Generator(device=original.device).manual_seed(99331)
    direction = torch.randn(original.shape, generator=generator, device=original.device,
                            dtype=original.dtype)
    direction /= direction.norm()
    epsilon = 1e-5
    with torch.no_grad():
        torch.nn.utils.vector_to_parameters(original + epsilon * direction, parameters)
        plus = _refinement_objective(model, inputs, targets, 11)
        torch.nn.utils.vector_to_parameters(original - epsilon * direction, parameters)
        minus = _refinement_objective(model, inputs, targets, 11)
        torch.nn.utils.vector_to_parameters(original, parameters)
    finite_difference = float((plus - minus) / (2 * epsilon))
    analytic = float(expected @ direction)
    discrepancy = abs(finite_difference - analytic) / max(abs(analytic), abs(finite_difference), 1e-10)
    if relative > 1e-10 or loss_difference > 1e-12 or discrepancy > 1e-4:
        raise RuntimeError(f"Chunked objective check failed: {relative}, "
                           f"{loss_difference}, {discrepancy}")
    model.zero_grad(set_to_none=True)
    return {"status": "passed", "gradient_relative_difference": relative,
            "loss_absolute_difference": loss_difference,
            "directional_finite_difference": finite_difference,
            "directional_autograd": analytic, "directional_relative_difference": discrepancy,
            "parameters_checked": len(expected)}


def refine_survey_operator(parent_path, data_dir, out_path, device, smoke=False,
                           prefix="grid_semilinear"):
    """Continue a branch/trunk checkpoint with deterministic float64 full-batch L-BFGS.

    The objective is the normalized training MSE. Validation alone selects the
    checkpoint (the parent included) and stops the run: target errors met twice in
    a row, a validation plateau, L-BFGS numerical convergence, or the iteration cap.
    """
    device = torch.device(device)
    parent = torch.load(parent_path, map_location=device, weights_only=False)
    parent_config = parent["config"]
    if parent_config["model"] == "fno":
        raise ValueError("This protocol is for smooth branch/trunk networks only")
    seed_everything(parent_config["seed"])
    config = {**parent_config, "dtype": "float64", "device": str(device),
              "refinement": "full_batch_lbfgs", "parent_checkpoint": str(parent_path),
              "parent_selected_epoch": parent["epoch"], "optimizer": "L-BFGS", "lr": 1.0,
              "history_size": 20, "max_iter_per_block": 25,
              "max_total_iterations": 2 if smoke else 6000, "tolerance_grad": 1e-12,
              "tolerance_change": 1e-15, "line_search": "strong_wolfe", "closure_batch_size": 1024}
    model = SurveyOperator(config["model"], config["input_scale"], config["output_scale"]).to(
        device=device, dtype=torch.float64)
    model.load_state_dict(parent["model"])
    model.eval()
    training, validation = [load_fields(data_dir, split, device, torch.float64, prefix)
                            for split in ("train", "val")]
    if smoke:
        training = [x[:32] for x in training]
        validation = [x[:8] for x in validation]
    gradient_check = _check_chunked_gradient(model, *training)
    optimizer = torch.optim.LBFGS(model.parameters(), lr=1.0, max_iter=25, max_eval=40,
                                  history_size=20, tolerance_grad=1e-12, tolerance_change=1e-15,
                                  line_search_fn="strong_wolfe")
    state = {"best": float("inf"), "significant_best": float("inf"), "no_progress": 0,
             "passed_in_a_row": 0, "closure_calls": 0, "training_seconds": 0.0}
    history = []

    def checkpoint(allocated):
        with torch.no_grad():
            inferred = predict(model, validation[0], 1024)
            val_loss = float(((inferred - validation[1]) / model.output_scale).square().mean())
            relative = relative_channels(inferred, validation[1])
            train_loss = float(_refinement_objective(model, *training, 1024))
        opt_state = next(iter(optimizer.state.values()), {})
        row = {"allocated_iterations": allocated, "actual_iterations": int(opt_state.get("n_iter", 0)),
               "closure_calls": state["closure_calls"], "training_normalized_mse": train_loss,
               "validation_normalized_mse": val_loss, "validation_relative_y_u": relative,
               "training_seconds": state["training_seconds"]}
        passed = relative[0] <= 0.005 and relative[1] <= 0.01
        state["passed_in_a_row"] = state["passed_in_a_row"] + 1 if passed else 0
        if val_loss < state["significant_best"] * (1 - 1e-4):
            state["significant_best"], state["no_progress"] = val_loss, 0
        else:
            state["no_progress"] += 1
        if val_loss < state["best"]:
            state["best"] = val_loss
            torch.save({"model": model.state_dict(), "config": config, "epoch": allocated,
                        "phase": "lbfgs_refinement", "validation": row}, out_path)
        history.append(row)
        print(json.dumps(row), flush=True)
        return row

    checkpoint(0)
    stopping_reason = "allocated_iteration_limit"
    previous_iterations = 0
    for block_start in range(0, config["max_total_iterations"], 25):
        allocated = min(config["max_total_iterations"], block_start + 25)
        optimizer.param_groups[0]["max_iter"] = allocated - block_start

        def closure():
            optimizer.zero_grad(set_to_none=True)
            loss = _refinement_objective(model, *training, 1024, backward=True)
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite full-data loss")
            state["closure_calls"] += 1
            return loss

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        started = time.perf_counter()
        optimizer.step(closure)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        state["training_seconds"] += time.perf_counter() - started
        row = checkpoint(allocated)
        if state["passed_in_a_row"] >= 2:
            stopping_reason = "validation_targets_met_twice"
            break
        if row["actual_iterations"] - previous_iterations <= 1 and block_start > 0:
            stopping_reason = "lbfgs_numerical_convergence"
            break
        if state["no_progress"] >= 20:
            stopping_reason = "validation_improvement_plateau"
            break
        previous_iterations = row["actual_iterations"]
    selected = torch.load(out_path, map_location=device, weights_only=False)
    model.load_state_dict(selected["model"])
    test = evaluate_test(model, data_dir, device, 1024, prefix=prefix)
    relative = selected["validation"]["validation_relative_y_u"]
    return {"status": "completed", "selected_allocated_iterations": selected["epoch"],
            "validation": selected["validation"],
            "validation_targets_met": relative[0] <= 0.005 and relative[1] <= 0.01,
            "test": test, "objective_gradient_check": gradient_check,
            "refinement_training_seconds": state["training_seconds"],
            "actual_lbfgs_iterations": row["actual_iterations"],
            "closure_calls": state["closure_calls"], "stopping_reason": stopping_reason,
            "history": history}
