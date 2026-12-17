#!/usr/bin/env python3
"""Semilinear OCP: FEM reference vs RB-DINO surrogate on reachable targets.

Problem:
    min_z  ½||y(z) - yd||²_M + (α/2)||z||²_2
    s.t.   -Δy + y³ = f + Σ_{i=1}^{49} z_i · source_i(x),   z ∈ ℝ^49

Twenty fixed test problems: forcing f = test sample i, desired state
yd = y(z*) with z* ~ U[-1, 1]^49 (seed 2026081307); for α = 0 the exact
discrete optimum is z* with J = 0. Both optimizers are L-BFGS-B from z = 0 on
the unscaled objectives (maxiter 5000, gtol 0, ftol 0, maxls 30), i.e. they
run until the objective can no longer be decreased or maxiter is reached.

FEM reference:  Newton(state) + exact transpose adjoint, float64 on CPU, with
                the reaction discretization recorded in the checkpoint
                (lumped: Newton–PCG; consistent: sparse LU).
Surrogate:      RB-DINO state + autodiff gradient, float64 CPU inference.
The penalty (α/2)||z||² and its gradient αz are added exactly to both.

Metrics per instance: state/control/coefficient errors to the known reachable
target and to the optimized FEM reference, objective reduction, termination, time.
--name selects the checkpoint <name>_seed<seed>.pt (semilinear_dino: RB-DINO;
semilinear_nojac: the same architecture trained without derivative information).
--operator-accuracy reports the operator's own relative state and Jacobian errors
on the held-out test samples instead.

Usage:
    python dl_experiments/sec2_unconstrained/rb_dino/solve_ocp.py --alpha 0 \
        --maxiter 3000 --match-reference-iterations --workers 20 --output EVAL_alpha0
    python dl_experiments/sec2_unconstrained/rb_dino/solve_ocp.py --alpha 1e-5 \
        --match-reference-iterations --workers 20 --output EVAL_alpha1e-5
    python dl_experiments/sec2_unconstrained/rb_dino/solve_ocp.py --alpha 0 \
        --name semilinear_nojac --maxiter 3000 --match-reference-iterations \
        --output NOJAC_alpha0 --reference-cache EVAL_alpha0
    python dl_experiments/sec2_unconstrained/rb_dino/solve_ocp.py \
        --operator-accuracy --output ACC_dino
    python dl_experiments/sec2_unconstrained/rb_dino/solve_ocp.py \
        --table EVAL_alpha0 NOJAC_alpha0 ACC_dino ...
        # → tables/rb_dino_results.tex, tables/rb_dino_operator_accuracy.tex
"""

import argparse, json, multiprocessing, os, sys, time
from concurrent.futures import ProcessPoolExecutor
from types import SimpleNamespace
import numpy as np
import torch
from scipy.optimize import minimize
from scipy.sparse.linalg import splu

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))

from fem.mesh import CoarsePartition, Mesh, initial_mesh
from fem.mg import MgTorch
from rb_dino.source_basis import build_source_basis
from rb_dino.model import RB_DINO
from rb_dino.ocp import GoldOCPSolver, SurrogateOCPSolver
from rb_dino.state_jvp import LumpedReactionFEM
from data_gen._semilinear_ncg import SemilinearFEM

_MODULE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
DATA_DIR = os.path.join(_MODULE_DIR, "data_files")
CKPT_DIR = os.path.join(_MODULE_DIR, "checkpoints")
TABLE_PATH = os.path.join(_MODULE_DIR, "tables", "rb_dino_results.tex")
ACCURACY_TABLE_PATH = os.path.join(_MODULE_DIR, "tables", "rb_dino_operator_accuracy.tex")


def _write_json(path, value):
    with open(path, "w") as fh:
        json.dump(value, fh, indent=2)


def _load_context(args):
    """Load the checkpoint, model, FEM hierarchy, sources and forcing."""
    torch.set_num_threads(1)
    checkpoint_path = os.path.join(args.ckpt_dir, f"{args.name}_seed{args.seed}.pt")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    reaction = checkpoint["config"].get("reaction", "consistent")
    if reaction not in {"consistent", "lumped"}:
        raise ValueError(f"Unsupported reaction discretization: {reaction}")
    model = RB_DINO(
        np.load(os.path.join(args.data_dir, "semilinear_Psi.npy")),
        np.load(os.path.join(args.data_dir, "semilinear_Phi.npy")),
        checkpoint["config"]["hidden_dim"],
        "softplus",
    ).double()
    model.load_state_dict(checkpoint["model"])
    model.eval()
    hierarchy = MgTorch(initial_mesh(CoarsePartition(), Mesh()), refinement_n=5)
    sources = build_source_basis(hierarchy, 49).astype(np.float64)
    sources /= np.maximum(sources.max(axis=1, keepdims=True), 1e-10)
    forcing = np.load(os.path.join(args.data_dir, "semilinear_test.npz"))["f_fem"].astype(float)
    options = {"maxiter": args.maxiter, "gtol": args.gtol, "ftol": args.ftol, "maxls": args.maxls}
    return SimpleNamespace(args=args, checkpoint_path=checkpoint_path, reaction=reaction,
                           lumped=reaction == "lumped", model=model, hierarchy=hierarchy,
                           sources=sources, forcing=forcing, options=options)


def _reference_case(ctx, index, exact_coefficients, entry):
    """Return the reachable target and the (optionally cached) FEM reference."""
    args, hierarchy, sources, lumped, options = ctx.args, ctx.hierarchy, ctx.sources, ctx.lumped, ctx.options
    f = ctx.forcing[index]
    target_solver = GoldOCPSolver(
        hierarchy, f, np.zeros(hierarchy.n_free), sources, "cpu",
        lumped_reaction_cg=lumped
    )
    desired = target_solver.solve_state(exact_coefficients)
    reference = GoldOCPSolver(
        hierarchy, f, desired, sources, "cpu", lumped_reaction_cg=lumped, alpha=args.alpha
    )
    initial_objective = reference.objective(np.zeros(49))[0]
    if initial_objective <= 1e-30:
        raise RuntimeError("Degenerate zero-initialization objective")
    if entry is None:
        start = time.perf_counter()
        result_reference = minimize(reference.objective, np.zeros(49), jac=True,
                                    method="L-BFGS-B", options=options)
        reference_seconds = time.perf_counter() - start
        state_reference = reference.solve_state(result_reference.x)
        normalized_gradient = np.linalg.norm(result_reference.jac, ord=np.inf) / initial_objective
    else:
        if entry["forcing_index"] != index:
            raise ValueError("Cached reference case index differs")
        with np.load(os.path.join(args.reference_cache, f"case_{index:02d}.npz")) as case:
            if not all(np.array_equal(case[key], value) for key, value in (
                ("forcing", f), ("desired", desired),
                ("exact_coefficients", exact_coefficients),
            )):
                raise ValueError(f"Cached reference arrays differ for case {index}")
            coeff = case["reference_coefficients"]
            state_reference = case["reference_state"]
        recomputed = reference.solve_state(coeff)
        if not np.allclose(state_reference, recomputed, rtol=1e-10, atol=1e-12):
            raise ValueError(f"Cached reference of case {index} could not be replayed")
        result_reference = SimpleNamespace(
            x=coeff, success=entry["reference_success"], message=entry["reference_message"],
            nit=entry["reference_iterations"], nfev=entry.get("reference_function_evaluations"),
        )
        reference_seconds = entry["reference_seconds"]
        normalized_gradient = entry["reference_normalized_gradient_inf"]
    return SimpleNamespace(desired=desired, initial_objective=initial_objective, state=state_reference,
                           x=np.asarray(result_reference.x), success=bool(result_reference.success),
                           message=str(result_reference.message), nit=int(result_reference.nit),
                           nfev=None if result_reference.nfev is None else int(result_reference.nfev),
                           seconds=reference_seconds, normalized_gradient=float(normalized_gradient))


def _evaluate_case(ctx, index, exact_coefficients, ref):
    """Optimize with RB-DINO, save the arrays and return the comparison record."""
    args, hierarchy, sources, lumped, options = ctx.args, ctx.hierarchy, ctx.sources, ctx.lumped, ctx.options
    f = ctx.forcing[index]
    desired, initial_objective = ref.desired, ref.initial_objective
    reference = GoldOCPSolver(
        hierarchy, f, desired, sources, "cpu", lumped_reaction_cg=lumped, alpha=args.alpha
    )
    surrogate = SurrogateOCPSolver(ctx.model, f, desired, hierarchy.M_free, "cpu", alpha=args.alpha)
    if args.match_reference_iterations:
        options = {**options, "maxiter": ref.nit}
    start = time.perf_counter()
    result_surrogate = minimize(surrogate.objective, np.zeros(49), jac=True,
                                method="L-BFGS-B", options=options)
    surrogate_seconds = time.perf_counter() - start
    result_reference, state_reference = ref, ref.state
    reference_seconds, normalized_gradient = ref.seconds, ref.normalized_gradient
    state_surrogate = reference.solve_state(result_surrogate.x)
    control_surrogate, control_reference = [
        result.x @ sources for result in [result_surrogate, result_reference]
    ]
    norm = reference.solver.mass_norm
    objective_surrogate = reference.objective(result_surrogate.x)[0]
    objective_reference = reference.objective(result_reference.x)[0]
    row = {
        "forcing_index": index,
        "state_relative_M_error": norm(state_surrogate - desired) / max(norm(desired), 1e-30),
        "state_relative_M_error_to_optimized_reference":
            norm(state_surrogate - state_reference) / max(norm(state_reference), 1e-30),
        "control_field_relative_M_error":
            norm(control_surrogate - exact_coefficients @ sources)
            / max(norm(exact_coefficients @ sources), 1e-30),
        "coefficient_relative_l2_error": float(
            np.linalg.norm(result_surrogate.x - exact_coefficients)
            / max(np.linalg.norm(exact_coefficients), 1e-30)),
        "objective_relative_error": abs(objective_surrogate) / max(initial_objective, 1e-30),
        "surrogate_state_error_to_exact_target": norm(state_surrogate - desired) / max(norm(desired), 1e-30),
        "reference_state_error_to_exact_target": norm(state_reference - desired) / max(norm(desired), 1e-30),
        "surrogate_seconds": surrogate_seconds,
        "reference_seconds": reference_seconds,
        "speedup": reference_seconds / surrogate_seconds,
        "reference_accuracy_target_met": norm(state_reference - desired) / max(norm(desired), 1e-30) <= 1e-6,
        "surrogate_success": bool(result_surrogate.success),
        "reference_success": bool(result_reference.success),
        "surrogate_message": str(result_surrogate.message),
        "reference_message": str(result_reference.message),
        "surrogate_iterations": int(result_surrogate.nit),
        "reference_iterations": int(result_reference.nit),
        "surrogate_function_evaluations": int(result_surrogate.nfev),
        "reference_function_evaluations": result_reference.nfev,
        "surrogate_normalized_gradient_inf": float(
            np.linalg.norm(result_surrogate.jac, ord=np.inf) / initial_objective),
        "reference_normalized_gradient_inf": float(normalized_gradient),
        "control_field_relative_M_error_to_optimized_reference":
            norm(control_surrogate - control_reference) / max(norm(control_reference), 1e-30),
        "coefficient_relative_l2_error_to_optimized_reference":
            float(np.linalg.norm(result_surrogate.x - result_reference.x)
                  / max(np.linalg.norm(result_reference.x), 1e-30)),
        "objective_relative_difference_to_optimized_reference":
            abs(objective_surrogate - objective_reference) / initial_objective,
        "surrogate_outside_training_range": bool(np.any(np.abs(result_surrogate.x) > 4)),
        "reference_outside_training_range": bool(np.any(np.abs(result_reference.x) > 4)),
    }
    np.savez_compressed(
        os.path.join(args.output, f"case_{index:02d}.npz"),
        forcing=f,
        desired=desired,
        exact_coefficients=exact_coefficients,
        surrogate_coefficients=result_surrogate.x,
        reference_coefficients=result_reference.x,
        surrogate_state_recomputed_by_FEM=state_surrogate,
        reference_state=state_reference,
    )
    print(json.dumps(row), flush=True)
    return row


_WORKER_CONTEXT = None


def _init_worker(arguments):
    global _WORKER_CONTEXT
    _WORKER_CONTEXT = _load_context(SimpleNamespace(**arguments))


def _worker_reference(index, exact_coefficients, entry):
    return _reference_case(_WORKER_CONTEXT, index, exact_coefficients, entry)


def operator_accuracy(args):
    """Report the relative state and Jacobian errors on the test samples (float64).

    state:            ||G_θ(x) - G(x)||_M / ||G(x)||_M
    jacobian:         ||J_latent(x) - Φᵀ DG(x) Ψ||_F / ||Φᵀ DG(x) Ψ||_F
    control jacobian: ||∂_z G_θ(x) - ∂_z G(x)||_(M,F) / ||∂_z G(x)||_(M,F)

    DG is the exact derivative of the training discretization, from the
    linearization H(y) = K + 3 R diag(y²).
    """
    ctx = _load_context(args)
    hierarchy, sources, model = ctx.hierarchy, ctx.sources, ctx.model
    solver = LumpedReactionFEM(hierarchy, "cpu") if ctx.lumped else SemilinearFEM.from_hierarchy(hierarchy)
    prepared = np.load(os.path.join(args.data_dir, "semilinear_prepared_states.npz"))
    if str(prepared["reaction"]) != ctx.reaction:
        raise ValueError(f"Prepared states use the {prepared['reaction']} reaction, "
                         f"the checkpoint {ctx.reaction}")
    test = np.load(os.path.join(args.data_dir, "semilinear_test.npz"))
    inputs = np.concatenate([test["f_fem"], test["z"]], axis=1).astype(np.float64)
    states = prepared["y_test"]
    Psi = np.load(os.path.join(args.data_dir, "semilinear_Psi.npy"))
    Phi = np.load(os.path.join(args.data_dir, "semilinear_Phi.npy"))
    n, r_U = hierarchy.n_free, Psi.shape[1]
    mass = solver.mass
    directions = np.hstack([mass @ (Psi[:n] + sources.T @ Psi[n:]), mass @ sources.T])
    x = torch.from_numpy(inputs)
    with torch.no_grad():
        predictions = model(x).numpy()
    latent = model.compute_latent_jacobian(x).detach().numpy()
    Phi_model, Psi_z_model = model.Phi.detach().numpy(), model.Psi[n:].detach().numpy()

    def m_norm(values):
        return float(np.sqrt(np.sum(values * (mass @ values))))

    records = []
    for index, state in enumerate(states):
        derivative = splu(solver.state_jacobian(state).tocsc()).solve(directions)
        reduced, control = Phi.T @ derivative[:, :r_U], derivative[:, r_U:]
        control_model = Phi_model @ latent[index] @ Psi_z_model.T
        records.append({
            "sample": index,
            "state_relative_M_error": m_norm(predictions[index] - state) / m_norm(state),
            "jacobian_relative_error": float(np.linalg.norm(latent[index] - reduced) / np.linalg.norm(reduced)),
            "control_jacobian_relative_M_error": m_norm(control_model - control) / m_norm(control),
        })
    names = ["state_relative_M_error", "jacobian_relative_error", "control_jacobian_relative_M_error"]
    summary = {name: {"mean": float(np.mean([r[name] for r in records])),
                      "std_population": float(np.std([r[name] for r in records]))} for name in names}
    protocol = {
        "checkpoint": ctx.checkpoint_path,
        "split": "test",
        "samples": len(records),
        "states": "semilinear_prepared_states.npz y_test (training discretization)",
        "inference": "float64 CPU from float32 trained weights",
        "jacobian_reference": "Exact linearization H(y) = K + 3 R diag(y^2), sparse LU",
        "state_relative_M_error": "||G_theta(x) - G(x)||_M / ||G(x)||_M",
        "jacobian_relative_error": "||J_latent - Phi^T DG Psi||_F / ||Phi^T DG Psi||_F (100 forcing PCA + 49 control directions)",
        "control_jacobian_relative_M_error": "||dG_theta/dz - dG/dz||_(M,F) / ||dG/dz||_(M,F)",
    }
    _write_json(os.path.join(args.output, "OPERATOR_ACCURACY.json"),
                {"status": "completed", "protocol": protocol, "summary": summary, "per_sample": records})
    print(json.dumps(summary, indent=2))


def _sci(value):
    if value == 0:
        return "0"
    exponent = int(np.floor(np.log10(abs(value))))
    return f"{value / 10**exponent:.2f}{{\\times}}10^{{{exponent}}}"


def _plain(value):
    if abs(value) >= 100:
        return f"{value:.0f}"
    text = f"{value:#.3g}"
    return text[:-1] if text.endswith(".") else text


def _alpha(value):
    if value == 0:
        return "0"
    exponent = int(np.floor(np.log10(abs(value))))
    mantissa = value / 10**exponent
    return f"10^{{{exponent}}}" if np.isclose(mantissa, 1) else f"{mantissa:g}{{\\times}}10^{{{exponent}}}"


def _model_label(checkpoint_path):
    with open(checkpoint_path.replace(".pt", ".json")) as fh:
        metadata = json.load(fh)
    return ("RB-DINO" if metadata["lambda_jac"] else "RB-NO"), f"{metadata['n_params']:,}".replace(",", "\\,")


def write_table(directories, path, accuracy_path):
    """Write the LaTeX tabulars (mean and population sd) of evaluation directories.

    Optimization directories (RESULT.json) give one block per α with the shared
    FEM reference and each surrogate; operator-accuracy directories
    (OPERATOR_ACCURACY.json) give one row per surrogate.
    """
    pm = "\\raisebox{2pt}{$\\scriptscriptstyle\\pm %s$}"
    blocks, accuracies = {}, []
    for directory in directories:
        if os.path.exists(os.path.join(directory, "OPERATOR_ACCURACY.json")):
            with open(os.path.join(directory, "OPERATOR_ACCURACY.json")) as fh:
                accuracies.append(json.load(fh))
        else:
            with open(os.path.join(directory, "RESULT.json")) as fh:
                result = json.load(fh)
            blocks.setdefault(result["protocol"]["alpha"], []).append(result)
    if blocks:
        errors = ["state_relative_M_error_to_optimized_reference",
                  "control_field_relative_M_error_to_optimized_reference",
                  "coefficient_relative_l2_error_to_optimized_reference",
                  "objective_relative_difference_to_optimized_reference"]
        lines = ["\\begin{tabular}{@{}llrrrrrrr@{}}", "\\toprule",
                 "$\\alpha$ & Model & $E_y$ & $E_u$ & $E_z$ & $E_J$ & Online time (s) & Time ratio & Params \\\\",
                 "\\midrule"]
        for block, (alpha, results) in enumerate(blocks.items()):
            fem = results[0]["summary"]["reference_seconds"]
            if any(r["summary"]["reference_seconds"] != fem for r in results):
                raise ValueError(f"FEM references differ at alpha = {alpha}")
            if block > 0:
                lines.append("\\midrule")
            lines.append(f"${_alpha(alpha)}$ & High-fidelity FEM & reference & reference & reference & reference"
                         f" & ${_plain(fem['mean'])}$ & $1$ & -- \\\\")
            lines.append(" & & & & & & " + pm % _plain(fem["std_population"]) + " & & \\\\")
            for result in results:
                summary = result["summary"]
                label, params = _model_label(result["protocol"]["checkpoint"])
                surrogate, ratio = summary["surrogate_seconds"], summary["speedup"]
                lines.append("\\addlinespace")
                lines.append(f" & {label} & " + " & ".join(f"${_sci(summary[name]['mean'])}$" for name in errors)
                             + f" & ${_plain(surrogate['mean'])}$ & ${_plain(ratio['mean'])}$ & {params} \\\\")
                lines.append(" & & " + " & ".join(pm % _sci(summary[name]["std_population"]) for name in errors)
                             + " & " + pm % _plain(surrogate["std_population"]) + " & "
                             + pm % _plain(ratio["std_population"]) + " & \\\\")
        lines += ["\\bottomrule", "\\end{tabular}"]
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as fh:
            fh.write("\n".join(lines) + "\n")
        print(f"Saved: {path}")
    if accuracies:
        names = ["state_relative_M_error", "jacobian_relative_error", "control_jacobian_relative_M_error"]
        lines = ["\\begin{tabular}{@{}lrrrr@{}}", "\\toprule",
                 "Model & $\\|\\mathcal G_\\theta-\\mathcal G\\|/\\|\\mathcal G\\|$"
                 " & $\\|D\\mathcal G_\\theta-D\\mathcal G\\|_F/\\|D\\mathcal G\\|_F$"
                 " & $\\|\\partial_z\\mathcal G_\\theta-\\partial_z\\mathcal G\\|_F/\\|\\partial_z\\mathcal G\\|_F$"
                 " & Params \\\\", "\\midrule"]
        for row, accuracy in enumerate(accuracies):
            summary = accuracy["summary"]
            label, params = _model_label(accuracy["protocol"]["checkpoint"])
            if row > 0:
                lines.append("\\addlinespace")
            lines.append(f"{label} & " + " & ".join(f"${_sci(summary[name]['mean'])}$" for name in names)
                         + f" & {params} \\\\")
            lines.append(" & " + " & ".join(pm % _sci(summary[name]["std_population"]) for name in names) + " & \\\\")
        lines += ["\\bottomrule", "\\end{tabular}"]
        os.makedirs(os.path.dirname(accuracy_path), exist_ok=True)
        with open(accuracy_path, "w") as fh:
            fh.write("\n".join(lines) + "\n")
        print(f"Saved: {accuracy_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate RB-DINO on the fixed twenty reachable-target problems")
    parser.add_argument("--data-dir", default=DATA_DIR)
    parser.add_argument("--ckpt-dir", default=CKPT_DIR)
    parser.add_argument("--seed", type=int, default=42,
                        help="training seed of checkpoint <name>_seed<seed>.pt")
    parser.add_argument("--name", default="semilinear_dino",
                        help="checkpoint name (semilinear_dino: RB-DINO; "
                             "semilinear_nojac: no derivative information)")
    parser.add_argument("--output", default=None, help="fresh evaluation directory")
    parser.add_argument("--alpha", type=float, default=0.0, help="weight of ||z||^2/2")
    parser.add_argument("--samples", type=int, default=20)
    parser.add_argument("--maxiter", type=int, default=5000)
    parser.add_argument("--gtol", type=float, default=0.0)
    parser.add_argument("--ftol", type=float, default=0.0)
    parser.add_argument("--maxls", type=int, default=30)
    parser.add_argument("--match-reference-iterations", action="store_true",
                        help="run as many L-BFGS-B iterations as the FEM reference")
    parser.add_argument("--workers", type=int, default=1,
                        help="processes for the FEM references (surrogate: serial)")
    parser.add_argument("--reference-cache", default=None,
                        help="evaluation directory whose FEM references are reused")
    parser.add_argument("--operator-accuracy", action="store_true",
                        help="report state and Jacobian errors on the test samples")
    parser.add_argument("--table", nargs="+", default=None, metavar="DIR",
                        help="write the LaTeX tables of these directories and exit")
    parser.add_argument("--table-out", default=TABLE_PATH)
    parser.add_argument("--accuracy-table-out", default=ACCURACY_TABLE_PATH)
    args = parser.parse_args()
    if args.table:
        write_table(args.table, args.table_out, args.accuracy_table_out)
        return
    if args.output is None:
        parser.error("--output is required for an evaluation")
    os.makedirs(args.output, exist_ok=False)
    if args.operator_accuracy:
        operator_accuracy(args)
        return
    ctx = _load_context(args)
    if not 1 <= args.samples <= len(ctx.forcing):
        raise ValueError("Invalid number of independent test cases")
    plan = {
        "checkpoint": ctx.checkpoint_path,
        "seed": 2026081307,
        "forcing_indices": list(range(args.samples)),
        "desired_coefficients": "Uniform[-1,1]^49",
        "control_domain": "Unbounded R^49",
        "alpha": args.alpha,
        "objective": "1/2 ||y(z) - y_d||_M^2 + alpha/2 ||z||_2^2",
        "optimizer": "L-BFGS-B",
        "optimizer_options": ctx.options,
        "initialization": "Zero for both optimizers",
        "objective_scaling": "Unscaled objectives and gradients for both optimizers",
        "primary_error_reference": (
            "Known reachable optimum: desired state and its generating source coefficients; exact discrete optimum has J=0"
            if args.alpha == 0 else "Optimized FEM reference of the same penalized objective"),
        "reference_accuracy_target": ("Relative state error to known desired <=1e-6" if args.alpha == 0
                                      else "None (the reachable target is not the optimum for alpha > 0)"),
        "reaction_discretization": ctx.reaction,
        "reference": ("float64 CPU Newton-PCG / lumped reaction" if ctx.lumped
                      else "float64 CPU sparse LU / transpose adjoint"),
        "surrogate": "float64 CPU inference from float32 trained weights",
        "timing_scope": "Sequential CPU outer optimization; includes objective/gradient calls; excludes setup and final error evaluation",
        "concurrent_fem_reference_problems": args.workers,
        "surrogate_runs": "Sequential in the main process after the FEM references",
        "surrogate_iterations": ("Same L-BFGS-B iteration count as the FEM reference of each problem"
                                 if args.match_reference_iterations else "optimizer_options"),
    }
    cached = None
    if args.reference_cache:
        with open(os.path.join(args.reference_cache, "RESULT.json")) as fh:
            cached = json.load(fh)
        prior = cached["protocol"]
        if cached["status"] != "completed":
            raise ValueError("The reference cache did not finish")
        if prior["forcing_indices"][:args.samples] != plan["forcing_indices"]:
            raise ValueError("Cached reference forcing indices differ")
        for key in ("seed", "desired_coefficients", "control_domain",
                    "alpha", "optimizer", "optimizer_options", "initialization",
                    "objective_scaling", "reaction_discretization", "reference"):
            if prior[key] != plan[key]:
                raise ValueError(f"Cached reference differs in {key}")
        plan["reference_reuse"] = {
            "parent": os.path.abspath(args.reference_cache),
            "timing": "Reference seconds retained from its original CPU run",
        }
    _write_json(os.path.join(args.output, "EVALUATION_PLAN.json"), plan)
    rng = np.random.default_rng(plan["seed"])
    exact = [rng.uniform(-1, 1, 49) for _ in range(args.samples)]
    entries = [None if cached is None else cached["per_instance"][index] for index in range(args.samples)]
    if args.workers == 1:
        references = [_reference_case(ctx, index, exact[index], entries[index]) for index in range(args.samples)]
    else:
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn"),
                                 initializer=_init_worker, initargs=(vars(args),)) as pool:
            references = list(pool.map(_worker_reference, range(args.samples), exact, entries))
    records = [_evaluate_case(ctx, index, exact[index], references[index]) for index in range(args.samples)]
    names = [
        "state_relative_M_error",
        "control_field_relative_M_error",
        "coefficient_relative_l2_error",
        "objective_relative_error",
        "state_relative_M_error_to_optimized_reference",
        "control_field_relative_M_error_to_optimized_reference",
        "coefficient_relative_l2_error_to_optimized_reference",
        "objective_relative_difference_to_optimized_reference",
        "surrogate_state_error_to_exact_target",
        "reference_state_error_to_exact_target",
        "surrogate_seconds",
        "reference_seconds",
        "speedup",
    ]
    summary = {
        name: {"mean": float(np.mean([r[name] for r in records])),
               "std_population": float(np.std([r[name] for r in records]))}
        for name in names
    }
    summary.update(
        surrogate_success_count=sum(r["surrogate_success"] for r in records),
        reference_success_count=sum(r["reference_success"] for r in records),
        reference_accuracy_target_count=sum(r["reference_accuracy_target_met"] for r in records),
    )
    _write_json(os.path.join(args.output, "RESULT.json"),
                {"status": "completed", "protocol": plan, "summary": summary, "per_instance": records})
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
