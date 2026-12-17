"""Evaluate the six methods on the 128-grid dataset."""

import argparse
import importlib.util
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parent
SOLVERS = ROOT.parents[2] / "hybrid_inuzawa"
METHODS = (
    "iUzawa", "Adap-iUzawa", "iUzawa-H",
    "Adap-iUzawa-H1", "Adap-iUzawa-H2", "Adap-iUzawa-H3",
)
FIELDS = ("yd_torch", "f_torch", "a_torch", "b_torch", "u_torch")
N_TEST = 2048
N_ITER = 6


def load_solver(name):
    path = SOLVERS / name / "i_uzawa.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.IterativeUzawa


def norm_m(values, mass):
    return ((values @ mass) * values).sum(dim=-1).sqrt()


@torch.no_grad()
def evaluate(solver, dataset, mass, device):
    errors = []
    # Bound the memory used by sample-wise active-set hierarchies.
    for start in range(0, N_TEST, 16):
        batch = slice(start, start + 16)
        yd, f, lower, upper, reference = (dataset[key][batch].to(device) for key in FIELDS)
        predicted = solver(yd, f, lower, upper)
        errors.append((norm_m(predicted - reference, mass) / norm_m(reference, mass).clamp_min(1e-15)).cpu())
    relative = torch.cat(errors)
    return relative.mean().item(), relative.std(unbiased=False).item()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--mg-dir", type=Path, default=ROOT / "femdata")
    parser.add_argument("--checkpoint-dir", type=Path, default=ROOT / "checkpoints")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    device = torch.device(args.device)

    data_path = args.data_dir / "elliptic_cc_res128.pth"
    mg_path = args.mg_dir / "MG_128.pt"
    paths = [data_path, mg_path]
    paths.extend(args.checkpoint_dir / f"{name}.pt" for name in METHODS[2:])
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        parser.error("Missing C9 inputs:\n  " + "\n  ".join(missing))

    mg = torch.load(mg_path, map_location=device, weights_only=False)
    dataset = torch.load(data_path, map_location="cpu", weights_only=False)
    for key in FIELDS:
        if key not in dataset or dataset[key].ndim != 2 or (
            dataset[key].shape[0] < N_TEST or dataset[key].shape[1] != mg["n_free"]
        ):
            parser.error(f"{data_path} must contain {N_TEST} compatible samples for {key}")
    alpha = torch.tensor(1.0e-3, device=device, dtype=torch.float64)

    print("2048 instances at 128×128, six outer iterations", flush=True)
    print(f"{'Method':<20} {'Mean rel. error':>16} {'Std. dev.':>12} {'Params':>7}", flush=True)
    for name in METHODS:
        solver_class = load_solver(name)
        parameters = "--"
        if name == "iUzawa":
            solver = solver_class(mg, alpha)
        elif name == "Adap-iUzawa":
            solver = solver_class(mg, alpha, n_iter=N_ITER)
        else:
            solver = solver_class(mg, alpha, train_iter=N_ITER)
            checkpoint = args.checkpoint_dir / f"{name}.pt"
            solver.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
            solver.eval()
            solver.eval_iter = N_ITER
            parameters = str(sum(parameter.numel() for parameter in solver.parameters()))
        mean, standard_deviation = evaluate(solver, dataset, mg["M_free"], device)
        print(f"{name:<20} {mean:>16.4e} {standard_deviation:>12.4e} {parameters:>7}", flush=True)
        del solver


if __name__ == "__main__":
    main()
