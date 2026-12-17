"""Generate inputs and reference controls for the hybrid Uzawa experiment.

Every field is s_D G_D + s_N G_N with independent
G_D ~ GR(0, (-Delta_D + 10 I)^(-3)) and G_N ~ GR(0, (-Delta_N + 10 I)^(-3))
on (0, 1)^2: (s_D, s_N) = (5000, 500) for f and y_d, and (2000, 200) for the
bound fields, which are shifted by U(-10, -1) (lower) and U(1, 10) (upper)
per sample and clipped at 0. Reference controls use 100 model-based Uzawa
steps and are reconstructed after the final dual update. Samples whose
reference control is identically zero are removed: the generator draws
``--samples`` plus ``--extra`` samples and keeps the first ``--samples``
of the others.
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.fft import idctn, idstn


ROOT = Path(__file__).resolve().parents[1]
SOLVERS = ROOT.parents[2] / "hybrid_inuzawa"
sys.path.insert(0, str(SOLVERS))

GRF = {
    "alpha": 10.0,
    "beta": 3.0,
    "f": (5000.0, 500.0),
    "yd": (5000.0, 500.0),
    "bounds": (2000.0, 200.0),
    "lower_shift": (-10.0, -1.0),
    "upper_shift": (1.0, 10.0),
}


def load_iuzawa():
    path = SOLVERS / "iUzawa/i_uzawa.py"
    spec = importlib.util.spec_from_file_location("canonical_iuzawa", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module.IterativeUzawa


def dn_fields(rng, count, resolution, fourier_resolution, scale_D, scale_N,
              alpha=10.0, beta=3.0):
    """Return ``scale_D G_D + scale_N G_N`` on the (resolution + 1)^2 grid."""
    k = np.arange(fourier_resolution + 1)
    k1, k2 = np.meshgrid(k, k, indexing="ij")
    amplitude = float(fourier_resolution + 1)
    lam_D = np.pi**2 * ((k1 + 1) ** 2 + (k2 + 1) ** 2) + alpha
    lam_N = np.pi**2 * (k1**2 + k2**2) + alpha
    cD = amplitude * scale_D * lam_D ** (-beta / 2)
    cN = amplitude * scale_N * lam_N ** (-beta / 2)
    shape = (count, fourier_resolution + 1, fourier_resolution + 1)
    xD = rng.standard_normal(shape)
    xN = rng.standard_normal(shape)
    field = idstn(cD * xD, axes=(-2, -1), norm="ortho") + idctn(cN * xN, axes=(-2, -1), norm="ortho")
    stride = fourier_resolution // resolution
    return field[:, ::stride, ::stride]


def nodal_values(fields, nodes):
    side = fields.shape[1]
    columns = np.rint(nodes[:, 0] * (side - 1)).astype(np.intp)
    rows = np.rint(nodes[:, 1] * (side - 1)).astype(np.intp)
    return fields[:, rows, columns]


def generate_inputs(MG, count, resolution, fourier_resolution, seed, chunk_size):
    rng = np.random.default_rng(seed)
    nodes = MG["node"]
    free = MG["freeDOF_op"].cpu()
    n_free = free.shape[0]
    output = {
        name: torch.empty((count, n_free), dtype=torch.float64)
        for name in ("f_torch", "yd_torch", "a_torch", "b_torch")
    }
    kernel = {"alpha": GRF["alpha"], "beta": GRF["beta"]}
    for start in range(0, count, chunk_size):
        end = min(start + chunk_size, count)
        size = end - start
        f = dn_fields(rng, size, resolution, fourier_resolution, *GRF["f"], **kernel)
        yd = dn_fields(rng, size, resolution, fourier_resolution, *GRF["yd"], **kernel)
        lower = dn_fields(rng, size, resolution, fourier_resolution, *GRF["bounds"], **kernel)
        upper = dn_fields(rng, size, resolution, fourier_resolution, *GRF["bounds"], **kernel)
        lower += rng.uniform(*GRF["lower_shift"], size)[:, None, None]
        upper += rng.uniform(*GRF["upper_shift"], size)[:, None, None]
        lower = np.minimum(lower, 0.0)
        upper = np.maximum(upper, 0.0)
        arrays = {"f_torch": f, "yd_torch": yd, "a_torch": lower, "b_torch": upper}
        for name, values in arrays.items():
            nodal = torch.from_numpy(nodal_values(values, nodes))
            output[name][start:end] = nodal @ free.T
        print(f"generated inputs {end}/{count}", flush=True)
    return output


def generate_references(MG, inputs, device, batch_size, iterations):
    Solver = load_iuzawa()
    alpha = torch.tensor(1.0e-3, dtype=torch.float64, device=device)
    model = Solver(MG, alpha)
    count, n_free = inputs["f_torch"].shape
    references = torch.empty((count, n_free), dtype=torch.float64)
    with torch.no_grad():
        for start in range(0, count, batch_size):
            end = min(start + batch_size, count)
            args = [inputs[name][start:end].to(device) for name in (
                "yd_torch", "f_torch", "a_torch", "b_torch"
            )]
            references[start:end] = model(*args, n_iter=iterations).cpu()
            print(f"generated references {end}/{count}", flush=True)
    return references


def drop_zero_references(data, count):
    zero = (data["u_torch"] == 0).all(1)
    keep = torch.nonzero(~zero).flatten()[:count]
    if keep.numel() < count:
        raise SystemExit(f"only {keep.numel()} samples with a nonzero reference; "
                         f"{count} requested, increase --extra")
    dropped = torch.nonzero(zero).flatten()
    dropped = dropped[dropped < keep[-1]].tolist()
    return {name: values[keep].clone() for name, values in data.items()}, dropped


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--resolution", type=int, choices=(64, 128, 256), default=64)
    parser.add_argument("--samples", type=int, default=None)
    parser.add_argument("--extra", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--input-chunk", type=int, default=64)
    parser.add_argument("--reference-batch", type=int, default=256)
    parser.add_argument("--reference-iterations", type=int, default=100)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    for option in ("samples", "input_chunk", "reference_batch", "reference_iterations"):
        value = getattr(args, option)
        if value is not None and value < 1:
            parser.error(f"--{option.replace('_', '-')} must be positive")
    if args.extra is not None and args.extra < 0:
        parser.error("--extra must be nonnegative")
    count = args.samples or (16384 if args.resolution == 64 else 2048)
    extra = args.extra if args.extra is not None else (256 if args.resolution == 64 else 64)
    device = torch.device(args.device)
    MG = torch.load(
        ROOT / f"femdata/MG_{args.resolution}.pt", map_location=device, weights_only=False
    )
    inputs = generate_inputs(
        MG, count + extra, args.resolution, 256, args.seed, args.input_chunk
    )
    references = generate_references(
        MG, inputs, device, args.reference_batch, args.reference_iterations
    )
    output = dict(inputs)
    output["u_torch"] = references
    output, dropped = drop_zero_references(output, count)
    print(f"removed {len(dropped)} samples with a zero reference control, kept {count}", flush=True)
    output["metadata"] = {
        "seed": args.seed,
        "resolution": args.resolution,
        "samples": count,
        "reference_iterations": args.reference_iterations,
        "alpha": 1.0e-3,
        "grf": GRF,
        "generator": "dirichlet-neumann-v1",
        "input_chunk": args.input_chunk,
        "reference_batch": args.reference_batch,
        "generated_samples": count + extra,
        "dropped_zero_reference": dropped,
    }
    data_dir = ROOT / "data"
    data_dir.mkdir(exist_ok=True)
    path = data_dir / f"elliptic_cc_res{args.resolution}.pth"
    torch.save(output, path)
    print(f"saved {path}", flush=True)


if __name__ == "__main__":
    main()
