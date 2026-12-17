"""Generate multigrid files for requested dyadic resolutions."""
import argparse
import os, sys, inspect
import torch

current_dir = os.path.dirname(os.path.abspath(inspect.getfile(inspect.currentframe())))
sys.path.append(os.path.join(current_dir, "../../../hybrid_inuzawa"))
from MG_TORCH.mg_torch import MgTorch
from MG_TORCH.mesh import CoarsePartition, Mesh, initial_mesh

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

parser = argparse.ArgumentParser()
parser.add_argument(
    "--resolutions", type=int, nargs="+", default=[64, 128],
    help="dyadic grid resolutions, for example 128 256 512",
)
args = parser.parse_args()

for resolution in args.resolutions:
    refinement_n = int(round(torch.log2(torch.tensor(float(resolution))).item()))
    if 2**refinement_n != resolution:
        raise ValueError(f"resolution must be dyadic, got {resolution}")
    print(f"Generating MG_{resolution}.pt ...")
    mesh_ini = initial_mesh(CoarsePartition(), Mesh())
    MG = MgTorch(mesh_ini, refinement_n)
    print(f"  nodes: {MG.node.shape}, n_free: {MG.n_free}, levels: {MG.level}")
    state = {
        "node": MG.node,
        "elem": MG.elem,
        "freeDOF_op": MG.freeDOF_op,
        "n_free": MG.n_free,
        "level": MG.level,
        "R_free_list": MG.R_free_list,
        "mui": MG.mui,
        "det_J": MG.det_J,
        "J_inv": MG.J_inv,
        "J_inv_J_inv_T_abs_det_J": MG.J_inv_J_inv_T_abs_det_J,
        "Ge_ini": MG.Ge_ini,
        "Me_ini": MG.Me_ini,
        "S_free": MG.S_free,
        "M_free": MG.M_free,
        "lumped": MG.lumped,
        "j2e": MG.j2e,
        "K2c": MG.K2c,
        "get_smoother": MG.get_smoother,
    }
    save_path = os.path.join(current_dir, "femdata", f"MG_{resolution}.pt")
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    torch.save(state, save_path)
    print(f"  saved to {save_path}")

print("Done.")
