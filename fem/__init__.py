"""Torch-native FEM + multigrid backend.

Provides :class:`MgTorch` for building multigrid hierarchies on 2D triangular
meshes, and :func:`assemble_stiffness_from_Se` / :func:`galerkin_project` for
differentiable operator assembly.
"""

from .mg import MgTorch
from .assembly import assemble_stiffness_from_Se, galerkin_project
from .mesh import CoarsePartition, Mesh, initial_mesh, refine_mesh_tri

__all__ = [
    "MgTorch",
    "assemble_stiffness_from_Se",
    "galerkin_project",
    "CoarsePartition",
    "Mesh",
    "initial_mesh",
    "refine_mesh_tri",
]
