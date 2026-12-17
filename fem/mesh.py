# Mesh classes and functions for triangulations with triangles.
# Copyright @ Zhiyu Tan-Nov. 11, 2022.

import numpy as np
from scipy.sparse import csr_matrix, find, triu


class CoarsePartition:
    """Initial coarse partition of the domain with only the crucial mesh parts."""

    mesh_type = 'Triangle'
    node = np.array(([0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]), dtype='float')
    elem = np.array(([3, 4, 1], [2, 1, 4]), dtype='int')
    dirichlet = np.array(([1, 3], [3, 4], [4, 2], [2, 1]), dtype='int')
    neumann = np.array([], dtype='int')
    corner = np.array([1, 3, 4, 2], dtype='int')


class Mesh:
    """Basic mesh container for triangular meshes."""

    def __init__(self):
        self.mesh_type = np.array([], dtype=str)
        self.node = np.array([], dtype='float')
        self.elem = np.array([], dtype='int')
        self.edge = np.array([], dtype='int')
        self.corner = np.array([], dtype='int')
        self.nd4ed = np.array([], dtype='int')
        self.dirichlet_nd = np.array([], dtype='int')
        self.neumann_nd = np.array([], dtype='int')
        self.dirichlet_ed = np.array([], dtype='int')
        self.neumann_ed = np.array([], dtype='int')
        self.parent4el = csr_matrix(np.array([], dtype='int'))
        self.parent4ed = csr_matrix(np.array([], dtype='int'))
        self.sub4el = np.array([], dtype='int')
        self.sub4ed = np.array([], dtype='int')


def initial_mesh(coarse_partition: CoarsePartition, mesh0: Mesh) -> Mesh:
    """Generate a Mesh from a CoarsePartition."""
    node = coarse_partition.node
    elem = coarse_partition.elem
    dirichlet = coarse_partition.dirichlet
    neumann = coarse_partition.neumann
    corner = coarse_partition.corner

    Nn = node.shape[0]
    NT = elem.shape[0]

    index_b = [1, 2, 0]
    graph_matrix_dir = csr_matrix(
        (np.ones([NT, 3], dtype='int').reshape(-1),
         ((elem - 1).reshape(-1), (elem[:, index_b] - 1).reshape(-1))),
        shape=(Nn, Nn))
    graph_matrix = graph_matrix_dir + graph_matrix_dir.T
    I = find(triu(graph_matrix))
    nd4ed = (np.array([I[0], I[1]]) + 1).transpose()
    index_of_edge_unmatched = np.asarray(graph_matrix_dir[I[0], I[1]] == 0)
    nd4ed[index_of_edge_unmatched[0], :] = nd4ed[index_of_edge_unmatched[0], ::-1]

    Ne = nd4ed.shape[0]
    edge4node = csr_matrix((np.arange(Ne, dtype='int') + 1, (I[0], I[1])), shape=(Nn, Nn))
    edge4node = edge4node + edge4node.T

    dirichlet_ed = np.array([], dtype='int')
    Ne_bd = len(dirichlet)
    if Ne_bd > 0:
        dirichlet_ed = np.asarray(
            edge4node[dirichlet[:, 0] - 1, dirichlet[:, 1] - 1]).transpose()

    neumann_ed = np.array([], dtype='int')
    if hasattr(coarse_partition, 'neumann'):
        Ne_bn = len(neumann)
        if Ne_bn > 0:
            neumann_ed = np.asarray(
                edge4node[neumann[:, 0] - 1, neumann[:, 1] - 1]).transpose()

    index_b2 = [2, 0, 1]
    edge = np.asarray(edge4node[(elem[:, index_b] - 1).reshape(-1),
                                 (elem[:, index_b2] - 1).reshape(-1)]).reshape((NT, 3))

    mesh0.mesh_type = np.array(coarse_partition.mesh_type, dtype=str)
    mesh0.node = node
    mesh0.elem = elem
    mesh0.edge = edge
    mesh0.corner = corner
    mesh0.nd4ed = nd4ed
    mesh0.dirichlet_nd = dirichlet
    mesh0.dirichlet_ed = dirichlet_ed
    mesh0.neumann_nd = neumann
    mesh0.neumann_ed = neumann_ed

    return mesh0


def refine_mesh_tri(old_mesh: Mesh) -> tuple[Mesh, Mesh] | None:
    """Uniformly refine a triangular mesh (one level).

    Returns (new_mesh, old_mesh_updated) or None if the mesh type is not 'Triangle'.
    """
    if np.any(old_mesh.mesh_type != 'Triangle'):
        print('The input mesh is not a simplicial triangulation.')
        return None

    new_mesh = Mesh()

    Nn = old_mesh.node.shape[0]
    NT = old_mesh.elem.shape[0]
    Ne = old_mesh.nd4ed.shape[0]

    # Midpoint of edges
    mid_node = 0.5 * (old_mesh.node[old_mesh.nd4ed[:, 0] - 1, :]
                       + old_mesh.node[old_mesh.nd4ed[:, 1] - 1, :])

    new_Nn = Nn + Ne
    new_mesh.node = np.append(old_mesh.node, mid_node, axis=0)

    if len(old_mesh.dirichlet_ed) > 0:
        Ne_bd = old_mesh.dirichlet_ed.shape[0]
        w1 = [old_mesh.dirichlet_nd[:, 0], Nn + old_mesh.dirichlet_ed.T[0, :],
              Nn + old_mesh.dirichlet_ed.T[0, :], old_mesh.dirichlet_nd[:, 1]]
        new_mesh.dirichlet_nd = np.array(w1).reshape(2, 2 * Ne_bd).T

    if len(old_mesh.neumann_ed) > 0:
        Ne_bn = old_mesh.neumann_ed.shape[0]
        new_mesh.neumann_nd = np.array(
            [old_mesh.neumann_nd[:, 0], Nn + old_mesh.neumann_ed.T[0, :],
             Nn + old_mesh.neumann_ed.T[0, :], old_mesh.neumann_nd[:, 1]]).reshape(2, 2 * Ne_bn).T

    new_NT = 4 * NT
    N_nd4el = Nn + old_mesh.edge
    elem1 = np.array([old_mesh.elem[:, 0], N_nd4el[:, 2], N_nd4el[:, 1]])
    elem2 = np.array([N_nd4el[:, 2], old_mesh.elem[:, 1], N_nd4el[:, 0]])
    elem3 = np.array([N_nd4el[:, 1], N_nd4el[:, 0], old_mesh.elem[:, 2]])
    elem4 = N_nd4el.T
    new_mesh.elem = np.hstack((elem1, elem2, elem3, elem4)).reshape(3, new_NT).T

    # Renumber edges in the refined mesh
    index_b = [1, 2, 0]
    elem = new_mesh.elem
    graph_matrix_dir = csr_matrix(
        (np.ones([new_NT, 3], dtype=int).reshape(-1),
         ((elem - 1).reshape(-1), (elem[:, index_b] - 1).reshape(-1))),
        shape=(new_Nn, new_Nn))
    graph_matrix = graph_matrix_dir + graph_matrix_dir.T
    I = find(triu(graph_matrix))
    nd4ed = (np.array([I[0], I[1]]) + 1).transpose()
    index_of_edge_unmatched = np.asarray(graph_matrix_dir[I[0], I[1]] == 0)
    nd4ed[index_of_edge_unmatched[0], :] = nd4ed[index_of_edge_unmatched[0], ::-1]
    new_mesh.nd4ed = nd4ed

    new_Ne = 2 * Ne + 3 * NT
    edge4node = csr_matrix((np.arange(new_Ne, dtype=int) + 1, (I[0], I[1])),
                           shape=(new_Nn, new_Nn))
    edge4node = edge4node + edge4node.T

    Ne_bd = len(old_mesh.dirichlet_nd)
    if Ne_bd > 0:
        new_mesh.dirichlet_ed = np.asarray(
            edge4node[new_mesh.dirichlet_nd[:, 0] - 1,
                      new_mesh.dirichlet_nd[:, 1] - 1]).transpose()

    Ne_bn = len(old_mesh.neumann_nd)
    if Ne_bn > 0:
        new_mesh.neumann_ed = np.asarray(
            edge4node[new_mesh.neumann_nd[:, 0] - 1,
                      new_mesh.neumann_nd[:, 1] - 1]).transpose()

    index_b2 = [2, 0, 1]
    new_mesh.edge = np.asarray(
        edge4node[(elem[:, index_b] - 1).reshape(-1),
                  (elem[:, index_b2] - 1).reshape(-1)]).reshape((new_NT, 3))

    # Parent/sub relationships
    old_sub4el = np.array([np.arange(NT) + 1]).T @ np.ones((1, 4)) + np.ones((NT, 1)) @ np.array(
        [[0, NT, 2 * NT, 3 * NT]])
    new_parent4el = csr_matrix(
        ((np.array([np.arange(NT) + 1]).T @ np.ones((1, 4))).reshape(-1),
         ((old_sub4el - 1).reshape(-1), (np.ones((4 * NT, 1)) - 1).reshape(-1))),
        shape=(4 * NT, 1))
    old_sub4ed = np.vstack((np.asarray(edge4node[old_mesh.nd4ed[:, 0] - 1, Nn + np.arange(Ne)]),
                            np.asarray(edge4node[Nn + np.arange(Ne), old_mesh.nd4ed[:, 1] - 1]))).transpose()
    new_parent4ed = csr_matrix(
        ((np.array([np.arange(Ne) + 1]).T @ np.ones((1, 2))).reshape(-1),
         ((old_sub4ed - 1).reshape(-1), (np.ones((2 * Ne, 1)) - 1).reshape(-1))),
        shape=(new_Ne, 1))

    old_mesh.sub4el = old_sub4el
    old_mesh.sub4ed = old_sub4ed
    new_mesh.parent4el = new_parent4el
    new_mesh.parent4ed = new_parent4ed

    return new_mesh, old_mesh
