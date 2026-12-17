# Triangle meshes: coarse partition, mesh container, initial mesh, uniform refinement.
# Copyright @ Zhiyu Tan-Nov. 11, 2022.

import numpy as np
from scipy.sparse import csr_matrix, find, triu

class CoarsePartition:
    """Initial coarse partition of the domain with only the essential mesh data."""

    mesh_type = 'Triangle'
    # nodes Nn-by-2
    node = np.array(([0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]), dtype='float')
    # elements NT-by-3
    elem = np.array(([3, 4, 1], [2, 1, 4]), dtype='int')
    # Dirichlet boundary edges as node pairs: Ne_bd-by-2
    dirichlet = np.array(([1, 3], [3, 4], [4, 2], [2, 1]), dtype='int')
    # Neumann boundary edges as node pairs
    neumann = np.array([], dtype='int')
    # nodes at corners of the domain: 1-by-Nn_c
    corner = np.array([1, 3, 4, 2], dtype='int')


class Mesh:
    """Container for the basic mesh arrays."""

    def __init__(self):
        # mesh type: triangle, quadrilateral or polygon
        self.mesh_type = np.array([], dtype=str)
        # nodes : Nn-by-2
        self.node = np.array([], dtype='float')
        # elements : NT-by-3, NT-by-4, ...
        self.elem = np.array([], dtype='int')
        # elements to edges : NT-by-3, NT-by-4, ...
        self.edge = np.array([], dtype='int')
        # nodes index related to the corner of the domain: 1-by-Nn_c
        self.corner = np.array([], dtype='int')
        # nodes to edges: Ne-by-2
        self.nd4ed = np.array([], dtype='int')
        # nodes related to the dirichlet boundary condition : Nnb_d-by-2
        self.dirichlet_nd = np.array([], dtype='int')
        # nodes related to the neumann boundary condition : Nnb_n-by-2
        self.neumann_nd = np.array([], dtype='int')
        # boundary edges related to the dirichlet boundary condition: Neb_d-by-1
        self.dirichlet_ed = np.array([], dtype='int')
        # boundary edges related to the neumann boundary condition: Neb_n-by-1
        self.neumann_ed = np.array([], dtype='int')
        # The parent of the element in the previous level mesh: NT-by-1
        self.parent4el = csr_matrix(np.array([], dtype='int'))
        # The parent of the edge in the previous level mesh: Ne-by-1
        self.parent4ed = csr_matrix(np.array([], dtype='int'))
        # The subordinates of each element in next level. NT-by-4, ...
        self.sub4el = np.array([], dtype='int')
        # The subordinates of each edge in next level. Ne-by-2, ...
        self.sub4ed = np.array([], dtype='int')

    def transform_information(self):
        """Return area |T| (NT-by-1), inverse map T -> K and map K -> T.

        Both maps are 2-by-NT-by-2 arrays.
        """
        # the transfer matrix
        transf1 = self.node[self.elem[:, 1] - 1, :] - self.node[self.elem[:, 0] - 1, :]
        transf2 = self.node[self.elem[:, 2] - 1, :] - self.node[self.elem[:, 0] - 1, :]
        transf = np.array([transf1, transf2])
        area = 0.5 * (transf[0, :, 0] * transf[1, :, 1] - transf[0, :, 1] * transf[1, :, 0])
        # the inverse of the transfer matrix
        inv_transf00 = 0.5 * transf[1, :, 1] / area
        inv_transf10 = -0.5 * transf[1, :, 0] / area
        inv_transf01 = -0.5 * transf[0, :, 1] / area
        inv_transf11 = 0.5 * transf[0, :, 0] / area
        inv_transf0 = np.vstack((inv_transf00, inv_transf01)).T
        inv_transf1 = np.vstack((inv_transf10, inv_transf11)).T
        inv_transf = np.array([inv_transf0, inv_transf1])
        return np.array([area]).T,  inv_transf,  transf

    def edge_length(self):
        """Return the edge lengths |e| as a 1-by-Ne array."""
        print('The length of edges is:\n ')
        le = np.float_power(np.sum((self.node[self.nd4ed[:, 1] - 1, :] - self.node[self.nd4ed[:, 0] - 1, :]) ** 2, 1),
                            0.5)
        return np.array([le])

    def mesh_plot(self):
        pass

    def label_mesh(self):
        pass

    def edges_plot(self, edges):
        pass


def initial_mesh(coarse_partition: CoarsePartition, mesh0: Mesh):
    """Fill the empty ``mesh0`` from ``coarse_partition`` and return it."""
    node = coarse_partition.node
    elem = coarse_partition.elem
    dirichlet = coarse_partition.dirichlet
    neumann = coarse_partition.neumann
    corner = coarse_partition.corner
    Nn = node.shape[0]
    NT = elem.shape[0]
    # Number the edges from the node adjacency matrix of the partition.
    index_b = [1, 2, 0]
    # Python indices start from 0.
    graph_matrix_dir = csr_matrix(
        (np.ones([NT, 3], dtype='int').reshape(-1), ((elem - 1).reshape(-1), (elem[:, index_b] - 1).reshape(-1))),
        shape=(Nn, Nn))
    graph_matrix = graph_matrix_dir + graph_matrix_dir.T  # undirected
    I = find(triu(graph_matrix))
    # the edges with endpoints: Ne-by-2
    nd4ed = (np.array([I[0], I[1]]) + 1).transpose()
    # adjust the direction of the boundary edges: counterclockwise
    # np.matrix cannot be used as an index
    index_of_edge_unmatched = np.asarray(graph_matrix_dir[I[0], I[1]] == 0)
    nd4ed[index_of_edge_unmatched[0], :] = nd4ed[index_of_edge_unmatched[0], ::-1]
    Ne = nd4ed.shape[0]
    # node-pair to edge-number matrix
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
            neumann_ed = np.asarray(edge4node[neumann[:, 0] - 1, neumann[:, 1] - 1]).transpose()

    # element-to-edge matrix: NT-by-3
    index_b2 = [2, 0, 1]
    edge = np.asarray(edge4node[(elem[:, index_b] - 1).reshape(-1), (elem[:, index_b2] - 1).reshape(-1)]).reshape(
        (NT, 3))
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


# Uniform refinement divides each element into 4 triangles at the edge midpoints:
#         1                       1
#        / \                     / \
#       /   \      ---\         / 1 \
#      /     \     ---/        6-----5
#     /       \               / \ 4 / \
#    /         \             / 2 \ / 3 \
#   2-----------3           2-----4-----3
#  1. Sub-triangle k shares local vertex k with its parent; the centre one is 4.
#  2. New nodes are numbered by their edge, N_node = Nn + edge_number, so the
#     first Nn nodes are those of the old mesh.
#  3. New edges are numbered from the new elements and new nodes.

def refine_mesh_tri(old_mesh: Mesh) -> tuple[Mesh, Mesh] | None:
    """Refine a triangle mesh uniformly and return ``(new_mesh, old_mesh)``."""
    if np.any(old_mesh.mesh_type != 'Triangle'):
        print('The input mesh is not a simplicial triangulation. \n')
        print('Please give a simplicial triangulation or use the proper refinement subroutine.\n')
        return None

    new_mesh = Mesh()
    Nn = old_mesh.node.shape[0]
    NT = old_mesh.elem.shape[0]
    Ne = old_mesh.nd4ed.shape[0]
    mid_node = 1 / 2 * (old_mesh.node[old_mesh.nd4ed[:, 0] - 1, :] + old_mesh.node[old_mesh.nd4ed[:, 1] - 1, :])
    new_Nn = Nn + Ne
    new_mesh.node = np.append(old_mesh.node, mid_node, axis=0)
    if len(old_mesh.dirichlet_ed) > 0:
        Ne_bd = old_mesh.dirichlet_ed.shape[0]
        w1 = [old_mesh.dirichlet_nd[:, 0], Nn + old_mesh.dirichlet_ed.T[0, :], Nn + old_mesh.dirichlet_ed.T[0, :], old_mesh.dirichlet_nd[:, 1]]
        new_mesh.dirichlet_nd = np.array(w1).reshape(2, 2 * Ne_bd).T

    if len(old_mesh.neumann_ed) > 0:
        Ne_bn = old_mesh.neumann_ed.shape[0]
        new_mesh.dirichlet_nd = np.array([old_mesh.neumann_nd[:, 0], Nn + old_mesh.neumann_ed.T[0, :], \
                                          Nn + old_mesh.neumann_ed.T[0, :], old_mesh.neumann_nd[:, 1]]).reshape(2,
                                                                                                                2 * Ne_bn).T

    new_NT = 4 * NT
    # the new nodes on the edges of the parent elements
    N_nd4el = Nn + old_mesh.edge
    elem1 = np.array([old_mesh.elem[:, 0], N_nd4el[:, 2], N_nd4el[:, 1]])
    elem2 = np.array([N_nd4el[:, 2], old_mesh.elem[:, 1], N_nd4el[:, 0]])
    elem3 = np.array([N_nd4el[:, 1], N_nd4el[:, 0], old_mesh.elem[:, 2], ])
    elem4 = N_nd4el.T
    new_mesh.elem = np.hstack((elem1, elem2, elem3, elem4)).reshape(3, new_NT).T
    # Number the edges from the node adjacency matrix of the new mesh.
    index_b = [1, 2, 0]
    # Python indices start from 0.
    elem = new_mesh.elem
    graph_matrix_dir = csr_matrix(
        (np.ones([new_NT, 3], dtype=int).reshape(-1), ((elem - 1).reshape(-1), (elem[:, index_b] - 1).reshape(-1))),
        shape=(new_Nn, new_Nn))
    graph_matrix = graph_matrix_dir + graph_matrix_dir.T  # undirected
    I = find(triu(graph_matrix))
    # the edges with endpoints: Ne-by-2
    nd4ed = (np.array([I[0], I[1]]) + 1).transpose()
    # adjust the direction of the boundary edges: counterclockwise
    # np.matrix cannot be used as an index
    index_of_edge_unmatched = np.asarray(graph_matrix_dir[I[0], I[1]] == 0)
    nd4ed[index_of_edge_unmatched[0], :] = nd4ed[index_of_edge_unmatched[0], ::-1]
    new_mesh.nd4ed = nd4ed
    new_Ne = 2 * Ne + 3 * NT
    # node-pair to edge-number matrix
    edge4node = csr_matrix((np.arange(new_Ne, dtype=int) + 1, (I[0], I[1])), shape=(new_Nn, new_Nn))
    edge4node = edge4node + edge4node.T
    Ne_bd = len(old_mesh.dirichlet_nd)
    if Ne_bd > 0:
        new_mesh.dirichlet_ed = np.asarray(edge4node[new_mesh.dirichlet_nd[:, 0] - 1, new_mesh.dirichlet_nd[:, 1] - 1]).transpose()

    Ne_bn = len(old_mesh.neumann_nd)
    if Ne_bn > 0:
        new_mesh.neumann_ed = np.asarray(
            edge4node[new_mesh.neumann_nd[:, 0] - 1, new_mesh.neumann_nd[:, 1] - 1]).transpose()

    # element-to-edge matrix: NT-by-3
    index_b2 = [2, 0, 1]
    new_mesh.edge = np.asarray(
        edge4node[(elem[:, index_b] - 1).reshape(-1), (elem[:, index_b2] - 1).reshape(-1)]).reshape((new_NT, 3))
    # relationship between the new mesh and the old mesh
    # subordinates of the old elements
    old_sub4el = np.array([np.arange(NT) + 1]).T @ np.ones((1, 4)) + np.ones((NT, 1)) @ np.array(
        [[0, NT, 2 * NT, 3 * NT]])
    # parents of the new elements
    new_parent4el = csr_matrix(((np.array([np.arange(NT) + 1]).T @ np.ones((1, 4))).reshape(-1),
                                ((old_sub4el - 1).reshape(-1), (np.ones((4 * NT, 1)) - 1).reshape(-1))),
                               shape=(4 * NT, 1))
    # subordinates of the old edges
    old_sub4ed = np.vstack((np.asarray(edge4node[old_mesh.nd4ed[:, 0] - 1, Nn + np.arange(Ne)]),
                            np.asarray(edge4node[Nn + np.arange(Ne), old_mesh.nd4ed[:, 1] - 1]))).transpose()
    # parents of the new edges
    new_parent4ed = csr_matrix(((np.array([np.arange(Ne) + 1]).T @ np.ones((1, 2))).reshape(-1),
                                ((old_sub4ed - 1).reshape(-1), (np.ones((2 * Ne, 1)) - 1).reshape(-1))),
                               shape=(new_Ne, 1))
    old_mesh.sub4el = old_sub4el
    old_mesh.sub4ed = old_sub4ed
    new_mesh.parent4el = new_parent4el
    new_mesh.parent4ed = new_parent4ed
    return new_mesh, old_mesh
