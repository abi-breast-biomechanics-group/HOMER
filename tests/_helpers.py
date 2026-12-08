"""Mesh builders and tolerances shared across the suite.

HOMER evaluates in float32, so a "should be exact" comparison is exact only
to ~1e-6 relative.  The two tolerances below are the ones worth naming: use
:data:`EXACT` when a value is reproduced by construction (a round trip, an
affine map, a basis that can represent the target exactly) and :data:`CLOSE`
when it is reached by a fit or an iterative solve.
"""

import numpy as np


EXACT = 1e-5   #float32 round-off on quantities that are exact in exact arithmetic
CLOSE = 1e-3   #reached by least squares or Newton-Raphson, not by construction


def arr(x):
    """Writable float64 numpy view of a jax or numpy array."""
    return np.array(x, dtype=float)


def node_locs(mesh):
    """(n_nodes, 3) array of nodal positions."""
    return np.array([n.loc for n in mesh.nodes], dtype=float)


def apex_cone(n_sides=4):
    """A thick-walled cone of ``H3 x H3 x L2`` elements closing onto one node per layer.

    Each element runs from the apex (``xi_2 = 0``) up to the rim; its two apex
    corners are the same node, whose ``dv`` is the outward derivative at angle
    0 and ``du`` that turned a quarter.  The element's map turns them to its
    corner's angle, so every element sees the shared node's derivatives
    rotated, and the cone stays rotationally symmetric.
    """
    import numpy as np
    from HOMER import H3, L2, Mesh, MeshElement, MeshNode

    radii, depths, step = (1.0, 1.5, 2.0), (-1.0, -1.25, -1.5), 2 * np.pi / n_sides
    zero = np.zeros(3)
    nodes = [MeshNode(loc=np.array([0, 0, z]), du=np.array([0, r, 0]), dv=np.array([r, 0, 0]), dudv=zero)
             for r, z in zip(radii, depths)]
    for r in radii:
        for t in step * np.arange(n_sides):
            nodes.append(MeshNode(loc=np.array([r * np.cos(t), r * np.sin(t), 0]),
                                  du=r * step * np.array([-np.sin(t), np.cos(t), 0]),
                                  dv=np.array([0, 0, 1.0]), dudv=zero))

    elements = []
    for e in range(n_sides):
        rim = [[3 + layer * n_sides + (e + k) % n_sides for k in (0, 1)] for layer in range(3)]
        lattice = [i for layer in range(3) for i in (layer, layer, *rim[layer])]
        element = MeshElement(node_indexes=lattice, basis_functions=(H3, H3, L2))
        param_map = {(j, f): [(j, f, 1.0)] for j, f in element.local_dofs}
        for j in (0, 1, 4, 5, 8, 9):
            t = step * (e + j % 2)
            param_map[(j, 'du')] = []
            param_map[(j, 'dv')] = [(j, 'dv', np.cos(t)), (j, 'du', np.sin(t))]
            param_map[(j, 'dudv')] = [(j, 'dv', -step * np.sin(t)), (j, 'du', step * np.cos(t))]
        element.param_map = param_map
        elements.append(element)
    return Mesh(nodes=nodes, elements=elements)


def axis_nodes(mesh, tol=1e-5):
    """How many nodes sit at each depth on the z axis, as ``{z: count}``."""
    import numpy as np
    on_axis = [n for n in mesh.nodes if np.allclose(np.asarray(n.loc)[:2], 0, atol=tol)]
    depths, counts = np.unique(np.round([float(np.asarray(n.loc)[2]) for n in on_axis], 6), return_counts=True)
    return dict(zip(depths.tolist(), counts.tolist()))
