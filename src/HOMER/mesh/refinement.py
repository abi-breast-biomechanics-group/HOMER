"""
refinement.py - subdividing a mesh, and moving it to a different basis.

:func:`refine`, :func:`refine_elements` and :func:`rebase` are methods of
:class:`~HOMER.mesh.field.MeshField` that live in this module; the first
argument is the field itself, and :mod:`HOMER.mesh.field` binds them into the
class.

The module reads top to bottom: the helpers that write an element's local DOFs as
weighted sums of the field's DOFs and group them by the mix of node locations
they are; :func:`refine`, which subdivides every element;
:func:`refine_elements`, which refines chosen elements into a THB space; the
map from each new node to the old node it coincides with, which carries fixed
parameters across; and :func:`rebase`, which fits the mesh in a new basis.
"""

import itertools
import logging
from copy import deepcopy
from fractions import Fraction
from typing import Optional, TYPE_CHECKING

import numpy as np

from HOMER.basis_definitions import BasisGroup
from HOMER.mesh.node import MeshNode
from HOMER.mesh.element import MeshElement
from HOMER.mesh.hierarchy import Hierarchy, half, prolongation, rational
from HOMER.mesh.reordering import (reorder_nodes as _reorder_nodes, resolve_strategy,
                                   _element_node_lists, element_lattice_coords)
from HOMER.topomap_operations import global_nodes_from_ele_localnodes, refine_connectivity
from HOMER.utils import all_pairings

if TYPE_CHECKING:
    from HOMER.mesh.field import MeshField

#tolerance and rounding for weights computed in float64 from exact rationals
EXACT = 1e-9
EXACT_DIGITS = 9
#tolerance and rounding for weights a field evaluates in float32
FLOAT32 = 1e-6
FLOAT32_DIGITS = 5


def _require_conforming(field: 'MeshField', operation: str) -> None:
    """Refuse *operation* on a mesh with hanging nodes, which it reads as a lattice."""
    if field.hanging:
        raise NotImplementedError(f"{operation} reads the mesh as a lattice of elements, which a "
                                  f"mesh with {len(field.hanging)} hanging faces is not")


def _local_dof_rows(field: 'MeshField', ide: int) -> tuple[np.ndarray, np.ndarray]:
    """``(dofs, weights)``: each local DOF of element *ide* as a weighted sum of the field's DOFs.

    *weights* is ``(n_local_dofs, len(dofs))``, local DOFs in the element's order.
    """
    ids, inverse = np.unique(field.ele_map[ide], return_inverse=True)
    weights = np.zeros((field.ele_map.shape[1], len(ids)))
    np.add.at(weights, (np.arange(len(weights))[:, None], inverse.reshape(field.ele_map[ide].shape)),
              field.ele_weights[ide])
    return ids, weights


def _dof_names(field: 'MeshField') -> list[tuple[int, str]]:
    """Each DOF's ``(node, field)``, in the parameter vector's order."""
    return [(n, f) for n, node in enumerate(field.nodes) for f in ('loc', *node)]


def _summed(dofs, weights, tol: float) -> tuple[np.ndarray, np.ndarray]:
    """The DOFs of a weighted sum and their total weights, repeats added and zeros dropped."""
    cols, inverse = np.unique(dofs, return_inverse=True)
    totals = np.zeros(len(cols))
    np.add.at(totals, inverse, weights)
    live = np.abs(totals) > tol
    return cols[live], totals[live]


def _location_mix(dof_names: list, dofs, weights, tol: float = EXACT) -> Optional[tuple]:
    """The node locations a weighted sum of DOFs mixes, as sorted ``(node, weight)`` pairs.

    ``None`` when it draws on any field but a location.  Two points of a field
    that are the same mix are one point whatever the field's values, as every
    point of an edge or face collapsed onto one node is: :func:`_by_mix`
    groups them.
    """
    cols, totals = _summed(dofs, weights, tol)
    if len(cols) == 0 or any(dof_names[d][1] != 'loc' for d in cols):
        return None
    return tuple(sorted((dof_names[d][0], float(w)) for d, w in zip(cols, totals)))


def _by_mix(items, digits: int = EXACT_DIGITS) -> list[tuple[tuple, list]]:
    """``(mix, keys)``: the keys of ``(key, mix)`` *items* grouped by mix, weights compared to *digits*.

    Items whose mix is ``None`` are left out; groups come in the order first seen.
    """
    groups = {}
    for key, mix in items:
        if mix is not None:
            groups.setdefault(tuple((n, round(w, digits)) for n, w in mix), (mix, []))[1].append(key)
    return list(groups.values())


def _drawn_from_mix(dof_of: dict, mix: tuple, fields: list, dofs, weights, tol: float = EXACT) -> Optional[list]:
    """``[(field, a)]`` making a weighted sum of DOFs the sum of each ``a`` times *mix* of that field.

    ``None`` when no combination reproduces it exactly.  At an apex the ``a``
    are the rotation each element sees the shared node's derivatives through.
    """
    cols, totals = _summed(dofs, weights, tol)
    try:
        mixed = [{dof_of[(n, f)]: w for n, w in mix} for f in fields]
    except KeyError:
        return None
    every = sorted(set(cols.tolist()).union(*mixed))
    at = {d: i for i, d in enumerate(every)}
    basis = np.zeros((len(every), len(fields)))
    for k, m in enumerate(mixed):
        for d, w in m.items():
            basis[at[d], k] = w
    target = np.zeros(len(every))
    target[[at[d] for d in cols]] = totals
    a = np.linalg.lstsq(basis, target, rcond=None)[0]
    if np.abs(basis @ a - target).max() > tol:
        return None
    return [(f, float(x)) for f, x in zip(fields, a) if abs(x) > tol]


def refine(self, refinement_factor: Optional[int|list[int]]=None, by_xi_refinement: Optional[tuple[np.ndarray]] =  None,
           preserve_fixed_params = True, reorder_nodes = True):
    """Subdivide every element, increasing the mesh resolution.

    Each existing element is replaced by ``refinement_factor ** ndim``
    (or the equivalent for *by_xi_refinement*) smaller elements sharing
    intermediate nodes.  Each child's parameters are its parent's,
    subdivided, so the field is unchanged.  The exception is a ``B3`` mesh
    split at unevenly spaced breakpoints, which no uniform control net
    represents: there the children are a least-squares fit to their parents.

    Exactly one of *refinement_factor* or *by_xi_refinement* must be
    provided.

    :param refinement_factor:
        Number of sub-elements per parametric direction, one integer for
        every direction or one per direction.  For example,
        ``refinement_factor=2`` splits a single element into 8 sub-elements
        in 3-D (2 × 2 × 2).
    :param by_xi_refinement:
        Tuple of 1-D arrays, one per parametric direction, specifying the
        xi values at which to place the new element boundaries.  Each
        array must start with 0 and end with 1.
    :param preserve_fixed_params:
        When ``True`` (default), any node of the refined mesh that sits
        exactly on an existing node inherits that node's
        :attr:`MeshNode.fixed_params`; constraints with no counterpart in
        the refined mesh are dropped and reported.
    :param reorder_nodes:
        Refinement rebuilds the node list, and the order it falls out in is
        an artefact of the sub-element sweep.  When ``True`` (default) the
        refined nodes are renumbered by
        :func:`~HOMER.mesh.reordering.reorder_nodes` using
        :data:`~HOMER.mesh.reordering.DEFAULT_NODE_ORDERING`; pass ``False``
        to keep the raw ordering, or a strategy name to choose another.
        A refinement that does not actually add nodes - a factor of one in
        every direction - keeps the numbering it had, so node indices survive
        it; a refinement that does add nodes renumbers, and indices into the
        coarse mesh do not carry over.

    :raises ValueError: Unless exactly one of *refinement_factor* and *by_xi_refinement* is given.
    """
    if (refinement_factor is None) == (by_xi_refinement is None):
        raise ValueError("give exactly one of refinement_factor and by_xi_refinement")
    _require_conforming(self, 'refine')

    if refinement_factor is not None:
        if isinstance(refinement_factor, int):
            refinement_factor = [refinement_factor] * self.ndim
        f_xi_locs = [[Fraction(k, rf) for k in range(rf + 1)] for rf in refinement_factor]
    else:
        refinement_factor = [len(xival) - 1 for xival in by_xi_refinement]
        f_xi_locs = [[rational(x) for x in xival] for xival in by_xi_refinement]
    xi_locs = [np.array(x, dtype=float) for x in f_xi_locs]
    scales = [np.diff(x) for x in xi_locs]

    basis = self.elements[0].basis_functions

    new_topo_lookup, parent_connectivity = refine_connectivity(self._topo_lookup, refinement_factor)
    eval_pts = np.array(all_pairings(*[b.node_locs for b in basis]))
    _, ele_indexes = global_nodes_from_ele_localnodes(local_points=eval_pts, connectivity=new_topo_lookup)

    S = np.column_stack([x[p] for x, p in zip(xi_locs, parent_connectivity.T)])
    D = np.column_stack([x[p] for x, p in zip(scales, parent_connectivity.T)])
    parent = np.arange(ele_indexes.shape[0]) // np.prod(refinement_factor)

    #each child's width along the parametrisation its parent's node derivatives are taken in
    widths = np.array([_element_widths(e) for e in self.elements])[parent] * D

    #a control net split unevenly is the one refinement its basis cannot hold exactly
    if basis.interpolatory or all(len({b - a for a, b in zip(x, x[1:])}) == 1 for x in f_xi_locs):
        nodes, elements = _subdivide(self, ele_indexes, parent, S, D, widths)
    else:
        elements = [MeshElement(node_indexes=row, basis_functions=basis, param_map=_width_map(self.elements[0], w))
                    for row, w in zip(ele_indexes, widths)]
        nodes = _fit_children(self, elements, ele_indexes.max() + 1, parent, S, D)
    #against the mean child width an even refinement leaves every element at
    #width 1, and so with no map
    _rescale_derivatives(nodes, elements, widths.mean(axis=0))

    old_nodes, old_ele_nodes = self.nodes, _element_node_lists(self)
    self.nodes, self.elements = nodes, elements
    self._clean_pts()
    parent_of_new = _parent_node_map(old_ele_nodes, basis, basis, _element_node_lists(self),
                                     parent_connectivity, f_xi_locs)
    if preserve_fixed_params:
        _transfer_fixed_params('refine', old_nodes, self.nodes, parent_of_new, basis.interpolatory)
    #new_topo_lookup is the connectivity the refinement built, which is what the
    #lattice ordering needs
    _reorder_nodes(self, reorder_nodes, topo_lookup=new_topo_lookup, generate=False,
                   parent_of_new=parent_of_new, n_old=len(old_nodes))
    self.generate_mesh()


def _element_widths(element: MeshElement) -> np.ndarray:
    """The width each direction of *element* scales its derivatives by.

    A node derivative is taken along a parametrisation shared by every element
    it serves; an element of width *w* in that parametrisation sees it scaled
    by *w*, which is what its map records on any local DOF that is a plain scaling of
    its node's field.  ``1`` along a direction with no derivatives.

    :raises NotImplementedError:
        If a direction has derivatives but no local DOF that plainly scales one.
    """
    widths = np.ones(element.ndim)
    if element.param_map is None:
        return widths
    orders = element.derivative_orders
    for d, first in enumerate(np.eye(element.ndim, dtype=int)):
        along = [element.param_map[element.local_dofs[s]] for s in np.flatnonzero((orders == first).all(1))]
        plain = [terms[0][2] for terms in along if len(terms) == 1]
        if along and not plain:
            raise NotImplementedError(f"no local DOF of this element plainly scales a derivative along "
                                      f"direction {d}, so its width cannot be read off its map")
        if plain:
            widths[d] = plain[0]
    return widths


def _width_map(element: MeshElement, widths: np.ndarray) -> Optional[dict]:
    """The map scaling each derivative local DOF by the widths of its directions.

    ``None`` -- the identity -- when every scale is 1.
    """
    scale = np.prod(np.where(element.derivative_orders, widths, 1.0), axis=1)
    if np.all(scale == 1):
        return None
    return {local_dof: [(local_dof[0], local_dof[1], float(w))] for local_dof, w in zip(element.local_dofs, scale)}


def _subdivide(field: 'MeshField', ele_indexes: np.ndarray, parent: np.ndarray, origins: np.ndarray,
               spans: np.ndarray, widths: np.ndarray) -> tuple[list, list]:
    """``(nodes, elements)`` of children that reproduce their parents exactly.

    Child *e* spans ``origins[e] + xi * spans[e]`` of element ``parent[e]``, and
    each of its local DOFs is its *widths* times the function at that lattice
    position, ``ele_indexes[e]`` naming the position across elements.  The
    nodes are the field's own, copied without their constraints, then the new.
    """
    template = field.elements[0]
    bases = template.basis_functions
    bp_inds = tuple(map(tuple, template.BasisProductInds))
    leaves = {}
    for e, (p, origin, span, width) in enumerate(zip(parent, origins, spans, widths)):
        ids, rows = _local_dof_rows(field, p)
        P = prolongation(bases, bp_inds, tuple(map(float, origin)), tuple(map(float, span)))
        scale = np.prod(np.where(template.derivative_orders, width, 1.0), axis=1)
        leaves[e] = (ids, P @ rows, np.diag(scale), [(int(ele_indexes[e, j]), f) for j, f in template.local_dofs])
    new_values, written = _functions_to_nodes(field, leaves)
    nodes = [MeshNode(loc=node.loc, **node) for node in field.nodes] + [MeshNode(**values) for values in new_values]
    return nodes, [MeshElement(node_indexes=pool, basis_functions=bases, param_map=param_map)
                   for pool, param_map in written.values()]


def _rescale_derivatives(nodes: list, elements: list, unit: np.ndarray) -> None:
    """Measure the node derivatives along a parametrisation *unit* times as wide, per direction.

    The nodes' derivatives are scaled and the elements' maps scaled back, so the
    field is unchanged.
    """
    template = elements[0]
    scale = {f: float(np.prod(unit ** orders)) for f, orders in zip(template.local_dof_fields, template.derivative_orders)}
    if all(x == 1 for x in scale.values()):
        return
    for node in nodes:
        for f in node:
            node[f] = node[f] * scale[f]
    for element in elements:
        element.param_map = _without_identity({local_dof: [(k, g, round(w / scale[g], EXACT_DIGITS))
                                                           for k, g, w in element.terms(local_dof)]
                                               for local_dof in element.local_dofs})


def _without_identity(param_map: dict) -> Optional[dict]:
    """*param_map*, or ``None`` when every local DOF is its own position's own field."""
    return None if all(terms == [(j, f, 1.0)] for (j, f), terms in param_map.items()) else param_map


def _fit_children(field: 'MeshField', elements: list, n_nodes: int, parent: np.ndarray,
                  origins: np.ndarray, spans: np.ndarray) -> list[MeshNode]:
    """Nodes fitted so each of *elements* matches its parent, which it spans ``origins + xi * spans`` of.

    A least-squares fit to ``order + 2`` samples per direction over each
    child's whole ``[0, 1]``.
    """
    from HOMER.mesh.field import MeshField  #deferred: field.py imports this module
    fields = elements[0].used_node_fields
    nodes = [MeshNode(loc=np.zeros(field.fdim), **{f: np.zeros(field.fdim) for f in fields})
             for _ in range(n_nodes)]
    children = MeshField(nodes=nodes, elements=elements)
    n = [b.order + 2 for b in elements[0].basis_functions]
    xi = np.column_stack([x.ravel() for x in np.mgrid[*[slice(0.0, 1.0, k * 1j) for k in n]]])
    child = np.repeat(np.arange(len(elements)), len(xi))
    child_xi = np.tile(xi, (len(elements), 1))
    targets = field.evaluate_embeddings_ele_xi_pair(parent[child], origins[child] + child_xi * spans[child])
    weights, columns = children.get_xi_weight_blocks(child, child_xi)
    children.linear_fit(targets, weights, sparse_columns=columns)
    return children.nodes


def refine_elements(self, element_ids) -> np.ndarray:
    """Halve the chosen elements in every direction, leaving the rest as they are.

    The refined mesh carries the truncated hierarchical (THB) space of its
    basis -- see :mod:`HOMER.mesh.hierarchy`.  A function of some level is a
    DOF where its support is refined to that level and no further, and a coarse
    one gives way to the finer ones wherever they take over, so the functions
    still sum to one.  For a nodal basis that leaves the points a child would
    put on a face shared with a coarser element *hanging*: no node, and values
    drawn from the coarser element.  Either way the field is continuous across
    every face, as smooth as its basis, and the children reproduce their
    parents exactly, so there is no fit.

    Refinement is kept admissible: an element is refined together with every
    coarser one its functions reach, so at most two levels act on any element.
    For a basis reaching one cell that is a 2:1 balance across faces, edges
    and corners; ``B3`` reaches three.  Refining again goes another level deep.

    A node of a nodal basis is a value at a point, so it stays: new nodes are
    appended, and every index into the node list survives.  A ``B3`` node is
    the coefficient of one function, which goes once refinement covers its
    whole support, and the node goes with it.  Node derivatives keep their
    parametrisation; a child sees them scaled by its width, as an unevenly
    refined element does.

    :param element_ids:
        Indices of the elements to refine; an empty list only gives every
        element its :attr:`~HOMER.mesh.element.MeshElement.box`.

    :returns:
        The indices of the elements refined, the chosen ones and those the
        balance added, in increasing order.
    """
    template = self.elements[0]
    bases = template.basis_functions
    boxes = _element_boxes(self)
    reach = _reach(template)
    chosen = _balanced(boxes, {int(e) for e in np.atleast_1d(element_ids)}, reach)
    offsets = [o[::-1] for o in itertools.product((0, 1), repeat=template.ndim)]
    bp_inds = tuple(map(tuple, template.BasisProductInds))

    #the refined mesh, an element at a time: kept, or replaced by its children
    new_boxes, sources = [], []
    for ide, (c, origin, size) in enumerate(boxes):
        if ide not in chosen:
            new_boxes.append(boxes[ide])
            sources.append((ide, None))
            continue
        for offset in offsets:
            new_boxes.append((c, tuple(x + size * o / 2 for x, o in zip(origin, offset)), size / 2))
            sources.append((ide, offset))

    #what can change: the children, and every element a function they touch reaches
    old_arrays = _box_arrays(boxes)
    near = {int(n) for e in chosen for n in _overlapping(old_arrays, boxes[e], reach)}
    rebuild = [i for i, (src, offset) in enumerate(sources) if offset is not None or src in near]

    widths = {}
    for box, element in zip(boxes, self.elements):
        c, level, index = Hierarchy.cell(box)
        widths[(c, tuple(i >> level for i in index))] = _element_widths(element) * 2 ** level
    hierarchy = Hierarchy(template, new_boxes, widths)

    #every rebuilt element's local DOFs as weighted sums of the field's DOFs, and as THB functions
    leaves = {}
    for i in rebuild:
        src, offset = sources[i]
        ids, rows = _local_dof_rows(self, src)
        if offset is not None:
            rows = prolongation(bases, bp_inds, *half(offset)) @ rows
        leaves[i] = (ids, rows, *hierarchy.extraction(Hierarchy.cell(new_boxes[i])))

    new_values, written = _functions_to_nodes(self, leaves)
    elements = [self.elements[src] for src, _ in sources]
    for i, (pool, param_map) in written.items():
        elements[i] = MeshElement(node_indexes=pool, basis_functions=bases, param_map=param_map,
                                  id=self.elements[sources[i][0]].id if sources[i][1] is None else None)
    for element, box in zip(elements, new_boxes):
        element.box = box

    nodes = list(self.nodes) + [MeshNode(**values) for values in new_values]
    self.nodes, self.elements = nodes, elements
    #a coefficient whose function refinement retired has no element left
    self._clean_pts()
    return np.array(sorted(chosen), dtype=int)


def _element_boxes(field: 'MeshField') -> list[tuple]:
    """Every element's ``(component, origin, size)``, reading a conforming mesh's lattice when unset."""
    if all(e.box is not None for e in field.elements):
        return [e.box for e in field.elements]
    _require_conforming(field, 'refine_elements on elements without a box')
    component, coords = element_lattice_coords(field._topo_lookup)
    return [(int(c), tuple(Fraction(int(x)) for x in xs), Fraction(1))
            for c, xs in zip(component, coords)]


def _box_arrays(boxes: list[tuple]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(components, origins, sizes)`` of *boxes*, as float arrays.

    Every box is dyadic -- a lattice cell halved some number of times -- so
    these are exact, and so is comparing them.
    """
    return (np.array([b[0] for b in boxes]),
            np.array([[float(x) for x in b[1]] for b in boxes]),
            np.array([float(b[2]) for b in boxes]))


def _overlapping(arrays, box: tuple, reach: int) -> np.ndarray:
    """The elements overlapping *box* grown by *reach* of its own widths on every side."""
    components, origins, sizes = arrays
    c, origin, size = box
    lo = np.array([float(x) for x in origin]) - reach * float(size)
    hi = lo + (2 * reach + 1) * float(size)
    overlaps = (origins < hi).all(1) & (origins + sizes[:, None] > lo).all(1)
    return np.flatnonzero(overlaps & (components == c))


def _reach(element: MeshElement) -> int:
    """How many cells either side the functions non-zero on a cell reach."""
    return max(int(np.ceil(max(b.node_locs) - min(b.node_locs))) for b in element.basis_functions)


def _balanced(boxes: list[tuple], chosen: set, reach: int) -> set:
    """*chosen*, grown until the mesh refined from it is admissible.

    Refining an element first refines every coarser element overlapping its
    support extension -- the cells the functions non-zero on it reach -- so at
    most two consecutive levels act on any element.  For a basis whose
    functions reach one cell, that is every coarser element touching it,
    across a face, an edge or a corner.
    """
    arrays = _box_arrays(boxes)
    chosen, frontier = set(chosen), set(chosen)
    while frontier:
        grown = {int(n) for e in frontier for n in _overlapping(arrays, boxes[e], reach)
                 if n not in chosen and boxes[n][2] > boxes[e][2]}
        chosen |= grown
        frontier = grown
    return chosen


def _functions_to_nodes(field: 'MeshField', leaves: dict) -> tuple[list, dict]:
    """The nodes and parameter maps of elements whose local DOFs are combinations of functions.

    Each function is the weighted sum of the field's DOFs read off a local DOF it
    stands alone in; one node can carry several, as at an apex its elements see
    rotated.  A function whose value is one node's location alone is that node,
    and a local DOF drawing on it is written in the field's DOFs as it was.
    Functions of a nodal basis at one mix of node locations, as along an edge
    collapsed onto one node, are one new node holding that mix of the nodes'
    fields, if each draws on it exactly; every other function is a new node of
    its own.

    :param leaves: ``{element: (dofs, rows, table, functions)}``: the element's
        local DOFs as *rows* over the field's *dofs*, and as *table* times its
        *functions*, each a ``(key, field)``.
    :returns: ``(new_values, {element: (pool, param_map)})``, ``new_values`` a
        ``{field: value}`` per node appended after the field's own.
    """
    fields = field.elements[0].local_dof_fields
    names = _dof_names(field)
    dof_of = {name: d for d, name in enumerate(names)}
    dofs = np.asarray(field.true_param_array).reshape(-1, field.fdim)
    n_old = len(field.nodes)

    drawn = {}
    for ids, rows, table, functions in leaves.values():
        for s in np.flatnonzero((table != 0).sum(1) == 1):
            t = int(np.flatnonzero(table[s])[0])
            drawn.setdefault(functions[t], (ids, rows[s] / table[s, t]))

    referenced = dict.fromkeys(functions[t][0] for _, _, table, functions in leaves.values()
                               for t in np.nonzero(table)[1])
    missing = {(key, f) for key in referenced for f in fields} - drawn.keys()
    if missing:
        raise RuntimeError(f"function {min(missing)} stands alone in no local DOF of a rebuilt "
                           f"element, so its value cannot be read off the field")

    mixes = {key: _location_mix(names, *drawn[(key, 'loc')]) for key in referenced}
    node_of = {key: mix[0][0] for key, mix in mixes.items()
               if mix is not None and len(mix) == 1 and abs(mix[0][1] - 1) < EXACT}
    new_values, joined = [], {}
    if field.elements[0].basis_functions.interpolatory:
        unmatched = (k for k, _ in drawn if k not in node_of)
        for mix, keys in _by_mix((key, mixes[key]) for key in dict.fromkeys(unmatched)):
            if len(keys) < 2:
                continue
            found = {(key, f): _drawn_from_mix(dof_of, mix, fields, *drawn[(key, f)]) for key in keys for f in fields}
            if any(v is None for v in found.values()):
                continue
            node_of.update(dict.fromkeys(keys, n_old + len(new_values)))
            new_values.append({f: sum(w * dofs[dof_of[(n, f)]] for n, w in mix) for f in fields})
            joined.update(found)
    for key in referenced:
        if key not in node_of:
            node_of[key] = n_old + len(new_values)
            new_values.append({f: drawn[(key, f)][1] @ dofs[drawn[(key, f)][0]] for f in fields})

    written = {}
    for i, (_, _, table, functions) in leaves.items():
        pool, param_map = [], {}
        for s, (j, f) in enumerate(field.elements[0].local_dofs):
            terms = []
            for t in np.flatnonzero(table[s]):
                key, g = functions[t]
                if (key, g) in joined:
                    draws = [(node_of[key], h, round(a, EXACT_DIGITS)) for h, a in joined[(key, g)]]
                elif node_of[key] < n_old:
                    ids, weights = drawn[(key, g)]
                    draws = [(*names[d], w) for d, w in zip(ids, weights) if w != 0]
                else:
                    draws = [(node_of[key], g, 1.0)]
                for node, h, w in draws:
                    if node not in pool:
                        pool.append(node)
                    terms.append((pool.index(node), h, float(w * table[s, t])))
            param_map[(j, f)] = terms
        written[i] = (pool, _without_identity(param_map))
    return new_values, written


def _parent_node_map(old_ele_nodes: np.ndarray, old_bases, new_bases, new_ele_nodes: np.ndarray,
                     parent_coords: np.ndarray, xi_breaks) -> np.ndarray:
    """Map every new global node to the old global node it coincides with.

    Element identity is preserved by both refinement and rebasing, so a new
    node is identified by *which basis node of which parent element* it
    occupies.  That is resolved purely with integer indices and exact rational
    node locations, so nothing here depends on the mesh coordinates or their
    dtype.

    :param old_ele_nodes, new_ele_nodes: Each element's global node per lattice
        position, before and after; the children of a parent consecutive.
    :param parent_coords: Each new element's sub-element index per direction.
    :param xi_breaks: Per-direction :class:`~fractions.Fraction` sub-element
        boundaries within the parent.
    :returns:
        numpy.ndarray
            The old node index for each new node, or ``-1`` where the new node
            has no counterpart.
    """
    old_shape = [len(b.node_locs) for b in old_bases]
    new_shape = [len(b.node_locs) for b in new_bases]
    ndim = len(new_shape)
    n_new_local = int(np.prod(new_shape))

    maps = _basis_node_correspondence(old_bases, new_bases, xi_breaks)

    # all_pairings orders local points with direction 0 fastest (Fortran order),
    # matching the sub-element ordering used by refine_connectivity.
    new_local_j = np.unravel_index(np.arange(n_new_local), new_shape, order='F')
    old_strides = np.concatenate([[1], np.cumprod(old_shape[:-1])]).astype(int)

    n_elements = new_ele_nodes.shape[0]
    parent_ele = np.arange(n_elements) // int(np.prod([len(b) - 1 for b in xi_breaks]))

    old_local = np.zeros((n_elements, n_new_local), dtype=int)
    valid = np.ones((n_elements, n_new_local), dtype=bool)
    for d in range(ndim):
        matched = maps[d][parent_coords[:, d], :][:, new_local_j[d]]
        valid &= matched >= 0
        old_local += np.where(matched >= 0, matched, 0) * old_strides[d]

    parent_of_new = np.full(new_ele_nodes.max() + 1, -1, dtype=int)
    if valid.any():
        rows = np.repeat(parent_ele[:, None], n_new_local, axis=1)[valid]
        parent_of_new[new_ele_nodes[valid]] = old_ele_nodes[rows, old_local[valid]]
    return parent_of_new


def _basis_node_correspondence(old_bases, new_bases, xi_breaks) -> list[np.ndarray]:
    """Per-direction map from ``(sub-element index, new basis node)`` to old basis node.

    Entry ``[c, j]`` is the index of the old basis node that the new basis node
    *j* of sub-element *c* sits exactly on top of, or ``-1`` when the new node
    has no counterpart.  The comparison is exact rational arithmetic on the
    basis node locations - never on nodal coordinates.

    :param old_bases, new_bases:
        1-D bases before and after the operation, one per direction.
    :param xi_breaks:
        Per-direction list of :class:`~fractions.Fraction` sub-element
        boundaries within the parent element, ``[0, 1]`` for a rebase.
    """
    maps = []
    for old_basis, new_basis, breaks in zip(old_bases, new_bases, xi_breaks):
        f_old = [rational(x) for x in old_basis.node_locs]
        f_new = [rational(x) for x in new_basis.node_locs]

        lookup = {}
        for i, loc in enumerate(f_old):
            lookup.setdefault(loc, i)

        matches = np.full((len(breaks) - 1, len(f_new)), -1, dtype=int)
        for c in range(len(breaks) - 1):
            lo, span = breaks[c], breaks[c + 1] - breaks[c]
            for j, loc in enumerate(f_new):
                matches[c, j] = lookup.get(lo + loc * span, -1)
        maps.append(matches)
    return maps


def _hold_pinned_locations(old_nodes, new_nodes, parent_of_new: np.ndarray) -> None:
    """Pin the coincident new nodes to their old locations, before the fit runs.

    A ``loc`` constraint on an interpolatory basis is the one kind whose value
    is known ahead of the least-squares solve, so it is the one kind the solve
    can honour: the landmark is held and the parameters around it are fitted
    to the best they can be given it.  Every other constraint takes the value
    the fit produces.
    """
    for new_index, old_index in enumerate(parent_of_new):
        if old_index < 0:
            continue
        inds = np.asarray(old_nodes[old_index].fixed_params.get('loc', []), dtype=int)
        if inds.size == 0:
            continue
        new_nodes[new_index].fix_parameter('loc', values=np.asarray(old_nodes[old_index].loc)[inds],
                                           inds=inds)


def _transfer_fixed_params(operation: str, old_nodes, new_nodes, parent_of_new: np.ndarray,
                           interpolatory: bool) -> None:
    """Carry :attr:`MeshNode.fixed_params` across to the coincident new nodes, warning of losses.

    The flags only: each constraint is asserted at whatever value *operation*
    gave the new node.  A constraint with no equivalent parameter in the new
    basis, or on an old node with no counterpart, is dropped; for a basis
    that is not interpolatory, the carried constraints only approximate the
    old ones.
    """
    transferred = 0
    dropped = 0
    matched_old = set()
    for new_index, old_index in enumerate(parent_of_new):
        if old_index < 0 or not old_nodes[old_index].fixed_params:
            continue
        matched_old.add(int(old_index))
        new_node = new_nodes[new_index]
        for param, inds in old_nodes[old_index].fixed_params.items():
            inds = np.asarray(inds, dtype=int)
            if inds.size == 0:
                continue
            if param != 'loc' and param not in new_node:
                dropped += 1
                continue
            new_node.fix_parameter(param, inds=inds)
            transferred += 1
    unmatched = sum(1 for i, node in enumerate(old_nodes) if node.fixed_params and i not in matched_old)

    if dropped or unmatched:
        logging.warning(
            f"{operation}: {transferred} fixed nodal parameter(s) preserved, but {dropped} were dropped "
            f"(no equivalent parameter in the new basis) and {unmatched} fixed node(s) had no counterpart "
            f"in the new mesh. Those degrees of freedom are now optimisable."
        )
    if transferred and not interpolatory:
        logging.warning(
            f"{operation}: the basis is not interpolatory, so fixed parameters were re-applied to the "
            f"lattice-coincident control points at their new values. This approximates the original "
            f"constraint, which is spread over several control points after {operation}."
        )


def rebase(self, new_basis: BasisGroup, in_place=False, res=10, preserve_fixed_params=True,
           reorder_nodes=True) -> 'MeshField':
    """Convert the mesh to a different set of basis functions.

    Constructs a new :class:`MeshField` with *new_basis*, sampling the
    current mesh on a dense xi grid and linearly fitting the new nodal
    parameters to match the sampled geometry.  This allows, for example,
    converting a trilinear (``L1``) mesh into a cubic-Hermite
    (``H3``) mesh without losing the shape.

    The three-step algorithm is:

    1. Determine the new node locations by evaluating the current mesh at
       the basis node positions of *new_basis*.
    2. Sample a fine xi grid in the current basis to get dense geometry
       samples.
    3. Linearly fit the new nodal parameters to these samples.

    This code explicitely nops if the rebasing is of the same type as the initial mesh.

    :param new_basis:
        The new 1-D bases, one per parametric direction; a
        :class:`~HOMER.basis_definitions.BasisGroup` such as ``H3 * 3``,
        or any list or tuple of bases.
    :param in_place:
        When ``True``, replace this field's nodes and elements with the
        rebased ones, regenerate it, and return *self*.  The default builds
        and returns a new field, leaving this one untouched.
    :param res:
        Number of xi grid points per direction used for the linear fit.
    :param preserve_fixed_params:
        When ``True`` (default), a node of the rebased mesh that sits
        exactly on an existing node inherits that node's
        :attr:`MeshNode.fixed_params`, and a pinned ``loc`` is held through
        the fit when both bases are interpolatory.  Only parameters that exist
        in both bases carry across - rebasing H3 to L1 necessarily drops the
        derivative constraints - and the dropped ones are reported.
    :param reorder_nodes:
        A rebase rebuilds the node list from the new basis, so the order it
        comes back in is an artefact of that, not the order the mesh had.
        When ``True`` (default) the rebased nodes are renumbered by
        :func:`~HOMER.mesh.reordering.reorder_nodes`: a rebase between bases
        with the same nodes - H3 to L1, say - reproduces the numbering the
        mesh had, and one that changes the node set uses
        :data:`~HOMER.mesh.reordering.DEFAULT_NODE_ORDERING`.  Pass ``False``
        to keep the raw ordering, or a strategy name to choose another.  A
        rebase to the basis the mesh already has returns a copy untouched,
        and so is unaffected either way.

    :returns:
        MeshField
            New mesh with the requested basis functions.
    """
    new_basis = BasisGroup(new_basis)
    new_mesh = deepcopy(self)
    if new_basis == self.elements[0].basis_functions:
        return new_mesh
    _require_conforming(self, 'rebase')

    eval_pts = np.array(all_pairings(*[b.node_locs for b in new_basis]))
    new_elements = []
    new_pts = []

    used_fields = MeshElement(node_ids=[np.arange(eval_pts.shape[0])], basis_functions=new_basis).used_node_fields

    _, ele_indexes = global_nodes_from_ele_localnodes(eval_pts, self._topo_lookup)
    if new_basis.interpolatory and not used_fields:
        ele_indexes = _join_on_parent_nodes(self, eval_pts, ele_indexes)
    for _ in range(ele_indexes.max() + 1):
        new_pts.append(MeshNode(loc=np.zeros(self.fdim), **{uf:np.zeros(self.fdim) for uf in used_fields}))
    for ele_pts in ele_indexes:
        new_elements.append(MeshElement(node_indexes=ele_pts, basis_functions=new_basis))
    from HOMER.mesh.field import MeshField  #deferred: field.py imports this module
    new_mesh = MeshField(nodes=new_pts, elements=new_elements)

    egrid = self.xi_grid(res=res, boundary_points=False)
    el = (np.ones((1, res**self.ndim)) * np.arange(len(self.elements))[:, None]).flatten().astype(int)
    xi = np.tile(egrid.reshape(-1, self.ndim), (len(self.elements), 1))
    #rebasing keeps the element topology, so the parent element is the element.
    #The map serves the constraint transfer and the reordering alike, and is
    #built before the fit, which is what the pinned locations constrain.
    parent_of_new = None
    old_basis = self.elements[0].basis_functions
    interpolatory = old_basis.interpolatory and new_basis.interpolatory
    if preserve_fixed_params or resolve_strategy(reorder_nodes) is not None:
        parent_of_new = _parent_node_map(_element_node_lists(self), old_basis, new_basis, ele_indexes,
                                         np.zeros((len(new_elements), self.ndim), dtype=int),
                                         [[Fraction(0), Fraction(1)]] * self.ndim)
    if preserve_fixed_params and interpolatory:
        _hold_pinned_locations(self.nodes, new_mesh.nodes, parent_of_new)
        new_mesh.generate_mesh()

    weights, columns = new_mesh.get_xi_weight_blocks(el, xi)
    locs = self.evaluate_embeddings_ele_xi_pair(el, xi)
    new_mesh.linear_fit(weight_mat=weights, targets=locs, sparse_columns=columns)

    if preserve_fixed_params:
        _transfer_fixed_params('rebase', self.nodes, new_mesh.nodes, parent_of_new, interpolatory)

    #a rebase keeps the element topology, so this mesh's connectivity is the
    #new one too - and it is populated, which new_mesh's is not yet.
    _reorder_nodes(new_mesh, reorder_nodes, topo_lookup=self._topo_lookup, generate=False,
                   parent_of_new=parent_of_new, n_old=len(self.nodes))
    new_mesh.generate_mesh()

    if in_place:
        self.nodes = new_mesh.nodes
        self.elements = new_mesh.elements
        self.generate_mesh()
        return self
    return new_mesh


def _join_on_parent_nodes(field: 'MeshField', xi: np.ndarray, ele_indexes: np.ndarray) -> np.ndarray:
    """*ele_indexes* with the new nodes at one mix of the parent's node locations made one node.

    The topology already joins nodes across faces; this also joins those
    along an edge or face collapsed onto a single node, which no face pairs,
    as at an apex.  For a value-only basis, where a node is nothing but its
    value.  The weights come in the field's float32, so are compared to its
    precision.
    """
    n_ele, n_pts = ele_indexes.shape
    weights, columns = field.get_xi_weight_blocks(np.repeat(np.arange(n_ele), n_pts), np.tile(xi, (n_ele, 1)))
    names = _dof_names(field)

    mixes = (_location_mix(names, c, w, tol=FLOAT32) for w, c in zip(np.asarray(weights), np.asarray(columns)))
    joined = np.arange(ele_indexes.max() + 1)
    for _, news in _by_mix(zip(ele_indexes.ravel(), mixes), FLOAT32_DIGITS):
        joined[news] = joined[news[0]]
    return np.unique(joined, return_inverse=True)[1][ele_indexes]
