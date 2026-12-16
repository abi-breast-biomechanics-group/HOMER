# Basis Function Definitions

Every field HOMER holds is a weighted sum of basis functions over an element's parametric coordinates, each of which runs over
$\xi \in [0, 1]$.  

The development follows Sir Peter Hunter and Andrew Pullan's
[*FEM/BEM Notes*](https://auckland.figshare.com/articles/journal_contribution/FEM_BEM_Notes/5440000),
the Auckland course notes these elements come from; section numbers below
point into Chapter 1, *Finite Element Basis Functions*.

---

## A field over one element

A one-dimensional field over an element is the sum of its nodal parameters
$u_n$, each weighted by a basis function (§1.1–1.2):

$$u(\xi) = \sum_n \phi_n(\xi)\, u_n$$

A `Basis` is that list of $\phi_n$, plus what a mesh needs to know about them.

```python exec="true" source="above" session="basis-definitions"
import numpy as np
from HOMER import L1

print(L1.weights)          # what each basis function weights
print(L1.node_locs)        # where in [0, 1] its node sits
print(L1.order)            # polynomial order

xi = np.linspace(0, 1, 5)
print(np.asarray(L1.fn(xi)))   # (n_pts, n_basis)
```

`fn` takes the $\xi$ values and returns one column per weight, so the field is
`phi @ params` and nothing more. 

---

## The Lagrange family

`L1` to `L4` are the Lagrange bases: order 1 to 4, with nodes spread evenly
across the element and one parameter — the field value — at each (§1.2, §1.4).

```python exec="true" source="above" session="basis-definitions"
import matplotlib.pyplot as plt
from HOMER import L2, L3, L4

xi = np.linspace(0, 1, 201)

fig, axes = plt.subplots(2, 2, figsize=(9, 6), sharex=True, sharey=True)
for ax, basis in zip(axes.flat, (L1, L2, L3, L4)):
    for weight, phi in zip(basis.weights, np.asarray(basis.fn(xi)).T):
        ax.plot(xi, phi, label=weight)
    ax.vlines(basis.node_locs, -0.4, 1.1, colors='k', lw=0.5, ls=':')
    ax.axhline(0, lw=0.5, c='k')
    ax.set_title(f'{basis.name} — order {basis.order}')
    ax.legend(fontsize=8, ncols=2)

fig.supxlabel('xi'); fig.supylabel('phi')
plt.show()
```

For Lagrange bases, $\phi_n$ is 1 at its own node and 0 at every other one. 
$\phi_a(\xi_b) = \delta_{ab}$, so the parameters *are* the field values at the nodes.
Between these nodes, the values are interpolated, this is an`interpolatory` basis.

```python exec="true" source="above" session="basis-definitions"
print(np.round(np.asarray(L3.fn(np.array(L3.node_locs))), 6))
print(L3.interpolatory)
```

---


## Cubic Hermite: value and slope

`H3` carries two parameters at each of its two nodes: the field value, and its
derivative with respect to $\xi$. 
The basis functions are cubic, chosen so that each function contributes to exactly
one of those four quantities (§1.6, eq. 1.14):

```python exec="true" source="above" session="basis-definitions"
from HOMER import H3

print(H3.weights)      # value and slope, at node 0 then node 1
print(H3.node_locs)

fig, (ax, dax) = plt.subplots(1, 2, figsize=(10, 4))
for weight, phi, dphi in zip(H3.weights,
                             np.asarray(H3.fn(xi)).T,
                             np.asarray(H3.deriv[1](xi)).T):
    ax.plot(xi, phi, label=weight)
    dax.plot(xi, dphi, label=weight)

for a, title in ((ax, 'H3'), (dax, 'dH3/dxi')):
    a.vlines(H3.node_locs, *a.get_ylim(), colors='k', lw=0.5, ls=':')
    a.axhline(0, lw=0.5, c='k')
    a.set_title(title); a.set_xlabel('xi'); a.legend(fontsize=8)

plt.show()
```

The left panel is the `x0`/`x1` pair behaving like `L1`'s, but flattened to
zero slope at both ends, and the `dx0`/`dx1` pair vanishing at both nodes —
they contribute no value there.  The right panel is where they do their work: each derivative
weight has unit slope at its own node and zero slope at the other, so the
parameter multiplying it *is* $\partial u / \partial \xi$ there.

```python exec="true" source="above" session="basis-definitions"
ends = np.array(H3.node_locs)
print(np.round(np.asarray(H3.fn(ends)), 6))        # values at the nodes
print(np.round(np.asarray(H3.deriv[1](ends)), 6))  # slopes at the nodes
```

Because that derivative is shared with the neighbouring element, the field is
C¹ across the boundary rather than merely continuous, making `H3` meshes well suited to 
smooth surfaces.

```python exec="true" source="above" session="basis-definitions"
from HOMER import MeshElement

print(MeshElement(node_indexes=[0, 1, 2, 3], basis_functions=H3**2).used_node_fields)
print(MeshElement(node_indexes=list(range(8)), basis_functions=H3**3).used_node_fields)
```

!!! note "Derivatives are with respect to xi, not arclength"
    The notes take one further step (§1.6, eq. 1.15): each nodal derivative is
    scaled by an element "scale" factor, so that it is the *arclength*
    derivative that is shared between elements.  By default HOMER keeps the
    $\xi$-derivative itself — the same interpolation with every scale factor
    taken as 1. An element's scale factors are represented by its parameter map
    [parameter map](../architecture.md#parameter-maps).

---

## Cubic B-spline: parameters that are not nodal values

`B3` is not an interpolating basis  Its four parameters per direction are control
points. The control points are shared with the neighbouring elements, and the modelled
curve does not have to pass through these control points.

```python exec="true" source="above" session="basis-definitions"
from HOMER import B3

print(B3.weights, B3.node_locs, B3.interpolatory)

fig, ax = plt.subplots(figsize=(6, 4))
for weight, phi in zip(B3.weights, np.asarray(B3.fn(xi)).T):
    ax.plot(xi, phi, label=weight)
ax.plot(xi, np.asarray(B3.fn(xi)).sum(axis=1), 'k--', lw=1, label='sum')
ax.set_title('B3'); ax.set_xlabel('xi'); ax.legend(fontsize=8)
plt.show()
```

No weight reaches 1, and at either end three of the four have non-zero weights.
The element starts at $(P_0 + 4P_1 + P_2)/6$, a blend of the non-zero control points
rather than a point on the net:

```python exec="true" source="above" session="basis-definitions"
print(np.round(np.asarray(B3.fn(np.array([0., 1.]))), 4))
```

That overlap is makes a B-spline C² continuituous.
This different behaviour is carried on the flag `interpolatory=False`.
Refinement and `rebase` use it to decide whether a fixed nodal value may be carried 
across rebasing and refinement.  See [Basis conversion](rebase.md).

---

## Basis functions as weighting functions

Read alternatively, $\phi_n$ is a *weighting function* on node $n$'s parameter, zero by the time neighbouring nodes are
reached (§1.3).

The Galerkin method is the step of using those same functions as the weights
in a weighted-residual statement of the governing equation (§2.1, and §2.3 for why that choice of weight).

```python exec="true" source="above" session="basis-definitions"
from HOMER.geometry import cube

mesh = cube()
gauss_xi, gauss_w = mesh.gauss_grid([3, 3, 3])
print(gauss_xi.shape, gauss_w.sum())
```

27 points across the element, with weights summing to the volume of the unit
$\xi$-cube they cover.

The Sobolev smoothing term used when fitting is an example of this integral.
`evaluate_sobolev` weights every mixed derivative of the element at those Gauss points.
It is further described in [Mesh fitting](fitting.md).

---

## The outer product

A 2-D element is the outer product of two 1-D bases, one per parametric
direction (§1.5):

$$\Phi_{ab}(\xi_0, \xi_1) = \phi_a(\xi_0)\, \phi_b(\xi_1)$$

For `L1` in both directions this gives the four bilinear weights of Figure
1.9 of the notes — each 1 at its own corner and 0 at the other three, the
Kronecker property carried over from 1-D by the product:

```python exec="true" source="above" session="basis-definitions"
grid = np.linspace(0, 1, 41)
xi0, xi1 = np.meshgrid(grid, grid, indexing='ij')
phi = np.asarray(L1.fn(grid))

fig, axes = plt.subplots(2, 2, figsize=(9, 7),
                         subplot_kw={'projection': '3d'})
for ax, (a, b) in zip(axes.flat, [(0, 0), (1, 0), (0, 1), (1, 1)]):
    ax.plot_surface(xi0, xi1, np.outer(phi[:, a], phi[:, b]), cmap='viridis')
    ax.set_title(f'{L1.weights[a]}(xi_0) * {L1.weights[b]}(xi_1)', fontsize=9)
    ax.set_xlabel('xi_0', labelpad=-6); ax.set_ylabel('xi_1', labelpad=-6)
    ax.set_zticks([0, 1]); ax.tick_params(labelsize=6, pad=-2)

plt.show()
```

A 3-D element is the same construction with a third factor, and the number of
element parameters is the product of the 1-D counts: 4 for `L1**2`, 8 for
`L1**3`, 16 for `H3**2`.

### How the product is indexed

An element does not store the surface or volume it defines.
It defines which pair of 1-D weights each of its local parameters multiplies.
The pairs are stored as `BasisProductInds`, and the evaluation calls `N2_weights`:

```python exec="true" source="above" session="basis-definitions"
from HOMER.basis_definitions import N2_weights

element = MeshElement(node_indexes=[0, 1, 2, 3], basis_functions=L1**2)
print(element.BasisProductInds)

point = np.array([[0.3, 0.7]])
w0, w1 = L1.fn(point[:, 0]), L1.fn(point[:, 1])
print(np.ravel(N2_weights(w0, w1, element.BasisProductInds)))
print([float(w0[0, a] * w1[0, b]) for a, b in element.BasisProductInds])
```

The pairs are ordered to match the parameter vector, which runs node by node
with each node's derivative fields in a fixed order. 
For `H3**2` the first four pairs are node 0's value, `du`, `dv` and `dudv`.

```python exec="true" source="above" session="basis-definitions"
print(MeshElement(node_indexes=[0, 1, 2, 3], basis_functions=H3**2).BasisProductInds[:4])
```

[Node indexing](node-indexing.md) covers that ordering from the mesh side.

### The algebra is the outer product of the polynomials

Which is why the directions of an element are combined with `*`:

```python exec="true" source="above" session="basis-definitions"
print(L1 * L1)      # bilinear, the element drawn above
print(H3 * L1)      # Hermite in xi_0, linear in xi_1
print(H3**3)        # tricubic Hermite; ** is the tensor power
```

`H3 * L1`is the statement that the element takes the outer product of a Hermite direction with a linear
one, in that order.  The result is a `BasisGroup`, with further details in
[Mixed basis functions](mixed-basis.md).

---

## Further reading

Hunter, P.J. and Pullan, A.J., *FEM/BEM Notes*, University of Auckland —
[figshare](https://auckland.figshare.com/articles/journal_contribution/FEM_BEM_Notes/5440000).

| Topic | Section |
| --- | --- |
| Interpolating a field with nodal parameters | §1.1–1.2 |
| Basis functions as weighting functions | §1.3 |
| Quadratic and higher-order Lagrange | §1.4 |
| Two- and three-dimensional tensor-product elements | §1.5 |
| Cubic Hermite, scale factors, the bicubic basis | §1.6 |
| The Galerkin weighted-residual method | §2.1, §2.3 |
| Gaussian quadrature | §2.8 |
