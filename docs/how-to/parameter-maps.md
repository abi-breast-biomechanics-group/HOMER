# Parameter maps

An element usually reads its parameters straight off its nodes.  A *parameter
map* lets it read a weighted sum of node fields instead.
This lets smooth meshes, like Cubic Hermite, represent topologies that would
otherwise be impossible.

This guide uses a parameter map to build a cap that closes the open end of a cylinder, creating a new top node.

---

## Local and global parameters

A mesh keeps one list of **global parameters**: every field of every node 
`loc`, and for a Hermite basis `du`, `dv` and `dudv`. 
These are all degrees of freedom (*DOF*) of `fdim` numbers.
These global parameters are solved for by the fit.
Each element that relies on a node's *DOF* must reference it in the same way.
This can make defining complicated geometries complicated, and forces cubic-Hermite meshes 
to sit on a lattice.


We can introduce one more layer of abstraction.
Rather than directly using global parameters, an element evaluates from its own **local parameters**.
We can then say that these local *DOF* are a linear map of the relevant global *DOF* for each mesh.
The simplest such map is the identity, but the local *DOF* are generally a matrix multiplication of the global *DOF*.

```python exec="true" source="above" session="parameter-maps"
import numpy as np
from HOMER import H3, Mesh, MeshElement, MeshNode

element = MeshElement(node_indexes=[0, 1, 2, 3], basis_functions=H3**2)
print(element.local_dofs[:4])
```

Because this mapping is close to a sparse identity matrix, by default HOMER represents this matrix as a list of altered nodes.
This list of altered nodes is the parameter map.
For the default identity map, the local parameter `(j, 'du')` is the `du`
of the node at corner `j`.

```python exec="true" source="above" session="parameter-maps"
print(element.terms((0, 'du')))
```

---

## Closing a cylinder at a point

Four bicubic-Hermite elements wrapped into a cylinder, $\xi_0$ running around
it and $\xi_1$ along it:

```python exec="true" source="above" session="parameter-maps"
quarter = np.pi / 2

def cylinder():
    nodes = [MeshNode(loc=[np.cos(t), np.sin(t), z],
                      du=quarter * np.array([-np.sin(t), np.cos(t), 0]),   # around
                      dv=[0, 0, 2.0],                                      # along
                      dudv=np.zeros(3))
             for z in (0.0, 2.0) for t in quarter * np.arange(4)]
    wall = [MeshElement(node_indexes=[e, (e + 1) % 4, 4 + e, 4 + (e + 1) % 4],
                        basis_functions=H3**2) for e in range(4)]
    return nodes, wall

nodes, wall = cylinder()
Mesh(nodes=nodes, elements=wall).plot()
```

The open end can be closed with four more elements, one above each wall
element, whose far edges all collapse onto a single top node.  Each is still
a four-cornered `H3**2` element; two of its corners are simply the same node.
Along the rim nothing is unusual.
The cap elements run the same way as the wall, so they read the rim nodes through the identity and the surface is
smooth across the rim.

The top is the difficulty.  Each cap element is arriving from different directions, so $\partial x / \partial \xi_1$ at the top has to point a different way at each of the eight corners that share it, while there is only one top node `dv`:

```python exec="true" source="above" session="parameter-maps"
def cap_elements(param_map):
    return [MeshElement(node_indexes=[4 + e, 4 + (e + 1) % 4, 8, 8],
                        basis_functions=H3**2, param_map=param_map(e)) for e in range(4)]

nodes, wall = cylinder()
top = MeshNode(loc=[0, 0, 3.0], du=np.zeros(3), dv=[-1.5, 0, 0], dudv=np.zeros(3))
naive = Mesh(nodes=nodes + [top], elements=wall + cap_elements(lambda e: None))
naive.plot()

# d x / d xi_1 at the top, along the middle of each cap element
middles = np.tile([0.5, 1.0], (4, 1))
print(np.round(naive.evaluate_jacobians_ele_xi_pair(np.arange(4, 8), middles)[..., 1], 2))
```

Every meridian reaches the top heading in the same direction, and the cap
folds into a single spike.
Setting it to zero lets the four agree, but the mesh becomes degenerate.

---

## A parameter map cap

What the elements need is the same pair of vectors, turned to each corner's
angle.  Let the top node hold the derivative for the meridian at angle 0 in
`dv`, and the same vector turned a quarter in `du`.  The meridian at angle
$\theta$ then arrives along

$$\cos\theta \; \mathtt{dv} + \sin\theta \; \mathtt{du}$$

which is a weighted sum of two fields of one node: a parameter map.  The
collapsed edge has no length, so the local `du` is zero, and the local `dudv`
is how the expression above changes with $\xi_0$, which covers a quarter turn
per element. 
Like most parameter maps, this means that the node parameters are a sparse, near-identity, matrix 
multiplication of the global degrees of freedom.

`param_map` expresses this sparse mapping as a list of `(corner, field, weight)` terms.
The corners index the element's own `nodes`, not the mesh's.  Any corners not specified default to the identity.
As such, we only need to specify the mapped elements, the standard corners and the top `loc` stay unchanged.

```python exec="true" source="above" session="parameter-maps"
def turned(e):
    param_map = {}
    for j in (2, 3):                          # the two corners at the top
        angle = quarter * (e + j % 2)
        c, s = np.cos(angle), np.sin(angle)
        param_map[(j, 'du')] = []
        param_map[(j, 'dv')] = [(j, 'dv', c), (j, 'du', s)]
        param_map[(j, 'dudv')] = [(j, 'dv', -quarter * s), (j, 'du', quarter * c)]
    return param_map

def capped():
    nodes, wall = cylinder()
    top = MeshNode(loc=[0, 0, 3.0], du=[0, -1.5, 0], dv=[-1.5, 0, 0], dudv=np.zeros(3))
    top.fix_parameter('dudv')                 # no element reads it
    return Mesh(nodes=nodes + [top], elements=wall + cap_elements(turned))

mesh = capped()
mesh.plot()
print(np.round(mesh.evaluate_jacobians_ele_xi_pair(np.arange(4, 8), middles)[..., 1], 2))
```

The four derivatives now turn with the elements and lie in one plane, so the
cap is smooth over the top.

---

## What the top can do

The whole cap hangs off one node: where it is, and the two vectors that span
its tangent plane.  Those are ordinary parameters, so moving them reshapes the
cap, and all four elements follow together:

```python exec="true" source="above" session="parameter-maps"
tilted = capped()
tilted.nodes[8].loc = np.array([0.3, 0, 3.2])
tilted.nodes[8]['dv'] = np.array([-1.5, 0, -0.8])     # tip the tangent plane
tilted.generate_mesh()
tilted.plot()
print(len(tilted.optimisable_param_array) - 96, "free parameters in the cap")
```

Nine numbers is all a fit has to shape the cap with.

---

## A cap drawn from the rim

The terms of a map are not limited to the corner they fill and can be drawn from any node of the element.
As such, we can make the top corners take their derivatives from the rim nodes.

```python exec="true" source="above" session="parameter-maps"
def from_rim(e):
    return {(2, 'du'): [], (2, 'dv'): [(1, 'du', 1.0)],  (2, 'dudv'): [(0, 'du', -quarter)],
            (3, 'du'): [], (3, 'dv'): [(0, 'du', -1.0)], (3, 'dudv'): [(1, 'du', -quarter)]}

def rim_capped():
    nodes, wall = cylinder()
    return Mesh(nodes=nodes + [MeshNode(loc=[0, 0, 3.0])], elements=wall + cap_elements(from_rim))

rim_mesh = rim_capped()
rim_mesh.plot()
print(np.round(rim_mesh.evaluate_jacobians_ele_xi_pair(np.arange(4, 8), middles)[..., 1], 2))
print(len(rim_mesh.optimisable_param_array) - 96, "free parameters in the cap")
```

Every derivative at the top is now read from the rim, so the top node only needs to define `loc`.
It follows the rim, so stretching the rim stretches the cap with it:

```python exec="true" source="above" session="parameter-maps"
stretch = np.array([1.6, 0.6, 1.0])
for node in rim_mesh.nodes[4:8]:
    node.loc = node.loc * stretch
    node['du'] = node['du'] * stretch
rim_mesh.generate_mesh()
rim_mesh.plot()
print(np.round(rim_mesh.evaluate_jacobians_ele_xi_pair(np.arange(4, 8), middles)[..., 1], 2))
```

Which to use is a choice of what the fit should be free to move: the first cap
gives the cap its own tangent plane, this one ties it to the wall below.

---

## Refining the cap

If more refinement degrees of freedom are necessary, the mesh can be refined.
Refinement fully supports mapped elements.
`refine_elements` refines the chosen elements and leaves the rest unmodified:

```python exec="true" source="above" session="parameter-maps"
grid = np.linspace(0, 1, 9)
xi = np.array([[a, b] for a in grid for b in grid])

# the first quarter of cap element 4, before and after
before = mesh.evaluate_embeddings_ele_xi_pair(np.full(len(xi), 4), xi / 2)
mesh.refine_elements([4, 5, 6, 7])
after = mesh.evaluate_embeddings_ele_xi_pair(np.full(len(xi), 4), xi)

on_axis = sum(np.allclose(node.loc[:2], 0) for node in mesh.nodes)
print(f"{len(mesh.elements)} elements, {len(mesh.nodes)} nodes, {on_axis} at the top, "
      f"{len(mesh.hanging)} hanging faces, moved by {np.abs(before - after).max():.1e}")
mesh.plot()
```

The children reproduce the cap exactly.  Those at the top inherit the map,
still collapsed onto the one top node, and the children on the rim hang on
the unrefined wall. This is a new parameter map, generated by the mesh refinement:

```python exec="true" source="above" session="parameter-maps"
print(mesh.elements[-1].terms((2, 'dv')))     # a top corner, still turned
print(mesh.elements[4].terms((1, 'loc')))     # a rim corner, drawn from the wall
```

A child refines again like any other element, taking the wall elements it
touches along to keep neighbours within one level of each other:

```python exec="true" source="above" session="parameter-maps"
refined = mesh.refine_elements([4])
print(f"refined {refined.tolist()}: {len(mesh.elements)} elements, {len(mesh.hanging)} hanging faces")
mesh.plot()
```

`refine` subdivides every element of a mapped mesh in the same way.

---

## Limitations

- **The top is smooth, but singular.**  The surface has a tangent plane
  there, but $\partial x / \partial \xi_0$ is zero along the collapsed edge,
  so a normal or a strain evaluated exactly at the top is not defined.
- **A weight is one number.**  It scales every component of a field alike, so
  a map can scale, flip and mix the fields of the element's nodes, as the
  caps mix `du` and `dv`, but cannot mix the components of one.
- **Weights are not parameters.**  They belong to the element and a fit does
  not change them: the cap's angles are fixed when it is built.
- **A field nothing reads is still a parameter.**  No element of the first cap
  draws on the top node's `dudv`, so it is pinned there; left free, a fit
  would have a parameter with no effect.  A node need not carry a field
  nothing reads, which is how the second cap avoids it. This can be mitigated by fitting the parameters.
- **A map is not checked against its neighbours.**  Two elements that share a
  whole face must still read that face's nodes alike, as the cap and wall do
  along the rim.  If a map makes them differ there, `refine` and
  `refine_elements` take one element's reading for both and return a wrong
  mesh without raising.
- **Points are not carried over the top.**  The collapsed edge has no
  neighbour, so `topomap` does not step from one cap element to the one
  opposite.

The map is saved and loaded with the mesh; see [Saving and loading](io.md).
How it is assembled for evaluation is described under
[Architecture](../architecture.md#parameter-maps).
