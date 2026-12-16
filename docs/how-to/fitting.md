# Mesh Fitting and Optimisation

HOMER offers two main pre-built fitting strategies:

1. **Linear least-squares** (`get_xi_weight_mat` + `linear_fit`) – fast when
   the parametric embeddings are fixed.
2. **Nonlinear optimisation** (`point_cloud_fit` + `scipy.optimize`) – for
   free-form shape optimisation against a point cloud.

However, as HOMER uses JAX to implement the mesh representations, it allows very expressive manipulations of mesh geometry
while still automatically defining the Jacobian.

---

## Linear fitting

Use this when you can compute (or embed) the xi coordinates in advance and
only need to update nodal values.

```python exec="true" source="above" session="fitting"
from copy import deepcopy

import numpy as np
import pyvista as pv

from HOMER import L3
from HOMER.examples import bulged_patch
from HOMER.geometry import basic_surface

# 1. A curved target and a flat cubic mesh to pull onto it, as
#    tests/test_fitting.py fits them: both refined from one quad, so element
#    k of each covers the same parametric patch
target_mesh = bulged_patch()
target_mesh.refine(2)

mesh = basic_surface(basis=L3**2)
mesh.refine(2)
before = deepcopy(mesh)

res = 5
xis = mesh.xi_grid(res)
# Repeat the grid for each of 4 elements
xis_tiled = np.tile(xis, (4, 1))
elem_ids = np.repeat(np.arange(4), res**2)

# 2. Sample target geometry at those (elem, xi) locations
target_pts = np.asarray(target_mesh.evaluate_embeddings_ele_xi_pair(elem_ids, xis_tiled))

# 3. Build the weight matrix
W = mesh.get_xi_weight_mat(elem_ids, xis_tiled)

# 4. Solve the linear system in-place
mesh.linear_fit(target_pts, weight_mat=W)

def with_targets(scene):
    scene.add_points(target_pts, color='b', point_size=3,
                     render_points_as_spheres=True)

s = pv.Plotter(shape=(1, 2))
s.subplot(0, 0); before.plot(s); with_targets(s)
s.subplot(0, 1); mesh.plot(s, node_colour='g'); with_targets(s)
s.link_views()
s.show()
```

!!! note
    `linear_fit` needs at least as many points as the system has *free*
    columns.  The columns are parameters, not nodes: a Hermite node carries
    four parameter blocks in 2-D and eight in 3-D, so a 4-node H3 patch with
    nothing fixed already needs 16 points.  Increase `res` if you see an
    assertion error.

### Fixed parameters in a linear fit

Parameters fixed with `MeshNode.fix_parameter()` are held at their current
values.  They are a known contribution to the targets, so the solve moves them
to the right-hand side and fits only the free columns.

```python exec="true" source="above" session="fitting"
mesh.nodes[0].fix_parameter('loc')          # this corner stays where it is
mesh.nodes[4].fix_parameter('loc', inds=[2])  # this one only holds its z
mesh.generate_mesh()

mesh.linear_fit(target_pts, weight_mat=W)
```

Fixing also makes the system *smaller*, so it will get ever so slightly faster.

!!! note "Fixing is per component"
    `fix_parameter('loc', inds=[2])` pins only *z*, so the free set can differ
    between the components of the field.  `W` is shared across them, so
    components that share a free set share a solve: one solve for the usual
    mesh, at most `fdim` when the constraints cut across components.

---

## Nonlinear fitting

The function `point_cloud_fit` is an example of a model-to-data based fit.
It samples the mesh on an xi grid with `evaluate_embeddings`, measures the
distance from each sample to its nearest target point through a SciPy KD-tree
(wrapped in a JAX custom-JVP callback, see `HOMER.optim`), and appends a Sobolev
smoothness term. 

The fitting function is passed through `jacobian` using JAX to define the sparse 
representation of the jacobian.

```python exec="true" source="above" session="fitting"
from HOMER import H3
from HOMER.fitting import point_cloud_fit
from scipy.optimize import least_squares

# 1. The target as an unstructured cloud, and a flat Hermite patch to fit
cloud = bulged_patch()
cloud_grid = cloud.xi_grid(20)
target_cloud = np.asarray(cloud.evaluate_embeddings_ele_xi_pair(
    np.zeros(len(cloud_grid), int), cloud_grid))

fit_mesh = basic_surface(basis=H3**2)
start = np.asarray(fit_mesh.optimisable_param_array)
flat = deepcopy(fit_mesh)

# 2. Build the cost function and Jacobian
fitting_fn, jac_fn = point_cloud_fit(
    fit_mesh, target_cloud, sob_weight=0.0, compile=True
)

# 3. Run the optimiser
result = least_squares(fitting_fn, start, jac=jac_fn, max_nfev=60)

# 4. Apply the optimised parameters
fit_mesh.update_from_params(result.x)

def with_cloud(scene):
    scene.add_points(target_cloud, color='b', point_size=2,
                     render_points_as_spheres=True)

s = pv.Plotter(shape=(1, 2))
s.subplot(0, 0); flat.plot(s); with_cloud(s)
s.subplot(0, 1); fit_mesh.plot(s, node_colour='g'); with_cloud(s)
s.link_views()
s.show()
```

The flat patch it started from is on the left and the fitted one on the right,
against the same cloud.  Only the four corner nodes moved: what pulls the
interior onto the curve is the Hermite tangents, which are parameters of those
same four nodes.

### Sobolev regularisation

The `sob_weight` parameter adds a Sobolev smoothness term that penalises
high curvature in the mesh surface.  Increase it if the mesh develops
wrinkles:

```python exec="true" source="above" session="fitting"
fitting_fn, jac_fn = point_cloud_fit(fit_mesh, target_cloud, sob_weight=0.1)
```

The term itself is `mesh.evaluate_sobolev()`, which evaluates every non-trivial
combination of derivative orders at the element's Gauss points.  

However, note that this is a regulariser: it explicitely trades surface fit accuracy
for a notion of 'smoothness'. If you use this term, you should perform some kind of 
hyperparameter tuning, e.g. L curve regularisation.

---

## Jacobian calculation

Because the mesh evaluation is written in JAX, any residual you can express
with it is differentiated for you: `jacobian(cost_function,
init_estimate=...)` returns the JIT-compiled cost and a Jacobian function, both
in the shape `scipy.optimize.least_squares` expects.  

```python exec="true" source="above" session="fitting"
import jax.numpy as jnp

from HOMER import jacobian

elements, xis = elem_ids, xis_tiled

def cost(params):
    pts = mesh.evaluate_embeddings_ele_xi_pair(elements, xis, fit_params=params)
    return jnp.ravel(pts - target_pts)

fitting_fn, jac_fn = jacobian(cost, init_estimate=mesh.optimisable_param_array)
```

These Jacobians are almost always sparse: a residual sampled inside one element
depends only on the parameters of that element's nodes.  `jacobian` exploits
that by default (`sparse=True`), building the derivative with `sparsejac`'s
forward-mode AD over a sparsity pattern and returning a
`scipy.sparse.coo_array`; `sparse=False` falls back to a dense `jax.jacfwd`,
which is the better choice for small problems.

With no `sparsity` given, the pattern is found by `estimate_sparsity`, which
perturbs one parameter at a time and records which outputs move.  It is exact
enough, and memory-cheap, but it costs one residual evaluation per parameter --
slow on any real mesh.  It also detects *structural* dependence only: an output
that happens not to move under a unit step at `init_estimate` is recorded as
independent, so pass a starting estimate representative of where the optimiser
will actually work.

### Recovering the pattern from the topology

A mesh already knows its sparsity pattern from the element-to-node map (see
[Topology mapping](topology.md)).  `get_colouring_dict` turns that into a
colouring, grouping parameters that can never influence the same output:

```python exec="true" source="above" session="fitting"
from HOMER import L1
from HOMER.geometry import cube

coloured = cube(basis=L1**3)
coloured.refine(4)

colours, seed_values, seed_indices = coloured.get_colouring_dict(
    fields_seperable=True, seed_matrix=True)
n_colours = max(colours.values()) + 1
print(f"{n_colours} colours over {len(colours)} parameters")
```
Typically, the colouring is the
eight-way checkerboard that lets every node be perturbed alongside its
next-but-one neighbours.  

```python exec="true" source="above" session="fitting"
node_colours = np.array([colours[3 * i] for i in range(len(coloured.nodes))])
coloured.plot(node_colour=node_colours, node_size=25,
              node_col_scalar_name='colour')
```

`fields_seperable=True` treats each component of a vector field as its own
output, which is true of embedding evaluation (but not of, say, a local
Jacobian determinant) and needs markedly fewer colours.  The seed matrices are
`(n_parameters, n_colours)`, one entry per parameter: `seed_values` holds a 1
there and `seed_ranks` holds the parameter's position within its own colour.

One `jvp` per colour then compresses the whole Jacobian, because at most one
parameter of a given colour reaches any given row. 
The weight is compressed by rank, which allows on the order of up to 2M parameters
to be compressed to 216 colours. 
`n_colours` evaluations recover a pattern that probing would have charged
`n_parameters` for.

`make_jac_for_mesh_func` wraps this:

```python exec="true" source="above" session="fitting"
from HOMER import make_jac_for_mesh_func

params = np.asarray(mesh.optimisable_param_array)

def residual(params):
    return cost(params)

fun, jac_fn = make_jac_for_mesh_func(mesh, residual)
jac = jac_fn(params)          # csr_array, (n_residuals, n_parameters)
print(fun(params).shape, jac.shape, jac.nnz, "non-zeros")
```

It returns the compiled residual and its Jacobian, the pair
`scipy.optimize.least_squares` takes.  The Jacobian is a
`scipy.sparse.csr_array`, which goes straight to the solver with no
conversion.

### Keeping the pattern between calls

The second pass to decode sparsity is only needed when the sparsity changes.
Decoded columns are kept between calls.  
They are tested by comparing to a `jvp`, taken along
a fixed random direction on every call.
A changed sparsity pattern will disagree, and trigger a new decode.

This sparsity decoding is primarily to support data-to-model residuals. 
A residual built on `embed_points` re-embeds its data as the mesh deforms, so a point can land in a different
element from one iteration to the next. 
While the colouring stays valid, as each
point draws on one element at a time, the sparsity pattern could change as a result.

### Different derivatives for embedding costs.

There are a range of ways to approximate the derivative of embedding costs.
Each method has a speed and accuracy trade off.
The exact derivative takes 15s for 100k points, but a Gauss-Newton approximation
can be used to approximate the result a quarter of the evaluation time.
A 'fixed' approximation is also available, take 1 s. However, the tradeoff between 
faster convergence due to better approximation accuracy and faster iteration is problem
dependant.

```python exec="true" source="above" session="fitting"
points = np.asarray(target_pts)

def residual(params):
    return mesh.embed_points(points, fit_params=params, return_residual=True,
                             derivative='gauss_newton')[1].flatten()

_, jac_fn = make_jac_for_mesh_func(mesh, residual)
print(jac_fn(params).shape)
```

### Function reuse.

JAX is jit compiled, which means that some startup cost is paid each time a script is run.
While this is mitigated with caching, recompiling functions should still be avoided.
Functions with data-dependent cost functions can have these dependencies passed through via 
keyword arguments.


```python
fun, jac_fn = make_jac_for_mesh_func(mesh, residual)

result = least_squares(fun, p_start, jac=jac_fn,
                       kwargs={'weights': visibility[frame]})
```


### Several blocks of parameters

The parameters need not be one vector.  A statistical shape model fits a mesh's
parameters as a mean, an offset and a weighting of its modes; a fit can span
several meshes, or carry a pose beside the shape.  Pass the parameters as a
pytree, and `initial_mesh` as the same tree with a mesh at each leaf to colour
and `None` at each leaf small enough to take one `jvp` per entry:

```python exec="true" source="above" session="fitting"
from jax.flatten_util import ravel_pytree

mean = jnp.asarray(mesh.optimisable_param_array)
modes = jnp.asarray(np.random.default_rng(0).normal(scale=0.01, size=(mean.size, 5)))

def shape_residual(params):
    offset, weights = params
    return cost(mean + offset + modes @ weights)

start = (jnp.zeros_like(mean), jnp.zeros(5))
fun, jac_fn = make_jac_for_mesh_func((mesh, None), shape_residual, init_estimate=start)
x0, unravel = ravel_pytree(start)
print(jac_fn(x0).shape)        # (n_residuals, n_parameters + 5)
```

A solver works on one flat vector, so the residual and Jacobian take the
parameters ravelled - `x0` above - and unravel them for the function;
`init_estimate` gives them the tree's structure, and `unravel(result.x)` reads
the solution back.  Each leaf is a block of columns in that ravelled order, and
each mesh settles its own colouring, separable or not.

A cohort fitted on one template - subjects or time frames - is a batch.  With
`batched=True` the function describes one item, the parameters and keyword
arguments carry a leading batch axis, and the Jacobian comes back block
diagonal. This minimises recomputation accross the batch.

```python exec="true" source="above" session="fitting"
def subject_residual(params, offset):
    return cost(params) + offset

cohort = jnp.stack([params, params])
offsets = jnp.stack([jnp.zeros(1), jnp.ones(1)])
fun, jac_fn = make_jac_for_mesh_func(mesh, subject_residual, batched=True, init_estimate=cohort)
print(fun(cohort.ravel(), offset=offsets).shape, jac_fn(cohort.ravel(), offset=offsets).shape)
```

A leaf whose parameters are not a mesh's own, e.g a PCA-derived dimensionality reduction, takes its colouring as an integer array, one
colour per parameter.  Two parameters may share a colour if no residual entry
ever reaches both. 

### Several blocks of rows

A fit's residual is usually several terms side by side: a data term, an
embedding term, and a smoothness prior. These terms don't have the same behaviour. 
One couples a mesh's field components and another does not; one's pattern moves as
data changes element and another's is fixed. 

Return the terms as a pytree and each leaf becomes a block of rows, individually differentiated.
This means that term that couples the components does not force the coupled colouring on the rest, 
and a moving pattern does not unsettle a fixed one.

```python exec="true" source="above" session="fitting"
def terms(params):
    offsets = mesh.evaluate_embeddings_ele_xi_pair(elements, xis, fit_params=params) - target_pts
    return {'along': offsets.sum(-1), 'offsets': offsets.ravel()}

fun, jac_fn = make_jac_for_mesh_func(mesh, terms)
print(fun(params).shape, jac_fn(params).shape)
```


### Fits too large to hold a Jacobian

`point_cloud_fit` and `jacobian` both build the Jacobian as a matrix, with a
sparsity colouring to keep it affordable. That stops working on two kinds of
problem: one where the matrix itself is too big (a residual of ~1e5 entries in
~1e4 parameters costs gigabytes), and one where the blocks that matter are
dense, so the colouring cannot compress the parameters.

`matrix_free_jacobian` hands SciPy a `LinearOperator` over JAX's `jvp`/`vjp`
instead. Nothing larger than a residual vector is ever allocated, and
`tr_solver='lsmr'` — the one SciPy trust-region solver that accepts an
operator — solves each subproblem from matrix-vector products alone.

```python
from HOMER import matrix_free_jacobian
from scipy.optimize import least_squares

def cost(params):
    D = W @ params.reshape(n_dof, 6)      # a field evaluated at the samples
    return jnp.ravel(render(D) - observed)

fwd, jac, scale = matrix_free_jacobian(cost, p_start)

result = least_squares(fwd, p_start / scale, jac=jac, tr_solver='lsmr',
                       tr_options=dict(maxiter=50))
params = result.x * scale
```

The `scale` is the point of the divide-and-multiply. It holds the reciprocal
column norms of the Jacobian, estimated at `p_start` with a handful of random
probes (`||J_j||^2 = E[(J^T z)_j^2]`, so one `vjp` prices every column at
once), and the returned operator has that scaling folded in — the same
equilibration `column_equilibrated_lstsq` applies to an assembled matrix, on a
matrix you never assemble.

!!! warning "The scaling is not optional"
    A Hermite basis carries derivative dofs whose columns are orders of
    magnitude shorter than the value dofs'. On the raw operator lsmr never
    solves the trust-region subproblem well enough to take a Newton-sized step,
    and the fit stalls. SciPy's own `x_scale='jac'` cannot stand in for it:
    that squares the Jacobian elementwise, so it needs a real matrix.

Pass `precondition=False` to see what the scaling buys — a `scale` of ones and
the bare operator.

---

## Fixing parameters during optimisation

`MeshNode.fix_parameter()` excludes specific degrees of freedom from
optimisation.  This is useful for anchoring corners or enforcing symmetry:

```python exec="true" source="above" session="fitting"
# Fix the full location of node at index 0
mesh.nodes[0].fix_parameter('loc')

# Fix only the x-component of the u-derivative on node 1
mesh.nodes[1].fix_parameter('du', inds=[0])

# Fix the location and set it to a specific value
mesh.nodes[2].fix_parameter('loc', values=np.array([0., 0., 1.]))

# Regenerate after fixing
mesh.generate_mesh()
```

To remove all fixed parameters:

```python exec="true" source="above" session="fitting"
mesh.unfix_mesh()
```

This parameter fixing is achieved by representing a scatter from the optimisable 
subset of the parameters to the true parameter array of the mesh.
A similar strategy can be used to represent nodes with shared values, or with dependencies 
on other functions or parameters.

Both fitting pathways read that same subset: the nonlinear one optimises
`optimisable_param_array` directly, and `linear_fit` solves for the columns it
selects.

### A constrained fit

Nothing else changes: pin what must not move, regenerate, and hand the same
optimiser the shorter parameter vector.  Here the patch of the nonlinear fit
above is refitted with one corner nailed down.

```python exec="true" source="above" session="fitting"
pinned = basic_surface(basis=H3**2)

# pin the corner somewhere the fit would never have put it, so the constraint
# is visible rather than merely asserted
anchor = pinned.nodes[0].loc + np.array([0.4, 0., -0.3])
pinned.nodes[0].fix_parameter('loc', values=anchor)
pinned.generate_mesh()

fitting_fn, jac_fn = point_cloud_fit(pinned, target_cloud, sob_weight=0.0,
                                     compile=True)
result = least_squares(fitting_fn, np.asarray(pinned.optimisable_param_array),
                       jac=jac_fn, max_nfev=60)
pinned.update_from_params(result.x)

print(f"free parameters: {len(fit_mesh.optimisable_param_array)}"
      f" -> {len(pinned.optimisable_param_array)}")
print("anchor held exactly:", np.array_equal(pinned.nodes[0].loc, anchor))
```

The free fit is on the left and the constrained one on the right.  The pinned
corner is pulled well clear of the cloud and stays exactly there, while the
rest of the patch does the best it can around it — the constrained minimiser,
not a free fit with the constraint stamped back on afterwards.

```python exec="true" source="above" session="fitting"
s = pv.Plotter(shape=(1, 2))
s.subplot(0, 0); fit_mesh.plot(s); with_cloud(s)
s.subplot(0, 1); pinned.plot(s, node_colour='g'); with_cloud(s)
s.link_views()
s.show()
```
