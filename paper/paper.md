---
title: '_HOMER_: High-Order MEsh Representations'
tags:
  - Python
  - Biomedical Engineering
  - modelling
  - optimisation
  - JAX
  - automatic differentiation
  - finite element
  - high-order meshes
  - mesh fitting
authors:
  - name: Robin Laven
    orcid: 0009-0000-3312-4841
    affiliation: 1

  - name: George E. Harpur
    affiliation: 1
  - name: Matthew French
    affiliation: 1
  - name: Gonzalo Maso Talou
    affiliation: 1
  - name: Thiranja Prasad Babarenda Gamage
    affiliation: 1
  - name: Poul M.F. Nielsen
    affiliation: "1, 2"
  - name: Martyn P. Nash
    affiliation: "1, 2"
affiliations:
  - name: Auckland Bioengineering Institute, University of Auckland, New Zealand
    index: 1
  - name: The Department of Engineering Science and Biomedical Engineering, University of Auckland, New Zealand
    index: 2
date: 14 September 2026
bibliography: paper.bib
---

# Summary
Mathematical models of physical objects are typically parameterised using dimensional observations as a first step in enabling subject-specific predictions. For biological objects (e.g. organs), high-order piecewise-polynomial meshes provide smooth surface descriptions while using fewer parameters than required for similar accuracy using linear elements (e.g. hexahedra, tetrahedra or triangles). Fitting these meshes requires a numerical optimisation procedure with potentially millions of datapoints and hundreds of thousands of parameters. The _HOMER_ (High-Order MEsh Representations) package provides efficient evaluation of objective functions and derivatives needed for this fitting process.

# Statement of need
_HOMER_ is a Python library for representing, fitting, and analysing high-order piecewise-polynomial meshes. Mesh fitting requires the Jacobian, a matrix that quantifies how each term of the fitting function varies with each mesh parameter. In the absence of auto-differentiation, hand-calculating a Jacobian is an intensive bookkeeping exercise prone to errors that typically result in slowed or stalled optimisation convergence.
_JAX_ [@jax2018github], an XLA-based framework for array manipulation with auto-differentiation, automates this bookkeeping. However, _JAX_ provides general building blocks, with no implementations of piecewise polynomials, and computes dense Jacobians. While libraries in the _JAX_ ecosystem support the sparse Jacobians that arise during mesh fitting, the sparsity patterns must be supplied, detected, or evaluated parameter by parameter. _HOMER_ represents meshes as _JAX_-compatible functions with Jacobian sparsity patterns derived from mesh connectivity. With little extra code, users of _HOMER_ can write arbitrary mesh-based fitting functions, that can take advantage of the fast Jacobian evaluation, even for functions with variable sparsity patterns.
_HOMER_ is intended for researchers in biomedical science and engineering to work with high-order meshes without having to dedicate substantial development effort to implement mesh representation or optimisation, despite whether or not they have previously used _JAX_.

# State of the field
The functionality of _HOMER_ overlaps with that of three classes of existing tools: those that represent and fit high-order meshes; differentiable finite element solvers; and sparsity-aware auto-differentiation libraries. While these tools address different parts of the overall problem, to our knowledge, none combine high-order mesh fitting with _JAX_ auto-differentiation.
Parameterising measurements using meshes is a common task in computer science, medical imaging, and biomedical engineering. Established approaches using linear meshes include algorithms such as marching cubes and meshing tools such as _Gmsh_ [@geuzaine2009gmsh]. Libraries such as _OpenCMISS_ [@bradley2011opencmiss] and _Zinc_ [@OpenCMISSZinc] can fit and visualise high-order meshes. While _Zinc_’s mesh operators are differentiable, this has not been built within an auto-differentiable framework, so any third-party components of a _Zinc_ fitting function require independent evaluation of derivatives. To address this, _HOMER_ was built within the _JAX_ framework to enable fully automated evaluation of derivatives of generic fitting functions.
A second class of similar tools are differentiable finite element method (FEM) solvers. Notable _JAX_-based FEM libraries include _tatva_ [@pundir2026tatva], _JAX-FEM_ [@xue2023jax], and _CARDIAX_ [@thomas2025cardiax], while _TensorMesh_ [@wen2026learning] uses _PyTorch_ [@paszke2019pytorch]. The APIs of these libraries are designed to simplify FEM problems; however, they limit the ability to define problems that involve steps outside of the FEM workflow, such as biomedical model calibration. This limitation notably applies to the least squares fit necessary for matching observed 3D geometries. _HOMER_ instead creates mesh operators as composable pure _JAX_ functions, letting the user combine _HOMER_ with existing libraries, e.g. _Optax_ and _Flax_, to solve a wider range of problems.

The third class of similar approaches is made up of sparsity-aware auto-differentiation tools. This tooling is a growing part of the _JAX_ ecosystem, with libraries such as _asdex_ [@hill2026asdex] and _sparseJac_ for detecting and exploiting sparsity patterns. While _asdex_ provides evaluation-free sparsity patterns, it is expensive to calculate for large problems, taking at least as long as parameter-by-parameter evaluation. Instead, _HOMER_ builds on a colouring-based sparse Jacobian evaluation strategy (also used by _sparseJac_), exploiting the mesh connectivity to quickly identify the sparsity pattern of the fitting function.

# Software Design
_HOMER_'s fundamental goal is to represent high-order piecewise-polynomial meshes as part of auto-differentiable fitting functions. To enable this, _HOMER_ is built on _JAX_, as it provides auto-differentiation and XLA compilation, and support for sparse matrices. Meshes are compiled to pure _JAX_ functions of the mesh parameter array. As a result, there is a one-off compile cost the first time that a fitting function or library component is executed, and users must write fitting functions using the functional style and primitives of _JAX_, which has a learning curve for those new to _JAX_.
_HOMER_ builds these functions from four interacting classes, each of which represents different mesh properties.

| Class | Role |
|:----------|:------------------------------|
| `Basis` | How a field varies within an element, as a function of element coordinates ξ |
| `MeshNode` | Field values and spatial derivatives at each node |
| `MeshElement` | Groups nodes and maps node parameters to each element's basis coefficients |
| `MeshField` | Collects elements and holds the connectivity, from which the Jacobian sparsity pattern is derived |

: The classes that make up a _HOMER_ mesh. []{label="tab:classes"}

Each Basis gives the weights by which nodal values combine to give field values. New Basis definitions can be added to _HOMER_ by adding the description to an instance of the Basis class. _HOMER_ supports one further abstraction: generalised linear maps. These maps allow the parameters used by a MeshElement to be a general linear combination of the field values and spatial derivatives of any MeshNode. This mapping allows _HOMER_ to support non-uniform mesh refinement and non-lattice mesh topologies.

# Research Impact
Although _HOMER_ was originally written to support skin surface deformation analysis during PhD research of the first author, the flexible nature of _HOMER_'s representations has allowed it to be used for further projects. _HOMER_’s geometric fitting and optimisation routines are used by the _mobstr3D_ [@harpur2026mobstr3d] package to analyse data from displacement encoding with stimulated echoes (DENSE) cardiac magnetic resonance imaging. We are presently using _HOMER_, in conjunction with a range of multi-view stereo tools, to investigate the mechanical behaviour of soft tissues, including brain, lung, heart, gut, and breast.

# AI usage disclosure
AI tools have been used to assist in the documentation, testing, and refactoring of _HOMER_. Generative models were also used to optimise some functions, such as _mesh.embed_points()_, and suggested some implementation details, i.e. matrix free Jacobian approximation methods. Human-designed integration tests with known output properties are the foundation of the test suite.
The majority of LLM assistance was provided by _Claude Opus 5.1_ via the scientific plan. All documentation generated was manually reviewed and updated. While much of the testing infrastructure has been generated with AI tools, a subset of tests are human-curated integration tests that verify that _HOMER_ is achieving its design goals. AI was also used to review and critique this manuscript.

# References




