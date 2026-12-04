=======================
Subdomains & Materials
=======================

Subdomains define different regions within the simulation domain, each assigned specific physical models or materials.

Subdomains are categorized as:
1. **Surface subdomains**: Regions on the outer boundaries of the simulation domain.
2. **Volume subdomains**: Regions inside the simulation domain.

Surface Subdomains
==================

Use the :class:`festim.SurfaceSubdomain` class to define surface subdomains.


.. testcode::

    from festim import SurfaceSubdomain

    my_surface = SurfaceSubdomain(id=1)

The `id` is a unique identifier for the surface subdomain. It corresponds to mesh tags assigned to the model or can be set during mesh creation using external tools.

.. note::

    If no mesh tags are provided, the surface subdomain ID defaults to 1 on all outer boundaries.

For 1D domains, use the :class:`festim.SurfaceSubdomain1D` class, which requires an additional `x` argument to specify the surface position.

.. testcode::

    from festim import SurfaceSubdomain1D

    my_1D_surface = SurfaceSubdomain1D(id=1, x=10)

When working with a :class:`festim.VolumeSubdomain1D` volume, its ``left`` and ``right`` surfaces can be obtained directly from the volume, without having to define them manually. Their ids are allocated automatically (above every id already declared in the model) when the model is initialised.

.. testcode::

    from festim import VolumeSubdomain1D, Material

    my_material = Material(D_0=1, E_D=1)
    my_1D_volume = VolumeSubdomain1D(id=1, material=my_material, borders=[0, 1])

    left_surface = my_1D_volume.left
    right_surface = my_1D_volume.right


Custom surface subdomains can be created by subclassing the :class:`festim.SurfaceSubdomain` class. In this case we can use a custom unit square mesh, and would like to have a defined surface on the top of the domain where y=1.

.. testcode::

    from dolfinx.mesh import create_unit_square
    from mpi4py import MPI
    from festim import SurfaceSubdomain

    my_mesh = create_unit_square(MPI.COMM_WORLD, 50, 50)

    class TopSurface(SurfaceSubdomain):
        
        # Surface subdomains need a method to locate the facets of the mesh
        def locate_boundary_facet_indices(self, mesh):
            surface_dim = mesh.topology.dim - 1 # dimension of the surface of the domain

            # locate the facets of the mesh where y = 1 
            indices = locate_entities(mesh, fdim, lambda x: np.isclose(x[1], 1)) 
            return indices

.. note::

    The different coordinates x, y, z are represented by x[0], x[1], x[2] in fenics, respectively.


Volume Subdomains
=================

Volume subdomains define distinct regions within the simulation domain and assign materials to these regions.

.. testcode::

    from festim import VolumeSubdomain, Material

    my_material = Material(D_0=1, E_D=1)
    my_volume = VolumeSubdomain(id=1, material=my_material)

For 1D domains, use the :class:`festim.VolumeSubdomain1D` class, which requires a `borders` argument to specify the domain boundaries where the material is applied.

.. testcode::

    from festim import VolumeSubdomain1D, Material

    my_material = Material(D_0=1, E_D=1)
    my_1D_volume = VolumeSubdomain1D(id=1, material=my_material, borders=[0, 1])

Codimensional (manifold) Subdomains
====================================

A volume subdomain can be a *manifold* embedded in the mesh: a line in a 2D mesh, or a
surface in a 3D mesh. Such a subdomain carries its own transport equation, with
diffusion and advection **along** the manifold, and is coupled to the bulk by a flux.
This is the way to model transport in a grain boundary, along a crack, or in a thin
surface layer you do not want to resolve with cells.

Pass ``dim`` one less than the dimension of the mesh:

.. testcode::

    import numpy as np
    from festim import VolumeSubdomain, Material

    gamma = VolumeSubdomain(
        id=2,
        material=Material(D_0=1e-6, E_D=0.0),
        dim=1,  # a line inside a 2D mesh
        locator=lambda x: np.isclose(x[0], 0.0),
    )

A manifold subdomain is tagged in the **facet** meshtags rather than the cell meshtags,
so its ``id`` must be unique among the surface subdomains as well. It can be used
directly wherever a surface is expected, for instance as the ``subdomain`` of a
:class:`festim.ParticleFluxBC` — there is no need to declare a separate
:class:`festim.SurfaceSubdomain` on the same facets.

A manifold may sit on the outer boundary of the domain, or *inside* it — a grain
boundary, or an interface layer with its own trapping — in which case it exchanges with
every volume subdomain it touches. That is one subdomain when the manifold is buried in
a single material, two when it separates a pair of them, and as many as there are grains
for a boundary network threading a polycrystal in which every grain is its own
subdomain.

Coupling to the bulk
--------------------

The exchange is written twice: once as a flux leaving the bulk, and once as a source
entering the manifold. Use ``species_dependent_value`` to let each half see both
concentrations, even though they live on different meshes::

    k = 0.1
    J = lambda c_bulk, c_man: k * (c_bulk - c_man)

    # the bulk loses J through gamma
    flux = F.ParticleFluxBC(
        subdomain=gamma,
        value=lambda c_man, c_bulk: -J(c_bulk, c_man),
        species=H_bulk,
        species_dependent_value={"c_bulk": H_bulk, "c_man": H_manifold},
    )

    # ... and the manifold gains it
    source = F.ParticleSource(
        volume=gamma,
        value=lambda c_man, c_bulk: J(c_bulk, c_man),
        species=H_manifold,
        species_dependent_value={"c_bulk": H_bulk, "c_man": H_manifold},
    )

.. warning::

    **Mind the units.** A :class:`festim.ParticleFluxBC` value is a *flux* (H/m²/s for a
    3D bulk) whereas a :class:`festim.ParticleSource` value is a *volumetric rate*
    (H/m³/s). Writing the same expression on both sides is therefore not generally
    dimensionally consistent, and the manifold-side source usually needs a conversion
    factor.

    FESTIM does not impose a unit convention on a manifold species: depending on what
    you are modelling it may be a volumetric concentration H/m³ (a layer of thickness
    :math:`\lambda`, in which case the source is :math:`J/\lambda`), an areal density
    H/m² (an adsorbed layer, source :math:`J`), or a line density H/m (a grain
    boundary). Keeping the problem dimensionally consistent is up to you.

Manifolds between several subdomains
------------------------------------

When a manifold separates volume subdomains, declare **one exchange per side** — one
:class:`festim.ParticleFluxBC` and one :class:`festim.ParticleSource` each. Both name
the same manifold as their subdomain; FESTIM works out which side each belongs to from
the bulk species it reads, so nothing else has to be specified::

    for bulk_species, k in ((H_left, k_left), (H_right, k_right)):
        J = lambda c_man, c_bulk: k * (c_bulk - c_man)
        bcs.append(F.ParticleFluxBC(
            subdomain=gamma, species=bulk_species,
            value=lambda c_man, c_bulk: -J(c_man, c_bulk),
            species_dependent_value={"c_bulk": bulk_species, "c_man": H_manifold}))
        sources.append(F.ParticleSource(
            volume=gamma, species=H_manifold, value=J,
            species_dependent_value={"c_bulk": bulk_species, "c_man": H_manifold}))

A single source may not read the bulk concentrations of *several* sides at once: an
interior manifold is integrated over interior facets, where each term has to be
restricted to one side. Split such a source, as above.

The same pattern scales past two subdomains, which is what a grain-boundary network in a
polycrystal needs: declare the whole network as **one** manifold subdomain — so that it
carries a single connected field and hydrogen crosses triple junctions with no junction
condition to write — give each grain its own :class:`festim.VolumeSubdomain` and species,
and loop the two objects above over the grains::

    for grain_species, k in zip(grain_species_list, rates):
        ...  # one ParticleFluxBC and one ParticleSource per grain, as above

The exchange law is a property of the (manifold, grain) pair: it applies to every facet
of the network that grain touches. Rates may differ from one grain to the next, so a
boundary that blocks one grain while conducting into another is written by giving that
grain a small rate.

.. note::

    A pair of volume subdomains may be separated either by a
    :class:`festim.Interface` -- imposing a jump in concentration across a shared
    boundary -- or by a codim-1 subdomain carrying its own transport equation, but not
    both. FESTIM raises if an interface and a manifold cover the same facets.

Advection along a manifold
--------------------------

An :class:`festim.AdvectionTerm` on a manifold subdomain takes an ordinary ambient
velocity vector — 2 components in a 2D mesh, 3 in a 3D mesh. There is no need to
project it onto the manifold: the tangential gradient is orthogonal to the normal, so
:math:`v \cdot \nabla_\Gamma c` automatically ignores the normal component of
:math:`v`.

Boundary conditions on a manifold
---------------------------------

A manifold has a boundary of its own — the endpoints of a line in a 2D mesh, the rim of
a surface in a 3D mesh — and boundary conditions can be applied there. Declare it as a
:class:`festim.SurfaceSubdomain` with ``dim`` set to the mesh dimension minus **two**,
just as a manifold is a :class:`festim.VolumeSubdomain` with ``dim`` set to the mesh
dimension minus one:

.. code-block:: python

    # a 1D fluid running along a 2D pipe wall
    fluid = F.VolumeSubdomain(id=2, material=..., dim=1,
                              locator=lambda x: np.isclose(x[1], H))

    # the inlet: one end of that 1D domain
    inlet = F.SurfaceSubdomain(id=3, dim=0,
                               locator=lambda x: np.isclose(x[0], 0.0))

    ...
    boundary_conditions=[
        F.FixedConcentrationBC(subdomain=inlet, value=c_in, species=c_fluid),
    ]

The locator is evaluated on the manifold, not on the parent mesh, and must select a
point on its boundary — a locator matching only interior points raises rather than
silently doing nothing.

Such a surface carries no meshtag, so its ``id`` does not have to differ from a manifold
or interface id. Which manifold it bounds is taken from the ``species`` of the boundary
condition using it, so that species must live on exactly one manifold; the same surface
object can be reused on several manifolds, one species each.

Without a condition of this kind, the ends of a manifold carry the natural zero-flux
condition.

Reactions and trapping on a manifold
------------------------------------

A :class:`festim.Reaction` runs on a manifold like on any other volume subdomain: give
it ``volume=gamma`` and species that live on ``gamma``. Trapping is written as a
reaction against :class:`festim.ImplicitSpecies` empty sites:

.. code-block:: python

    trapped = F.Species("trapped", mobile=False, subdomains=[gamma])
    empty_sites = F.ImplicitSpecies(n=n_trap, others=[trapped])

    trapping = F.Reaction(
        reactant=[H_manifold, empty_sites], product=trapped,
        k_0=k_0, E_k=E_k, p_0=p_0, E_p=E_p, volume=gamma,
    )

Note that the trapped species is declared with its own ``subdomains``, and that
:class:`festim.Trap` is not a shortcut for this — it builds a species without one.

The density ``n`` of an implicit species consumed on a manifold is a coefficient of an
integral over that manifold, so FESTIM builds it there. Two consequences: give ``n`` as
a float or as a callable of ``x`` and ``t`` rather than as a ready-made
``dolfinx.fem.Function``, which cannot be moved; and declare one implicit species per
subdomain rather than sharing one between a reaction on a manifold and a reaction
elsewhere. Both are raised rather than silently mis-assembled.

Exports on a manifold
---------------------

Derived quantities can be asked for in three places once a manifold is in the mesh.

**Over the manifold**, for its own species — a volume quantity, with ``volume`` set to
the manifold. It is integrated over the manifold itself, so a
:class:`festim.TotalVolume` on a line in a 2D mesh is a line integral:

.. code-block:: python

    F.TotalVolume(field=c_gamma, volume=gamma)
    F.AverageVolume(field=c_gamma, volume=gamma)

**On the facets the manifold occupies**, for a *bulk* species — a surface quantity, with
the manifold passed where a surface subdomain normally goes. This is the exchange
between the bulk and the manifold:

.. code-block:: python

    F.SurfaceFlux(field=c_bulk, surface=gamma)
    F.TotalSurface(field=c_bulk, surface=gamma)

On an interior manifold, which side the quantity is read on follows from ``field``,
exactly as it does for the flux boundary conditions above — declare one export per side,
each naming that side's species. The sign convention is the ordinary one: a positive
flux leaves the subdomain the species lives on, so an exchange from the left bulk to the
right one through the manifold reads positive on the left and negative on the right.

Asking for a manifold's *own* species on its own facets raises: it has no flux across
the manifold, and the quantity meant is the volume one above.

**On the boundary of the manifold** — a surface quantity whose ``surface`` is the
codim-2 :class:`festim.SurfaceSubdomain` described in the previous section. This is what
gives the outlet flux of the pipe example:

.. code-block:: python

    outlet = F.SurfaceSubdomain(id=4, dim=0,
                                locator=lambda x: np.isclose(x[0], L))
    ...
    exports=[F.SurfaceFlux(field=c_fluid, surface=outlet)]

.. note::

    :class:`festim.SurfaceFlux` computes the total flux, including diffusion and
    any drift acting on the species, such as :class:`festim.AdvectionTerm`.

Coordinate systems
------------------

Codimensional coupling supports the same coordinate systems as
:class:`festim.HydrogenTransportProblemDiscontinuous`:

* Cartesian: points in 1D, lines in 2D, and surfaces in 3D.
* Cylindrical: points in a 1D radial mesh or lines in a 2D axisymmetric
  :math:`(r,z)` mesh. The first coordinate is the radius.
* Spherical: points in a 1D radial mesh, representing concentric spherical surfaces.

Set ``coordinate_system`` on the mesh as usual. For a radial model, declare a
surface carrying its own concentration with ``dim=0``:

.. code-block:: python

    mesh = F.Mesh1D(np.linspace(1.0, 2.0, 101), coordinate_system="spherical")
    bulk = F.VolumeSubdomain1D(id=1, borders=[1.0, 2.0], material=material)
    gamma = F.VolumeSubdomain(
        id=2, dim=0, material=material,
        locator=lambda x: np.isclose(x[0], 2.0),
    )

A point subdomain has one concentration degree of freedom per point. It supports
transient storage, sources, reactions and exchange with the adjacent bulk, but has
no tangential diffusion or drift and no boundary of its own. A line in an
axisymmetric mesh supports tangential transport, including the radial metric.

Exchange laws remain flux densities: use the same equal-and-opposite
``ParticleFluxBC`` and ``ParticleSource`` pair as above, without multiplying either
value by an area. The radial metric cancels against the rescaled test function in
these terms, just as it does in the storage and local source terms.

Integral exports in the discontinuous problem include the physical measure:
:math:`2\pi r` in cylindrical coordinates and :math:`4\pi r^2` in spherical
coordinates. These factors apply to both totals and the numerator and denominator
of averages, on bulk subdomains, manifolds and their boundaries. Cylindrical 1D
totals are per unit axial length; full angular coverage is assumed. For example,
``TotalVolume(field=c_gamma, volume=gamma)`` on the spherical point at radius
:math:`R` reports :math:`4\pi R^2 c_\Gamma`.

As in the standard radial formulation, the rescaled gradient terms contain
``1/r`` or ``1/r**2``. An isolated manifold at ``r=0`` has zero physical measure
and cannot represent a finite-area exchange surface.

Limitations
-----------

* Only codimension 1 is supported (``dim`` must be the mesh dimension minus one). A
  codimension-2 subdomain carrying its own equation is not supported: a bulk field has
  no well-defined trace on a line in 3D or a point in 2D, so the exchange with it would
  not be well posed.
* A manifold must lie wholly inside the mesh or wholly on its boundary, and a manifold
  on the boundary of the mesh is adjacent to a single volume subdomain.
* Boundary conditions on the boundary of a manifold are limited to
  :class:`festim.FixedConcentrationBC` and :class:`festim.OutflowBC`.
* Exports on and around a manifold are limited to the integral-based derived quantities
  (:class:`festim.SurfaceFlux`, :class:`festim.TotalSurface`,
  :class:`festim.AverageSurface`, :class:`festim.TotalVolume`,
  :class:`festim.AverageVolume`) and :class:`festim.VTXSpeciesExport`. The minimum and
  maximum quantities and :class:`festim.CustomQuantity` are not available in
  :class:`festim.HydrogenTransportProblemDiscontinuous` at all, manifold or not.

Materials
=========

Materials play a key role in hydrogen transport simulations, defining diffusivity, solubility, and thermal properties such as thermal conductivity and heat capacity.

To define a material, use the :class:`festim.Material` class:

.. testcode::

    from festim import Material

    mat = Material(D_0=2, E_D=0.1)

To use the Arrhenius law, provide:

* :code:`D_0`: The scalar or tensor diffusivity pre-exponential factor (m²/s).
* :code:`E_D`: The scalar diffusivity activation energy (eV).

Diffusivity is automatically computed using these parameters based on the Arrhenius law.
Alternatively, supply the complete coefficient as ``D`` without ``D_0``; no
Arrhenius factor is applied in that case.

.. _anisotropic_diffusion:

Anisotropic diffusion
---------------------

Use a tensor diffusion coefficient when transport is faster in some directions
than others. The diffusive flux is :math:`\mathbf{J}=-\mathbf{D}\nabla c`,
where multiplication by :math:`\mathbf{D}` is a matrix-vector product. The flux
need not be parallel to the concentration gradient.

Tensor inputs and temperature dependence
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:class:`~festim.material.Material` accepts a square NumPy array, nested list or nested
tuple as ``D_0``. Use shape ``(2, 2)`` for a two-dimensional mesh and ``(3, 3)``
for a three-dimensional mesh. Components are expressed in the mesh coordinate
system, and each entry has units of m²/s. Supply a symmetric positive-definite
tensor for ordinary diffusion; FESTIM does not check its eigenvalues.

.. testcode:: anisotropic_material

    import numpy as np
    import festim as F

    # Principal directions aligned with x and y.
    D_principal = np.diag([5e-7, 5e-8])
    aligned = F.Material(D_0=D_principal, E_D=0.2)

    # Rotate the fast direction 30 degrees from x towards y.
    angle = np.deg2rad(30.0)
    R = np.array([[np.cos(angle), -np.sin(angle)],
                  [np.sin(angle),  np.cos(angle)]])
    D_0 = R @ D_principal @ R.T
    rotated = F.Material(D_0=D_0, E_D=0.2)

``E_D`` remains a scalar activation energy in eV. A single Arrhenius factor
scales every component:

.. math::

    \mathbf{D}(T) = \mathbf{D}_0 \exp\left(-\frac{E_D}{k_B T}\right).

Thus ``E_D=0.0`` makes the tensor independent of temperature. The temperature
is in K. Direction-dependent activation energies are not part of the built-in
Arrhenius model. A tensor proportional to the identity represents isotropic
diffusion.

Supplying the complete coefficient
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``D`` accepts a numeric square array-like tensor, a ``dolfinx.fem.Constant``
or a ``dolfinx.fem.Function``. The FEniCS objects may be scalar or tensor valued;
numeric arrays are converted to constants. Direct UFL expressions and arrays
containing symbolic entries are not supported. No additional Arrhenius factor
is applied to ``D``. Do not set ``D_0`` together with ``D``. For a plain scalar
constant use ``D_0=value, E_D=0.0``.

.. testcode:: anisotropic_material

    constant_tensor = F.Material(D=[[5e-7, 0.0], [0.0, 5e-8]])

A NumPy array evaluated at a temperature is fixed at that value. When supplying
a FEniCS coefficient, build it on the mesh where it will be used and update its
values yourself if the diffusivity changes.

Species and multiple materials
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For species-dependent Arrhenius properties, supply both ``D_0`` and ``E_D`` as
dictionaries. Keys may be species objects or species names and must match in
both dictionaries, including their insertion order. Each ``D_0`` entry can be
a tensor, while each ``E_D`` entry is a scalar:

.. testcode:: anisotropic_material

    material = F.Material(
        D_0={"H": D_0, "D": 0.8 * D_0},
        E_D={"H": 0.2, "D": 0.22},
    )

``D`` is a single coefficient shared by the species using that material;
species dictionaries are supported through ``D_0`` and ``E_D``.

In :class:`~festim.hydrogen_transport_problem.HydrogenTransportProblem`, directly supplying ``D`` is limited
to one volume subdomain. For multiple tensor materials use ``D_0`` and ``E_D``.
Scalar and tensor-valued materials can be used together in the same problem;
a scalar prefactor is treated as ``D_scalar * np.eye(dim)`` when a tensor
representation is needed.

The Nitsche :class:`~festim.subdomain.Interface` formulation supports tensor
coefficients. Its consistency terms use the tensor flux and its penalty scales
with the normal diffusivity on each side of the interface.

Boundary conditions and exported fluxes
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

An unspecified boundary has zero normal total flux. With diffusion alone this
means :math:`(\mathbf{D}\nabla c)\cdot\mathbf{n}=0`. For a rotated tensor it
does not generally mean :math:`\partial c/\partial n=0`, or
:math:`\nabla c=0`. For example, fixed concentrations on the left and right of
a square with insulated top and bottom need not yield a profile depending
only on :math:`x`.

:class:`~festim.exports.SurfaceFlux` integrates
:math:`-(\mathbf{D}\nabla c)\cdot\mathbf{n}` over the selected surface, with
positive values leaving the domain. When drift is present its contribution is
included too. To build the diffusive integrand for a custom surface quantity,
use ``-ufl.dot(D * ufl.grad(c), n)``.

Weak Dirichlet conditions (``enforce_weakly=True``) use the tensor flux in
Nitsche's method and scale the penalty by the normal diffusivity
:math:`\mathbf{n}\cdot\mathbf{D}\mathbf{n}`. ``penalty`` is dimensionless.
``SurfaceFlux`` reports the gradient-based physical flux; it does not add the
penalty correction of :meth:`~festim.boundary_conditions.DirichletBCBase.numerical_flux`.

Additional material properties
------------------------------

Additional parameters are required for specific simulations. When considering chemical potential conservation at material interfaces, hydrogen solubility must be specified using:

* :code:`name`: Name for the material.
* :code:`K_S_0`: The solubility pre-exponential factor (units depend on the solubility law: Sievert's or Henry's).
* :code:`E_K_S`: The solubility activation energy (eV).
* :code:`solubility_law`: The solubility law, either :code:`"sievert"` or :code:`"henry"` (see :doc:`Interfaces <interfaces>`).

For transient heat transfer simulations, thermal conductivity, heat capacity, and density must be defined:

* :code:`thermal_conductivity`: Thermal conductivity (W/m/K).
* :code:`heat_capacity`: Heat capacity (J/kg/K).
* :code:`density`: Density (kg/m³).


Temperature-dependent Parameters
---------------------------------

Thermal properties can be defined as functions of temperature. For example:

.. testcode::

    from festim import Material
    import ufl

    my_mat = Material(
        name="my_fancy_material",
        D_0=2e-7,
        E_D=0.2,
        thermal_conductivity=lambda T: 3 * T + 2 * ufl.exp(-20 * T),
        heat_capacity=lambda T: 4 * T + 8,
        density=lambda T: 7 * T + 5,
    )

Integration with HTM
---------------------

H-transport-materials (HTM) is a Python database of hydrogen transport properties. Using HTM helps prevent copy-paste errors and ensures consistency across simulations by using standardised property values.

HTM can be easily `integrated with FESTIM <https://festim-workshop.readthedocs.io/en/latest/content/material/material_htm.html>`_.

.. note::

    This example demonstrates HTM integration with FESTIM v1.4, but the same principle applies to other versions.
