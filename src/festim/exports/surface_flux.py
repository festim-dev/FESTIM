from mpi4py import MPI

import numpy as np
import numpy.typing as npt
import ufl
from dolfinx import fem
from scifem import assemble_scalar

from festim.exports.surface_quantity import SurfaceQuantity
from festim.helpers import restrict
from festim.mesh import CoordinateSystem
from festim.species import Species
from festim.subdomain.surface_subdomain import SurfaceSubdomain
from festim.subdomain.volume_subdomain import VolumeSubdomain

SURFACE_FLUX_METHODS = ("gradient", "consistent")


class SurfaceFlux(SurfaceQuantity):
    """Computes the flux of a field on a given surface.

    Two methods are available, chosen with ``method``:

    - ``"gradient"`` (default): integrates ``-D grad(c) . n + c v . n`` over the
      surface, so a drift term acting on the field -- advection, Soret,
      electromigration -- contributes. With P1 elements the gradient is constant in
      each cell, so this is the average flux over the cells along the surface rather
      than the flux through it. It counts the particles accumulating in, and added or
      removed by sources and sinks in, the layer of cells along the surface as if they
      had crossed it. In 2D and 3D it also picks up the jumps of the discrete gradient
      between cells. The difference is first order in the mesh size, but it scales
      with the storage, sources and tangential flow next to the surface, not with the
      flux itself: small or transient fluxes (e.g. permeation to a coolant) can be
      wrong by orders of magnitude, and a particle balance built from these fluxes
      does not close.
    - ``"consistent"``: the flux that the discrete equations balance at the nodes of
      the surface (the consistent, or variational, boundary flux):

      - on a surface with a strongly imposed ``FixedConcentrationBC`` (or
        ``SievertsBC``, ``HenrysBC``) for ``field``: ``-F(u; w)``, where ``F`` is
        the residual of the problem and ``w`` the sum of the hat functions of the
        surface's nodes. This is what the boundary condition removes (or supplies,
        if negative) to hold those nodes at their value. A node shared by several
        such surfaces is split equally between them;
      - on any other surface: the boundary terms of the residual on this surface,
        i.e. the flux imposed by a ``ParticleFluxBC`` or ``SurfaceReactionBC``,
        the numerical flux of a weakly imposed ``FixedConcentrationBC``, and zero
        on a surface without boundary condition.

      The consistent fluxes of all surfaces add up exactly to the rate of change of
      the inventory plus the volume sinks, to solver tolerance, and they converge
      faster than the gradient flux. They cost one scalar assembly per export and no
      extra solve. Available for exterior surfaces of
      ``HydrogenTransportProblem``, ``HydrogenTransportProblemDiscontinuous`` and
      ``HydrogenTransportProblemDiscontinuousChangeVar`` in Cartesian coordinates,
      without drift terms acting on ``field``.

    In both cases the flux is positive when leaving the domain.

    Args:
        field: species for which the surface flux is computed
        surface: surface subdomain. See `festim.SurfaceQuantity` for the codimensional
            cases -- a manifold, or the boundary of one.
        filename: name of the file to which the surface flux is exported
        method: ``"gradient"`` or ``"consistent"``, see above

    Attributes:
        drift_velocity: the summed velocity of the drift terms acting on ``field`` in
            the subdomain this surface bounds, set by the problem during
            ``initialise()``. ``None`` when there is none
        method: ``"gradient"`` or ``"consistent"``
        see `festim.SurfaceQuantity` for the rest

    Examples:
        .. testsetup:: SurfaceFlux

            from festim import Species, SurfaceSubdomain, SurfaceFlux

            H = Species("H")
            my_surface = SurfaceSubdomain(id=1)

        .. testcode:: SurfaceFlux

            SurfaceFlux(field=H, surface=my_surface, method="consistent")
    """

    field: Species
    surface: SurfaceSubdomain | VolumeSubdomain
    filename: str
    coordinate_system: CoordinateSystem

    title: str
    value: float
    data: list[float]
    drift_velocity = None

    @property
    def title(self):
        return f"{self.field.name} flux surface {self.surface.id}"

    def __init__(
        self,
        field: Species,
        surface: SurfaceSubdomain | VolumeSubdomain,
        filename: str | None = None,
        method: str = "gradient",
    ) -> None:
        super().__init__(field=field, surface=surface, filename=filename)
        self.method = method
        # set by the problem in initialise() when method == "consistent"
        self._consistent_form = None
        self._consistent_weight = None
        self._consistent_ready = False

    @property
    def method(self):
        return self._method

    @method.setter
    def method(self, value):
        if value not in SURFACE_FLUX_METHODS:
            raise ValueError(
                f"method should be one of {SURFACE_FLUX_METHODS}, not {value!r}"
            )
        self._method = value

    def set_consistent_form(
        self, form: fem.Form | None, weight: fem.Function | None = None
    ):
        """Sets the compiled form of the consistent flux.

        Called by the problem in ``initialise()``.

        Args:
            form: the compiled form whose value is the flux, or ``None`` if the flux
                is zero by construction (a surface without boundary terms)
            weight: the function the residual is tested with, kept here so that it
                lives as long as the form
        """
        self._consistent_form = form
        self._consistent_weight = weight
        self._consistent_ready = True

    def compute(
        self,
        u: fem.Function | ufl.indexed.Indexed,
        ds: ufl.Measure,
        entity_maps=None,
        restriction: str | None = None,
        subdomain_id: int | None = None,
    ):
        """Computes the value of the flux at the surface.

        Args:
            u: field for which the flux is computed
            ds: surface measure of the model
            entity_maps: entity maps relating parent mesh and submesh
            restriction: which side of an interior facet to evaluate the flux on, when
                ``ds`` is an interior facet measure. The whole integrand is restricted,
                so the normal is the one pointing out of that side and the sign
                convention matches an exterior surface.
            subdomain_id: the id to index ``ds`` with, when it is not the surface's own.
                One side of a manifold adjacent to more than two volume subdomains is
                integrated under an id of its own

        Note:
            With ``method="consistent"`` the arguments are not used: the form was
            built by the problem in ``initialise()``.
        """
        if self.method == "consistent":
            self.value = self._compute_consistent()
            self.data.append(self.value)
            return

        # obtain mesh normal from integration domain
        mesh = ds.ufl_domain()
        n = ufl.FacetNormal(mesh)

        weight = self.coordinate_system.integration_weight(mesh)

        integrand = -self.D * ufl.dot(ufl.grad(u), n)
        if subdomain_id is None:
            subdomain_id = self.surface.id

        if self.drift_velocity is not None:
            integrand += u * ufl.dot(self.drift_velocity, n)

        # the weight carries the metric of the coordinate system, so it multiplies the
        # whole flux density, drift included
        integrand *= weight

        self.value = assemble_scalar(
            fem.form(
                restrict(integrand, restriction) * ds(subdomain_id),
                entity_maps=entity_maps,
            )
        )
        self.data.append(self.value)

    def _compute_consistent(self) -> float:
        if not self._consistent_ready:
            raise RuntimeError(
                f"the consistent flux of {self.title} has not been set up. It is "
                "built by the problem in initialise()"
            )
        if self._consistent_form is None:
            return 0.0
        comm = self._consistent_form.mesh.comm
        return comm.allreduce(fem.assemble_scalar(self._consistent_form), op=MPI.SUM)


def consistent_flux_form(
    residual: ufl.Form,
    function_space: fem.FunctionSpace,
    species_space: fem.FunctionSpace,
    surface_id: int,
    surface_facets: npt.NDArray[np.int32],
    dirichlet_facets: list[npt.NDArray[np.int32]] | None,
    entity_maps=None,
) -> tuple[fem.Form | None, fem.Function]:
    """Builds the form of the consistent flux through a surface.

    See :class:`festim.SurfaceFlux` for what it computes.

    Args:
        residual: the residual ``F(u; v)`` the solver drives to zero, with a single
            test function ``v`` on ``function_space``
        function_space: the (mixed) function space of the unknowns of ``residual``
        species_space: the subspace of ``function_space`` of the species whose flux is
            computed
        surface_id: the id of the surface in the facet tags used by ``residual``
        surface_facets: the facets of the surface, on the mesh of ``function_space``
        dirichlet_facets: if the species has a strongly imposed Dirichlet condition on
            the surface, the facets of every surface on which it has one (the surface
            included), so that the nodes they share are split between them. ``None``
            otherwise
        entity_maps: entity maps relating the meshes of the coefficients of
            ``residual``

    Returns:
        the compiled form, or ``None`` if the flux is zero by construction, and the
        function the residual is tested with
    """
    (v,) = residual.arguments()
    w = fem.Function(function_space)
    fdim = function_space.mesh.topology.dim - 1

    if dirichlet_facets is not None:
        # -F(u; w), w = the hat functions of the surface's nodes: what the solver
        # needs to hold those nodes at their value. The equation of a node shared by
        # several Dirichlet surfaces is split equally between them, so that the
        # fluxes of all surfaces add up to the balance of the whole domain
        count = np.zeros_like(w.x.array)
        for facets in dirichlet_facets:
            count[fem.locate_dofs_topological(species_space, fdim, facets)] += 1.0
        dofs = fem.locate_dofs_topological(species_space, fdim, surface_facets)
        w.x.array[dofs] = 1.0 / count[dofs]
        w.x.scatter_forward()
        form = -ufl.replace(residual, {v: w})
    else:
        # the boundary terms of the residual on the surface, tested with 1 on the
        # species: the imposed flux of a flux BC, the numerical flux of a weakly
        # imposed Dirichlet BC, nothing on a surface without BC
        boundary_terms = [
            integral
            for integral in residual.integrals()
            if integral.integral_type() == "exterior_facet"
            and integral.subdomain_id() == surface_id
        ]
        if not boundary_terms:
            return None, w
        _, species_dofs = species_space.collapse()
        if isinstance(species_dofs, list):  # dolfinx >= 0.11
            species_dofs = np.concatenate(species_dofs)
        w.x.array[species_dofs] = 1.0
        form = ufl.replace(ufl.Form(boundary_terms), {v: w})

    return fem.form(form, entity_maps=entity_maps), w
