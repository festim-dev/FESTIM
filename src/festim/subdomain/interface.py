import warnings
from enum import Enum
from typing import TYPE_CHECKING

from mpi4py import MPI

import basix
import dolfinx
import numpy as np
import ufl
from scifem.mesh import compute_interface_data

from festim.material import SolubilityLaw
from festim.subdomain.volume_subdomain import VolumeSubdomain

if TYPE_CHECKING:
    from festim.species import Species

from abc import ABC, abstractmethod


def compute_ordered_interior_facet_data(
    cell_tags: "dolfinx.mesh.MeshTags",
    facet_tags: "dolfinx.mesh.MeshTags",
    tag: int,
    subdomain_plus: VolumeSubdomain,
    subdomain_minus: VolumeSubdomain,
):
    """Integration data for an interior-facet (``dS``) integral, with the restrictions
    ordered so that ``"+"`` is always ``subdomain_plus``.

    DOLFINx's own ordering of the two cells of an interior facet is arbitrary, so
    without this any expression that treats the two sides differently -- a solubility
    jump, or a codimensional coupling with different exchange rates on either side --
    would silently get its sides swapped.

    Args:
        cell_tags: the cell meshtags of the parent mesh, marking every cell adjacent
            to the tagged facets with the id of the volume subdomain it belongs to
        facet_tags: the facet meshtags of the parent mesh
        tag: the value identifying the facets to integrate over
        subdomain_plus: the volume subdomain to place on the ``"+"`` restriction
        subdomain_minus: the volume subdomain to place on the ``"-"`` restriction

    Returns:
        ``(tag, integration_data)``, the pair accepted by ``ufl.Measure("dS",
        subdomain_data=...)``. ``integration_data`` is a flat array of
        ``(cell_plus, local_facet_plus, cell_minus, local_facet_minus)`` quadruples.

    Raises:
        ValueError: if a tagged facet does not separate the two subdomains
    """
    topology = cell_tags.topology
    topology.create_connectivity(topology.dim - 1, topology.dim)

    # scifem orders the two cells of a facet by their cell tag, lowest one on "+"
    integration_data = compute_interface_data(cell_tags, facet_tags.find(tag))
    if subdomain_plus.id > subdomain_minus.id:
        integration_data = integration_data[:, [2, 3, 0, 1]]

    # A wrong ordering is silent, so rather than trust the tags, check that the two
    # cells of every facet really do lie one in each subdomain. A bare assert would
    # vanish under ``python -O``.
    sides = cell_tags.values[integration_data[:, [0, 2]]]
    if not (sides == [subdomain_plus.id, subdomain_minus.id]).all():
        raise ValueError(
            f"facets tagged {tag} do not all separate volume subdomain "
            f"{subdomain_plus.id} from volume subdomain {subdomain_minus.id}; the "
            '"+"/"-" restrictions cannot be ordered consistently'
        )

    return (tag, integration_data.reshape(-1))


def compute_one_sided_interior_facet_data(
    cell_tags: "dolfinx.mesh.MeshTags",
    facets,
    subdomain: VolumeSubdomain,
):
    """Integration data for the facets of a manifold that touch ``subdomain``, ordered
    so that ``"+"`` is always ``subdomain``.

    :func:`compute_ordered_interior_facet_data` orders the two sides of facets that all
    separate the *same* pair of subdomains. That is not enough for a manifold adjacent
    to more than two volumes -- a grain-boundary network in a polycrystal where every
    grain is its own subdomain -- whose facets separate a different pair from one grain
    to the next. There, one integral per adjacent grain is used instead of one per
    manifold: this selects the facets that grain lies on and puts it on ``"+"``, so
    every coupling term is written against a single restriction.

    A facet between grains ``i`` and ``j`` is returned by both calls, once with ``i`` on
    ``"+"`` and once with ``j``, which is what lets each side carry its own exchange
    law. A facet with the same subdomain on both sides is returned unswapped.

    Args:
        cell_tags: the cell meshtags of the parent mesh
        facets: the facets of the manifold, as returned by ``MeshTags.find``
        subdomain: the volume subdomain to place on the ``"+"`` restriction

    Returns:
        a flat array of ``(cell_plus, local_facet_plus, cell_minus, local_facet_minus)``
        quadruples, the form accepted by ``ufl.Measure("dS", subdomain_data=...)``
    """
    topology = subdomain.parent_mesh.topology
    topology.create_connectivity(topology.dim - 1, topology.dim)

    data = dolfinx.fem.compute_integration_domains(
        dolfinx.fem.IntegralType.interior_facet, topology, facets
    ).reshape(-1, 4)

    # cell index -> volume subdomain id. MeshTags are not necessarily ordered by cell,
    # nor do they necessarily cover every cell, so indexing values directly would be
    # wrong for a mesh whose cells are not all tagged in order
    cell_map = topology.index_map(topology.dim)
    lookup = np.full(cell_map.size_local + cell_map.num_ghosts, -1, dtype=np.int32)
    lookup[cell_tags.indices] = cell_tags.values

    sides = lookup[data[:, [0, 2]]]
    on_plus, on_minus = sides[:, 0] == subdomain.id, sides[:, 1] == subdomain.id
    data = data[on_plus | on_minus]
    # only the facets that have subdomain on "-" alone need their sides swapped
    swap = on_minus[on_plus | on_minus] & ~on_plus[on_plus | on_minus]
    data[swap] = data[swap][:, [2, 3, 0, 1]]
    return data.reshape(-1)


class InterfaceMethod(Enum):
    """Methods for enforcing interface continuity in discontinuous problems.

    Attributes:
        nitsche: Nitsche's method - a stabilized discontinuous Galerkin approach
            that uses average gradients and penalty stabilization.
        penalty: Pure penalty method - enforces continuity through a penalty term
            scaled by the penalty_term parameter.
        lagrange_multiplier: the flux through the interface is an additional unknown
            (a Lagrange multiplier living on the interface facets) and the interface
            condition is imposed as a constraint. Exact up to the discretisation, with
            no parameter to choose.
    """

    nitsche = 10
    penalty = 20
    lagrange_multiplier = 30

    @classmethod
    def from_string(cls, s: str) -> "InterfaceMethod":
        """Convert string to InterfaceMethod enum.

        Args:
            s: String representation ('nitsche', 'penalty' or
                'lagrange_multiplier', also accepted as 'lagrange' or 'lm').

        Returns:
            InterfaceMethod: The corresponding enum value.

        Raises:
            ValueError: If the string does not name a method.
        """
        s = s.lower()
        if s == "nitsche":
            return cls.nitsche
        elif s == "penalty":
            return cls.penalty
        elif s in ("lagrange_multiplier", "lagrange", "lm"):
            return cls.lagrange_multiplier
        else:
            raise ValueError(
                "interface_method must be one of 'nitsche', 'penalty' or "
                "'lagrange_multiplier'"
            )


class InterfaceBase(ABC):
    """Abstract base class for interfaces between subdomains.

    Provides common functionality for handling interfaces in discontinuous finite
    element problems, including integration data computation and restriction handling.
    """

    def __init__(
        self,
        id: int,
        subdomains: list[VolumeSubdomain],
    ):
        """Initialize an interface between two subdomains.

        Args:
            id: Tag of the interface subdomain in the parent mesh tags.
            subdomains: The subdomains sharing this interface.
        """
        self.id = id
        self.subdomains = tuple(subdomains)

    def compute_mapped_interior_facet_data(self, cell_tags):
        """Compute integration data for interface integrals.

        This method computes the mapping between physical facets on the interface
        and the corresponding cells in each subdomain. It ensures that restrictions
        are ordered consistently with the first subdomain on the "+" side.

        Args:
            cell_tags: The cell meshtags of the parent mesh.

        Returns:
            tuple: A tuple of (interface_id, flattened_integration_data) where
                integration_data contains the mapped cell and facet indices.
        """
        return compute_ordered_interior_facet_data(
            cell_tags, self.mt, self.id, self.subdomains[0], self.subdomains[1]
        )

    def us(self, species: "Species"):
        """Get solution fields restricted to each side of the interface.

        Args:
            species: The species for which to get solution fields.

        Returns:
            tuple: Solution fields (u_0, u_1) restricted to ("+", "-") sides.
        """
        return tuple(
            species.subdomain_to_solution[subdomain](res)
            for subdomain, res in zip(self.subdomains, self.restriction)
        )

    def vs(self, species: "Species"):
        """Get test functions restricted to each side of the interface.

        Args:
            species: The species for which to get test functions.

        Returns:
            tuple: Test functions (v_0, v_1) restricted to ("+", "-") sides.
        """
        return tuple(
            species.subdomain_to_test_function[subdomain](res)
            for subdomain, res in zip(self.subdomains, self.restriction)
        )

    @abstractmethod
    def get_formulation(
        self,
        dS: ufl.Measure,
        method: InterfaceMethod,
        species: list["Species"],
        temperature,
    ) -> tuple[ufl.Form, ufl.Form]:
        """Generate variational forms for interface conditions.

        Args:
            dS: Integration measure for the interface.
            method: The method to enforce interface conditions.
            species: List of species for which to compute interface conditions.
            temperature: Temperature field or function for temperature-dependent laws.

        Returns:
            Variational forms for each subdomain.
        """
        pass


class Interface(InterfaceBase):
    """Represents an interface between two subdomains with discontinuous solutions.

    This class handles the coupling of solutions across an interface between two
    volume subdomains using either penalty or Nitsche methods. It manages the
    exchange of boundary conditions and enforces continuity across the interface.

    Attributes:
        id: Tag of the interface subdomain in the parent mesh tags.
        subdomains: The two subdomains
            sharing this interface.
        parent_mesh: The parent mesh containing the interface.
        mt: Mesh tags for the parent mesh.
        restriction: FEniCS restriction operators for each side
            of the interface, defaults to ("+", "-").
        method: The method used to enforce interface conditions
            (penalty, Nitsche or Lagrange multiplier).
        penalty_term: Penalty parameter for the interface formulation. Not used by
            the Lagrange multiplier method.
        submesh: Lagrange multiplier method only: the submesh of the interface
            facets the multipliers live on.
        cell_map: Lagrange multiplier method only: the entity map between the
            cells of ``submesh`` and the facets of the parent mesh.
        parent_vertex_map: Lagrange multiplier method only: the entity map between
            the vertices of ``submesh`` and those of the parent mesh.
        multipliers: Lagrange multiplier method only: the multiplier of each
            species, by species: the flux of that species through the interface,
            from the first subdomain into the second one, in particles/m2/s.
        multiplier_test_functions: Lagrange multiplier method only: their test
            functions, by species.
        multiplier_forms: Lagrange multiplier method only: their residuals (the
            interface condition), by species.
    """

    id: int
    subdomains: tuple[VolumeSubdomain, VolumeSubdomain]
    parent_mesh: dolfinx.mesh.Mesh
    mt: dolfinx.mesh.MeshTags
    restriction: list[str, str] = ("+", "-")
    method: InterfaceMethod
    submesh: dolfinx.mesh.Mesh | None
    cell_map: "dolfinx.mesh.EntityMap | None"
    parent_vertex_map: "dolfinx.mesh.EntityMap | None"
    multipliers: dict
    multiplier_test_functions: dict
    multiplier_forms: dict

    def __init__(
        self,
        id: int,
        subdomains: list[VolumeSubdomain],
        penalty_term: float = 10.0,
        method: InterfaceMethod = InterfaceMethod.penalty,
    ):
        """Initialize an interface between two subdomains.

        Args:
            id: Tag of the interface subdomain in the parent mesh tags.
            subdomains: A list of exactly two subdomains that share this interface.
            penalty_term: Penalty parameter for the interface formulation.
                Must be sufficiently large. Defaults to 10.0.
            method: The method to enforce interface conditions.
                Defaults to InterfaceMethod.penalty.
        """
        super().__init__(id, subdomains)
        self.penalty_term = penalty_term
        self.method = method
        self.submesh = None
        self.cell_map = None
        self.parent_vertex_map = None
        self.multipliers = {}
        self.multiplier_test_functions = {}
        self.multiplier_forms = {}

    @property
    def method(self) -> InterfaceMethod:
        """Get the interface coupling method.

        Returns:
            InterfaceMethod: The current interface method (penalty or Nitsche).
        """
        return self._method

    @method.setter
    def method(self, value: InterfaceMethod | str) -> None:
        """Set the interface coupling method.

        Args:
            value: The method to use. Can be an InterfaceMethod enum value
                or a string ('penalty' or 'nitsche').

        Raises:
            TypeError: If value is neither an InterfaceMethod nor a string.
        """
        if isinstance(value, InterfaceMethod):
            self._method = value
        elif isinstance(value, str):
            self._method = InterfaceMethod.from_string(value)
        else:
            raise TypeError("method_interface must be of type str or InterfaceMethod")

    def Ks(self, species: "Species", temperature):
        """Get solubility coefficients for both sides of the interface.

        Computes the solubility coefficient at the interface temperature for each
        subdomain's material.

        Args:
            species: The species for which to compute solubility.
            temperature: A function that returns temperature at given restrictions.

        Returns:
            Solubility coefficients (K_0, K_1) for subdomains 0 and 1.
        """
        return tuple(
            subdomain.material.get_solubility_coefficient(
                self.parent_mesh, temperature(self.restriction[i]), species
            )
            for i, subdomain in enumerate(self.subdomains)
        )

    def Ds(self, species: "Species", temperature):
        """Get diffusion coefficients for both sides of the interface.

        Args:
            species: The species for which to compute diffusivity.
            temperature: A function that returns temperature at given restrictions.

        Returns:
            Diffusion coefficients (D_0, D_1) for subdomains 0 and 1.
        """
        return tuple(
            subdomain.material.get_diffusion_coefficient(
                self.parent_mesh, temperature(self.restriction[i]), species
            )
            for i, subdomain in enumerate(self.subdomains)
        )

    def equality(self, species: "Species", temperature):
        """The interface constraint, as a residual that vanishes at equilibrium.

        Both sides are expressed in the same quantity so that the difference is
        meaningful: the partial pressure when the two materials obey different
        solubility laws (``c/K`` for Henry, ``(c/K)**2`` for Sievert), and plainly
        ``c/K`` when they obey the same one -- for a matching pair the squared and
        unsquared constraints have the same non-negative roots, so the linear form
        is preferred as it keeps the coupling linear.

        Note that ``penalty_term`` therefore carries different units in the two
        cases, and its values are not comparable across law pairs.

        Args:
            species: The species for which to compute the constraint.
            temperature: A function that returns temperature at given restrictions.

        Returns:
            The constraint residual, zero when the two sides are in equilibrium.

        Raises:
            ValueError: If either material has an unsupported solubility law.
        """
        subdomain_0, subdomain_1 = self.subdomains
        u_0, u_1 = self.us(species)
        K_0, K_1 = self.Ks(species, temperature)

        if subdomain_0.material.solubility_law == subdomain_1.material.solubility_law:
            return u_0 / K_0 - u_1 / K_1

        def partial_pressure(subdomain, u, K):
            match subdomain.material.solubility_law:
                case SolubilityLaw.HENRY:
                    return u / K
                case SolubilityLaw.SIEVERT:
                    return (u / K) ** 2
                case _:
                    raise ValueError(
                        "Unsupported material law "
                        + f"{subdomain.material.solubility_law}"
                    )

        return partial_pressure(subdomain_0, u_0, K_0) - partial_pressure(
            subdomain_1, u_1, K_1
        )

    def equality_scale(self, species: "Species", temperature):
        """The factor that converts :meth:`equality` into concentration units.

        ``equality`` is written in potential units -- ``c/K`` for a matching pair,
        a partial pressure for a mixed one -- so it cannot be compared to a flux
        directly. Nitsche's stabilisation and adjoint terms need it in concentration
        units, so that ``penalty_term * D / h * scale * equality`` is a flux and
        ``penalty_term`` is the dimensionless O(10) stabilisation parameter Nitsche's
        theory calls for, whatever units the problem is posed in.

        For a matching pair the scale is the mean solubility, which recovers the
        textbook jump ``c_0 - c_1`` when the two materials share a solubility. For a
        Sievert/Henry pair it is the Henry coefficient, exactly ``dc/dP`` on that
        side, so ``scale * equality`` reads as the concentration the Henry side is
        missing relative to equilibrium -- polynomial in both unknowns, with none of
        the degeneracy of the Sievert side's ``dc/dP = K**2/(2c)`` at ``c = 0``.

        Args:
            species: The species for which to compute the scale.
            temperature: A function that returns temperature at given restrictions.

        Returns:
            A factor with units of concentration over ``equality``'s units.
        """
        subdomain_0, subdomain_1 = self.subdomains
        K_0, K_1 = self.Ks(species, temperature)

        if subdomain_0.material.solubility_law == subdomain_1.material.solubility_law:
            return 0.5 * (K_0 + K_1)
        if subdomain_0.material.solubility_law == SolubilityLaw.HENRY:
            return K_0
        return K_1

    def get_formulation(
        self,
        dS: ufl.Measure,
        species: list["Species"],
        temperature,
    ) -> tuple[ufl.Form, ufl.Form]:
        """Generate the interface formulation for all species.

        Args:
            dS: Integration measure for the interface, with correct integration data.
            species: Species for which interface conditions should be applied.
                Must be defined in both subdomains of the interface.
            temperature: Temperature field/function for temperature-dependent laws.

        Returns:
            Variational forms to be added to each subdomain.

        Raises:
            AssertionError: If the interface method is unknown or species is not
                defined in both subdomains.
        """

        subdomain_0, subdomain_1 = self.subdomains
        F_0, F_1 = dolfinx.fem.form(0), dolfinx.fem.form(0)
        method_to_function = {
            InterfaceMethod.penalty: self.penalty_method,
            InterfaceMethod.nitsche: self.nitsche_method,
            InterfaceMethod.lagrange_multiplier: self.lagrange_multiplier_method,
        }
        assert self.method in method_to_function, (
            f"Unknown interface method {self.method}"
        )

        for spe in species:
            assert subdomain_0 in spe.subdomains and subdomain_1 in spe.subdomains, (
                f"Species {spe.name} must be defined in both subdomains of the "
                "interface for the interface conditions to be applied"
            )
            _F_0, _F_1 = method_to_function[self.method](dS, spe, temperature)
            F_0 += _F_0
            F_1 += _F_1

        return F_0, F_1

    def penalty_method(self, dS, species, temperature):
        """Generate interface formulation using the penalty method.

        The interface is modelled as a surface exchange: the same flux
        ``penalty_term * equality`` leaves one side and enters the other, so the
        chemical potential drops across the interface by ``flux / penalty_term``
        and particles are conserved exactly at any ``penalty_term``.

        Args:
            dS: Integration measure for the interface.
            species: The species for which to compute the interface form.
            temperature: A function returning temperature at given restrictions.

        Returns:
            Variational forms for subdomains 0 and 1.
        """
        v_0, v_1 = self.vs(species)
        equality = self.equality(species, temperature)

        F_0 = self.penalty_term * ufl.inner(equality, v_0) * dS(self.id)
        F_1 = -self.penalty_term * ufl.inner(equality, v_1) * dS(self.id)

        return F_0, F_1

    def nitsche_method(self, dS, species, temperature):
        """Generate interface formulation using the Nitsche method.

        Nitsche's method adds, on top of the penalty stabilisation, the term that
        makes the formulation *consistent*: the flux the two sides must agree on,
        ``{D grad(c) . n}``, appears explicitly, so the exact solution satisfies the
        discrete form for any ``penalty_term``. The penalty then only has to make the
        system stable rather than to enforce the interface condition on its own,
        which is why a value of order 10-100 reaches an accuracy the pure penalty
        needs orders of magnitude more for.

        The symmetric (adjoint-consistent) variant is used. Like the penalty, both
        the consistency and the stabilisation term enter the two sides equally and
        oppositely, so particles are conserved exactly whatever ``equality`` is; and
        like the penalty it goes through :meth:`equality`, so a Sievert/Henry pair is
        coupled through partial pressures rather than through ``c/K``. Unlike the
        penalty, ``penalty_term`` is dimensionless here: the constraint is brought
        into concentration units by :meth:`equality_scale` first, so the same value
        of order 10 works whatever units the problem is posed in.

        Args:
            dS: Integration measure for the interface.
            species: The species for which to compute the interface form.
            temperature: A function returning temperature at given restrictions.

        Returns:
            Variational forms for subdomains 0 and 1.
        """
        u_0, u_1 = self.us(species)
        v_0, v_1 = self.vs(species)
        D_0, D_1 = self.Ds(species, temperature)
        # in concentration units, so that the two terms below are fluxes and
        # penalty_term stays a dimensionless stabilisation parameter
        jump = self.equality_scale(species, temperature) * self.equality(
            species, temperature
        )

        res = self.restriction
        n_0 = ufl.FacetNormal(dS.ufl_domain())(res[0])
        cr = ufl.Circumradius(dS.ufl_domain())
        h_0 = 2 * cr(res[0])
        h_1 = 2 * cr(res[1])

        def flux(u, D):
            """The diffusive flux of ``u`` through the interface, along n_0."""
            return ufl.dot(D * ufl.grad(u), n_0)

        # {D grad(u) . n}: at the exact solution both sides equal the transmitted
        # flux, so this term reproduces it and the two below vanish
        avg_flux = 0.5 * (flux(u_0, D_0) + flux(u_1, D_1))
        # The penalty scales with the scalar normal conductance on either side.
        # For scalar diffusivities this reduces to the existing D / h scale.
        D_n_0 = ufl.dot(n_0, D_0 * n_0)
        D_n_1 = ufl.dot(n_0, D_1 * n_0)
        stabilisation = self.penalty_term * (D_n_0 + D_n_1) / (h_0 + h_1)

        # consistency
        F_0 = -avg_flux * v_0 * dS(self.id)
        F_1 = +avg_flux * v_1 * dS(self.id)
        # adjoint consistency (symmetric variant)
        F_0 += -0.5 * flux(v_0, D_0) * jump * dS(self.id)
        F_1 += -0.5 * flux(v_1, D_1) * jump * dS(self.id)
        # stabilisation
        F_0 += stabilisation * jump * v_0 * dS(self.id)
        F_1 += -stabilisation * jump * v_1 * dS(self.id)

        return F_0, F_1

    def create_submesh(self):
        """Create the submesh of the interface facets the multipliers live on.

        Requires ``parent_mesh`` and ``mt`` (the facet meshtags of the parent mesh).
        """
        fdim = self.parent_mesh.topology.dim - 1
        facets = self.mt.find(self.id)
        self.submesh, self.cell_map, self.parent_vertex_map, _ = (
            dolfinx.mesh.create_submesh(self.parent_mesh, fdim, facets)
        )

    def multiplier_bcs(
        self, species: "Species", prescribed_facets: list[np.ndarray]
    ) -> list[dolfinx.fem.DirichletBC]:
        """Pin the multiplier of ``species`` where both sides are prescribed.

        Where the interface meets the boundary at a point (an edge in 3D) on which the
        concentration is fixed strongly on *both* sides, the multiplier there is
        controlled by no free equation and the Jacobian is singular. It is set to zero
        at those points, which costs some accuracy in the interface flux on the facets
        touching them, and a warning is raised. Nothing is pinned when only one side,
        or neither, is prescribed there.

        Args:
            species: the species of the multiplier
            prescribed_facets: for each of the two subdomains, the facets of the parent
                mesh on which the concentration of ``species`` is fixed strongly

        Returns:
            the Dirichlet conditions on the multiplier (empty, or one)
        """
        if self.submesh.topology.dim == 0:
            # 1D: the interface is a single point inside the domain, it cannot meet
            # the boundary
            return []

        prescribed_on_both_sides = self._vertices_prescribed_on_both_sides(
            prescribed_facets
        )
        pinned_vertices = self._submesh_vertices_among(prescribed_on_both_sides)

        V = self.multipliers[species].function_space
        dofs = dolfinx.fem.locate_dofs_topological(V, 0, pinned_vertices)

        # collective: every process must take the same decision
        comm = self.parent_mesh.comm
        if comm.allreduce(len(dofs), op=MPI.SUM) == 0:
            return []

        warnings.warn(
            f"interface {self.id} meets a boundary where the concentration of "
            f"{species.name} is fixed on both sides: its Lagrange multiplier (the "
            "interface flux) is set to zero there, which is inaccurate on the facets "
            "touching that boundary. Fixing the concentration on one side only avoids "
            "this.",
            stacklevel=2,
        )
        zero = dolfinx.default_scalar_type(0)
        return [dolfinx.fem.dirichletbc(zero, dofs, V)]

    def _vertices_prescribed_on_both_sides(
        self, prescribed_facets: list[np.ndarray]
    ) -> np.ndarray:
        """The vertices of the parent mesh that belong to a prescribed facet on both
        sides of the interface, as *global* indices.

        Global, because the two boundary facets meeting at an end of the interface
        need not be on the same process: each side's vertices are gathered from all
        processes before the intersection is taken.

        Args:
            prescribed_facets: for each of the two subdomains, the prescribed facets
                of the parent mesh (local indices)

        Returns:
            the global indices of the vertices prescribed on both sides
        """
        topology = self.parent_mesh.topology
        topology.create_connectivity(topology.dim - 1, 0)
        facet_to_vertices = topology.connectivity(topology.dim - 1, 0)
        vertex_map = topology.index_map(0)
        comm = self.parent_mesh.comm

        vertices_of_each_side = []
        for facets in prescribed_facets:
            local_vertices = set()
            for facet in facets:
                local_vertices.update(facet_to_vertices.links(facet).tolist())
            local_vertices = np.array(sorted(local_vertices), dtype=np.int32)
            global_vertices = vertex_map.local_to_global(local_vertices)
            all_processes = np.concatenate(comm.allgather(global_vertices))
            vertices_of_each_side.append(all_processes)

        return np.intersect1d(vertices_of_each_side[0], vertices_of_each_side[1])

    def _submesh_vertices_among(self, parent_vertices: np.ndarray) -> np.ndarray:
        """The vertices of the interface submesh that are among ``parent_vertices``.

        Args:
            parent_vertices: global indices of vertices of the parent mesh

        Returns:
            the matching vertices of the submesh (local indices)
        """
        sub_topology = self.submesh.topology
        sub_topology.create_connectivity(0, sub_topology.dim)
        sub_vertex_map = sub_topology.index_map(0)
        n_sub_vertices = sub_vertex_map.size_local + sub_vertex_map.num_ghosts
        sub_vertices = np.arange(n_sub_vertices, dtype=np.int32)

        local_parent = self.parent_vertex_map.sub_topology_to_topology(
            sub_vertices, inverse=False
        )
        global_parent = self.parent_mesh.topology.index_map(0).local_to_global(
            local_parent
        )
        return sub_vertices[np.isin(global_parent, parent_vertices)]

    def define_multipliers(self, species: list["Species"]):
        """Create the multiplier of each species and its test function.
        :meth:`create_submesh` must have been called.

        The multipliers are P1 on the interface facets, except in 1D where the
        interface is a point and basix only supports P0. Each species gets its own
        function space, so that each multiplier is a block of its own.

        Args:
            species: the species the interface condition applies to
        """
        degree = 0 if self.submesh.topology.dim == 0 else 1
        self.multipliers, self.multiplier_test_functions = {}, {}
        for spe in species:
            element = basix.ufl.element(
                basix.ElementFamily.P,
                self.submesh.basix_cell(),
                degree,
                basix.LagrangeVariant.equispaced,
            )
            V = dolfinx.fem.functionspace(self.submesh, element)
            lam = dolfinx.fem.Function(V)
            lam.name = f"flux_{spe.name}_interface_{self.id}"
            self.multipliers[spe] = lam
            self.multiplier_test_functions[spe] = ufl.TestFunction(V)

    def lagrange_multiplier_method(self, dS, species, temperature):
        """Generate interface formulation using a Lagrange multiplier.

        The flux of ``species`` through the interface is an unknown,
        :math:`\\lambda` = ``self.multipliers[species]``, living on the interface
        facets. It leaves the first subdomain and enters the second one, so particles
        are conserved exactly:

        .. math::

            F_0 \\mathrel{+}= \\int_\\Gamma \\lambda \\, v_0 \\, dS, \\qquad
            F_1 \\mathrel{-}= \\int_\\Gamma \\lambda \\, v_1 \\, dS.

        The interface condition is the multiplier's own residual, stored in
        ``self.multiplier_forms[species]``:

        .. math::

            F_\\lambda = \\int_\\Gamma \\mu \\, s \\, (p_0 - p_1) \\, dS,

        with :math:`p_0 - p_1` = :meth:`equality` and :math:`s` =
        :meth:`equality_scale`, which puts the constraint in concentration units.
        Without that scale the constraint rows scale like 1/K and the condition number
        of the Jacobian like K**2.

        There is no parameter: the condition holds to the accuracy of the
        discretisation (exactly at the nodes for a matching solubility law), and the
        multiplier is itself the interface flux.

        Args:
            dS: Integration measure for the interface.
            species: The species for which to compute the interface form.
            temperature: A function returning temperature at given restrictions.

        Returns:
            Variational forms for subdomains 0 and 1.
        """
        v_0, v_1 = self.vs(species)
        # the multiplier is single valued on the facets: either restriction gives it
        lam = self.multipliers[species](self.restriction[0])
        mu = self.multiplier_test_functions[species](self.restriction[0])

        F_0 = lam * v_0 * dS(self.id)
        F_1 = -lam * v_1 * dS(self.id)

        # in concentration units, see the docstring
        constraint = self.equality_scale(species, temperature) * self.equality(
            species, temperature
        )
        F_lambda = mu * constraint * dS(self.id)
        # The multiplier-multiplier block of the Jacobian is zero, but it must exist:
        # it carries the block's function spaces, and the diagonal of any pinned
        # multiplier dof (see HydrogenTransportProblemDiscontinuous)
        zero = dolfinx.fem.Constant(self.parent_mesh, dolfinx.default_scalar_type(0))
        F_lambda += zero * lam * mu * dS(self.id)
        self.multiplier_forms[species] = F_lambda

        return F_0, F_1


class InterfaceReaction(InterfaceBase):
    """A reversible reaction across an interface between two volume subdomains,
    following a mass-action net rate

    .. math::

        R = k_+ \\prod_i c_{0,i} - k_- \\prod_j c_{1,j}

    where :math:`c_{0,i}` are the concentrations of the reactants on the first
    subdomain and :math:`c_{1,j}` the concentrations of the products on the second
    subdomain, both evaluated on the interface. :math:`R` is a flux: each
    appearance in ``reactants`` leaves the first subdomain at rate ``R`` and each
    appearance in ``products`` enters the second subdomain at rate ``R``.

    Several InterfaceReaction objects can share the same ``id``, in which case
    their contributions are summed. This replaces the local thermodynamic
    equilibrium imposed by :class:`Interface`, which is recovered when ``k_plus``
    and ``k_minus`` tend to infinity with a fixed ratio.

    Args:
        id: Tag of the interface facets in the parent mesh facet tags.
        subdomains: The two volume subdomains sharing the interface. The first one
            hosts the reactants and the second one the products.
        k_plus: The forward rate coefficient :math:`k_+`, non-negative. Its units
            depend on the number of reactants.
        k_minus: The backward rate coefficient :math:`k_-`, non-negative. Its units
            depend on the number of products. Detailed balance requires
            ``k_plus / k_minus`` to equal the equilibrium constant of the reaction;
            this is not checked.
        reactants: The reactant(s), defined in the first subdomain: at least one
            festim.Species. A species listed twice appears squared in the rate and
            is consumed at rate ``2 R`` (eg. ``2 H --> H2``).
        products: The product(s), defined in the second subdomain, following the
            same rule. ``None`` (default) or an empty list for an irreversible
            reaction.

    Attributes:
        id: Tag of the interface facets in the parent mesh facet tags.
        subdomains: The two volume subdomains sharing the interface.
        k_plus: The forward rate coefficient.
        k_minus: The backward rate coefficient.
        reactants: The reactant(s), as a list.
        products: The product(s), as a list (empty for an irreversible reaction).
        restriction: The restrictions of the first and second subdomains on the
            interface, ``("+", "-")``.

    Examples:

        .. testcode:: InterfaceReaction

            import festim as F

            material = F.Material(D_0=1, E_D=0)
            metal = F.VolumeSubdomain1D(id=1, material=material, borders=[0, 1])
            salt = F.VolumeSubdomain1D(id=2, material=material, borders=[1, 2])

            H = F.Species("H", subdomains=[metal])
            H2 = F.Species("H2", subdomains=[salt])

            # 2 H (metal) <=> H2 (salt), R = k_plus * c_H**2 - k_minus * c_H2
            recombination = F.InterfaceReaction(
                id=3,
                subdomains=[metal, salt],
                k_plus=2.0,
                k_minus=1.0,
                reactants=[H, H],
                products=[H2],
            )
            print(recombination.reactants, recombination.products)

        .. testoutput:: InterfaceReaction

            [Species(H), Species(H)] [Species(H2)]
    """

    id: int
    subdomains: tuple[VolumeSubdomain, VolumeSubdomain]
    k_plus: float
    k_minus: float
    reactants: list["Species"]
    products: list["Species"]
    restriction: tuple[str, str] = ("+", "-")

    def __init__(
        self,
        id: int,
        subdomains: list[VolumeSubdomain],
        k_plus: float,
        k_minus: float,
        reactants: "Species | list[Species]",
        products: "Species | list[Species] | None" = None,
    ) -> None:
        super().__init__(id, subdomains)
        self.k_plus = k_plus
        self.k_minus = k_minus
        self.reactants = reactants
        self.products = products

    @staticmethod
    def _check_rate(name: str, value: float | int) -> float | int:
        """Check that a rate coefficient is a non-negative number.

        Args:
            name: The name of the attribute, for the error messages.
            value: The rate coefficient.

        Returns:
            The unchanged rate coefficient.

        Raises:
            TypeError: If the value is not a float or an int.
            ValueError: If the value is negative.
        """
        if not isinstance(value, float | int):
            raise TypeError(
                f"{name} must be a float or an int, not {type(value).__name__}"
            )
        if value < 0:
            raise ValueError(f"{name} must be non-negative, not {value}")
        return value

    @property
    def k_plus(self) -> float | int:
        return self._k_plus

    @k_plus.setter
    def k_plus(self, value: float | int) -> None:
        self._k_plus = self._check_rate("k_plus", value)

    @property
    def k_minus(self) -> float | int:
        return self._k_minus

    @k_minus.setter
    def k_minus(self, value: float | int) -> None:
        self._k_minus = self._check_rate("k_minus", value)

    @property
    def reactants(self) -> list["Species"]:
        return self._reactants

    @reactants.setter
    def reactants(self, value: "Species | list[Species]") -> None:
        # imported here as festim.species imports this module's package
        from festim.species import Species

        if not isinstance(value, list):
            value = [value]
        if not value:
            raise ValueError("reactants must contain at least one festim.Species")
        for spe in value:
            if not isinstance(spe, Species):
                raise TypeError(
                    "reactants must be a festim.Species or a list of festim.Species, "
                    f"not {type(spe).__name__}"
                )
        self._reactants = value

    @property
    def products(self) -> list["Species"]:
        return self._products

    @products.setter
    def products(self, value: "Species | list[Species] | None") -> None:
        # imported here as festim.species imports this module's package
        from festim.species import Species

        # stored as a list, empty for an irreversible reaction
        if value is None:
            value = []
        elif not isinstance(value, list):
            value = [value]
        for spe in value:
            if not isinstance(spe, Species):
                raise TypeError(
                    "products must be a festim.Species, a list of festim.Species, or "
                    f"None, not {type(spe).__name__}"
                )
        self._products = value

    def get_formulation(
        self,
        dS: ufl.Measure,
        species: list["Species"],
        temperature: dolfinx.fem.Constant | dolfinx.fem.Function,
    ) -> tuple[ufl.Form, ufl.Form]:
        """Generate the interface formulation of the reaction.

        Args:
            dS: Integration measure for the interface, with correct integration data.
            species: Unused, the species involved are the reactants and products.
            temperature: Unused, the rate coefficients do not depend on temperature.

        Returns:
            Variational forms to be added to each subdomain.

        Raises:
            ValueError: If a reactant is not defined in the first subdomain or a
                product is not defined in the second subdomain.
        """

        subdomain_0, subdomain_1 = self.subdomains
        for side, subdomain, species_on_side in (
            ("reactant", subdomain_0, self.reactants),
            ("product", subdomain_1, self.products),
        ):
            for spe in species_on_side:
                if subdomain not in (spe.subdomains or []):
                    raise ValueError(
                        f"{side} {spe.name} of the reaction on interface {self.id} "
                        f"must be defined in subdomain {subdomain.id}"
                    )

        F_0, F_1 = dolfinx.fem.form(0), dolfinx.fem.form(0)

        R = self.reaction_term()

        for spe in self.reactants:
            v_0 = spe.subdomain_to_test_function[subdomain_0](self.restriction[0])

            F_0 += ufl.inner(R, v_0) * dS(self.id)

        for spe in self.products:
            v_1 = spe.subdomain_to_test_function[subdomain_1](self.restriction[1])
            F_1 += -ufl.inner(R, v_1) * dS(self.id)

        return F_0, F_1

    def reaction_term(self) -> ufl.core.expr.Expr:
        """Compute the net reaction rate on the interface.

        Returns:
            The net rate :math:`R`, with the reactants restricted to the first
            subdomain and the products to the second subdomain.
        """
        # multiply all concentrations to be used in the term

        reactant_concentrations = [
            spe.subdomain_to_solution[self.subdomains[0]](self.restriction[0])
            for spe in self.reactants
        ]
        product_concentrations = [
            spe.subdomain_to_solution[self.subdomains[1]](self.restriction[1])
            for spe in self.products
        ]

        product_of_reactants = reactant_concentrations[0]
        for reactant_conc in reactant_concentrations[1:]:
            product_of_reactants *= reactant_conc

        if self.products:
            product_of_products = product_concentrations[0]
            for product_conc in product_concentrations[1:]:
                product_of_products *= product_conc
        else:
            product_of_products = 0

        return self.k_plus * product_of_reactants - (self.k_minus * product_of_products)
