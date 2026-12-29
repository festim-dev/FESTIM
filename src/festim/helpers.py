import itertools
import weakref
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from mpi4py import MPI
from petsc4py import PETSc

import dolfinx
import numpy as np
import ufl
from dolfinx import fem

from festim import k_B

if TYPE_CHECKING:
    from festim.species import Species
    from festim.subdomain.volume_subdomain import VolumeSubdomain


def meshtags_topology(tags: dolfinx.mesh.MeshTags) -> dolfinx.mesh.Topology:
    """The topology ``tags`` is defined on, as the Python ``dolfinx.mesh.Topology``.

    ``MeshTags.topology`` is the C++ topology on dolfinx 0.10 and 0.11, and the Python
    wrapper from dolfinx PR #4350 on. Mirrors ``fenicsx_compat.meshtags_topology``,
    which FESTIM cannot depend on while it supports Python < 3.12.

    Args:
        tags: the mesh tags

    Returns:
        the Python topology of ``tags``
    """
    topology = tags.topology
    if isinstance(topology, dolfinx.cpp.mesh.Topology):
        return dolfinx.mesh.Topology(topology)
    return topology


def spatial_coordinate(mesh):
    """Coordinates on an integration mesh, including a zero-dimensional submesh.

    FFCx 0.11 cannot compile SpatialCoordinate on a vertex cell (its coordinate
    table is identically one). A P0 coefficient stores the exact coordinates at
    each point, also when a point subdomain contains several disconnected points.
    """
    domain = mesh if isinstance(mesh, ufl.Mesh) else mesh.ufl_domain()
    # UFL exposed this as a method before the release bundled with DOLFINx 0.11.
    tdim = domain.topological_dimension
    if callable(tdim):
        tdim = tdim()
    if tdim > 0:
        return ufl.SpatialCoordinate(domain)
    if isinstance(mesh, ufl.Mesh):
        mesh = dolfinx.mesh.Mesh(domain.ufl_cargo(), domain)
    gdim = mesh.geometry.dim
    V = fem.functionspace(mesh, ("P", 0, (gdim,)))
    coordinate = fem.Function(V)
    coordinate.interpolate(lambda x: x[:gdim])
    coordinate.x.scatter_forward()
    return coordinate


def _as_numeric_array(value):
    """Convert numeric entries without evaluating symbolic coefficients."""
    array = np.asarray(value)
    if any(isinstance(entry, ufl.core.expr.Expr) for entry in array.flat):
        raise TypeError(
            "Symbolic array entries cannot be converted to fem.Constant; "
            "array-like values must contain only numeric entries"
        )
    return np.asarray(array, dtype=dolfinx.default_scalar_type)


def as_fenics_constant(
    value: float | int | np.ndarray | list | tuple | fem.Constant,
    mesh: dolfinx.mesh.Mesh,
) -> fem.Constant:
    """Converts a value to a dolfinx.Constant.

    Array-like values become tensor-valued ``fem.Constant`` objects. A
    ``(dim, dim)`` nested list or array supplies a material property that
    multiplies a gradient as a matrix rather than as a scalar.

    Args:
        value: the value to convert
        mesh: the mesh of the domiain

    Returns:
        The converted value

    Raises:
        TypeError: if the value is not a float, an int, a numeric array-like or a
            dolfinx.Constant, or if an array contains symbolic entries
    """
    if isinstance(value, bool):
        raise TypeError("Boolean values are not supported")
    if isinstance(value, float | int):
        return fem.Constant(mesh, dolfinx.default_scalar_type(float(value)))
    elif isinstance(value, fem.Constant):
        return value
    elif isinstance(value, np.ndarray | list | tuple):
        return fem.Constant(mesh, _as_numeric_array(value))
    else:
        raise TypeError(
            "Value must be a float, an int, an array-like or a dolfinx.Constant, "
            f"not {type(value)}"
        )


def as_constant_on_domain_of(
    value: float | int | ufl.core.expr.Expr,
    expression: float | ufl.core.expr.Expr,
):
    """Converts a plain number to a ``fem.Constant`` on the mesh of ``expression``.

    A plain number in a form or a ``fem.Expression`` is written into the generated code,
    so every new value is a new compilation. A ``fem.Constant`` is an argument of the
    generated code, which is then compiled only once. Taking the mesh from an expression
    that is already part of the integrand means that no other mesh is brought into it.

    Args:
        value: the value to convert. Anything but a plain number (eg. a
            ``fem.Constant`` or a ufl expression) is returned unchanged.
        expression: the expression to take the mesh from. If it has none (eg. it is a
            number too), ``value`` is returned unchanged.

    Returns:
        The ``fem.Constant``, or ``value`` if there is nothing to convert
    """
    if not isinstance(value, float | int) or not isinstance(
        expression, ufl.core.expr.Expr
    ):
        return value
    domain = ufl.domain.extract_unique_domain(expression)
    if domain is None:
        return value
    return fem.Constant(domain, dolfinx.default_scalar_type(value))


def arrhenius_law(
    pre_exponential_factor: float | ufl.core.expr.Expr,
    activation_energy: float | ufl.core.expr.Expr,
    temperature: float | ufl.core.expr.Expr,
):
    """Evaluates ``pre_exponential_factor * exp(-activation_energy / (k_B * T))``.

    Parameters given as plain numbers are passed to the generated code as
    ``fem.Constant`` objects, see :func:`as_constant_on_domain_of`.

    Args:
        pre_exponential_factor: the pre-exponential factor
        activation_energy: the activation energy (eV)
        temperature: the temperature (K)

    Returns:
        The value of the Arrhenius law, a ufl expression if ``temperature`` is one
    """
    prefactor = as_constant_on_domain_of(pre_exponential_factor, temperature)
    energy = as_constant_on_domain_of(activation_energy, temperature)
    return prefactor * ufl.exp(-energy / (k_B * temperature))


def as_mapped_function(
    value: Callable,
    function_space: fem.FunctionSpace | None = None,
    t: fem.Constant | None = None,
    temperature: fem.Function | fem.Constant | ufl.core.expr.Expr | None = None,
    species_dependent_value: dict[str, "Species"] | None = None,
    subdomain: "VolumeSubdomain | None" = None,
    mesh: dolfinx.mesh.Mesh | None = None,
    foreign_subdomain: "VolumeSubdomain | None" = None,
) -> ufl.core.expr.Expr:
    """Maps a user given callable function to the mesh, time, temperature or the
    concentration of other species within festim as needed.

    Args:
        value: the callable to convert
        function_space: the function space of the domain, optional
        t: the time, optional
        temperature: the temperature, optional
        species_dependent_value: a dictionary mapping the argument names in the callable
            ``value`` to festim.Species objects, optional
        subdomain: the volume subdomain on which the value is evaluated. Only needed in
            the discontinuous case to select the correct species solution, optional

    Returns:
        The mapped function
    """

    # Extract the input variable names in the callable function `value`
    arguments = value.__code__.co_varnames

    kwargs = {}
    if "t" in arguments:
        kwargs["t"] = t
    if "T" in arguments:
        kwargs["T"] = temperature
    if "x" in arguments:
        # the spatial coordinate must come from the mesh the integral is assembled
        # over, which is not always the mesh the unknown lives on
        kwargs["x"] = spatial_coordinate(mesh or function_space.mesh)

    for name, species in (species_dependent_value or {}).items():
        # only pass the species the callable actually declares, as done above for
        # t/x/T, so a value may be given more species than it uses
        if name not in arguments:
            continue
        if species.concentration is not None:
            kwargs[name] = species.concentration
        else:  # discontinuous case: the species has one solution per subdomain
            kwargs[name] = solution_on(species, subdomain, foreign_subdomain)

    return value(**kwargs)


def solution_on(
    species: "Species",
    subdomain: "VolumeSubdomain",
    foreign_subdomain: "VolumeSubdomain | None" = None,
):
    """The solution of ``species`` to use in an expression assembled for ``subdomain``.

    Usually the species lives on ``subdomain`` and this is just a dictionary lookup.
    In a codimensional coupling the expression deliberately reaches across meshes -- a
    source on a manifold subdomain depending on the bulk concentration, say -- and the
    solution to read is the one on the side of the manifold the term belongs to. The
    caller knows which side that is and passes it as ``foreign_subdomain``; failing
    that, a species with a single solution has only one it could mean.

    Args:
        species: the species whose solution is needed
        subdomain: the volume subdomain the expression is assembled for
        foreign_subdomain: where to read a species that does not live on ``subdomain``,
            optional

    Returns:
        The ufl expression of the species solution

    Raises:
        ValueError: if the species lives on several subdomains, none of which is
            ``subdomain`` or ``foreign_subdomain``, so the choice would be arbitrary
    """
    solutions = species.subdomain_to_solution
    if subdomain in solutions:
        return solutions[subdomain]
    if foreign_subdomain in solutions:
        return solutions[foreign_subdomain]
    if len(solutions) == 1:
        return next(iter(solutions.values()))
    others = [s.id for s in solutions]
    raise ValueError(
        f"species {species.name} is not defined on volume subdomain {subdomain.id} and "
        f"has a solution on several other subdomains ({others}), so it is ambiguous "
        "which one this expression should use."
    )


def restrict(expression, restriction: str | None):
    """Apply ``restriction`` to a whole expression.

    Interior facet integrals need every discontinuous terminal restricted to one side
    of the facet. Restricting the expression as a whole rather than each terminal keeps
    a compound cross-mesh expression -- ``k * (c_bulk - c_manifold)``, or a flux
    ``-D * grad(c) . n`` -- on a single side, which also picks the outward normal of
    that side.

    Args:
        expression: the ufl expression to restrict
        restriction: ``"+"``, ``"-"``, or ``None`` for an exterior facet integral, where
            nothing needs restricting

    Returns:
        The restricted expression, or ``expression`` unchanged when ``restriction`` is
        ``None``
    """
    if restriction is None:
        return expression
    return ufl.as_ufl(expression)(restriction)


def as_fenics_interp_expr_and_function(
    value: Callable,
    function_space: dolfinx.fem.function.FunctionSpace,
    t: fem.Constant | None = None,
    temperature: fem.Function | fem.Constant | ufl.core.expr.Expr | None = None,
    species_dependent_value: dict[str, "Species"] | None = None,
    subdomain: "VolumeSubdomain | None" = None,
) -> tuple[fem.Expression, fem.Function]:
    """Takes a user given callable function, maps the function to the mesh, time,
    temperature or the concentration of other species within festim as needed. Then
    creates the fenics interpolation expression and function objects.

    Args:
        value: the callable to convert
        function_space: The function space to interpolate function over
        t: the time, optional
        temperature: the temperature, optional
        species_dependent_value: a dictionary mapping the argument names in the callable
            ``value`` to festim.Species objects, optional
        subdomain: the volume subdomain on which the value is evaluated. Only needed in
            the discontinuous case to select the correct species solution, optional

    Returns:
        fenics interpolation expression, fenics function
    """

    mapped_function = as_mapped_function(
        value=value,
        function_space=function_space,
        t=t,
        temperature=temperature,
        species_dependent_value=species_dependent_value,
        subdomain=subdomain,
    )

    fenics_interpolation_expression = fem.Expression(
        mapped_function,
        function_space.element.interpolation_points,
    )

    fenics_object = fem.Function(function_space)
    fenics_object.interpolate(fenics_interpolation_expression)

    return fenics_interpolation_expression, fenics_object


class Value:
    """A class to handle input values from users and convert them to a relevent fenics
    object.

    Args:
        input_value: The value of the user input
        species_dependent_value: A dictionary mapping the argument names in a callable
            ``input_value`` to festim.Species objects. This allows the value to depend
            on the concentration of other species. Example: ``{"c1": species1}`` where
            ``"c1"`` is the argument name in the callable ``input_value`` and
            ``species1`` is a festim.Species object. Ignored if ``input_value`` is not
            callable. Defaults to None.

    Attributes:
        input_value : The value of the user input
        species_dependent_value : A dictionary mapping the argument names in a callable
            ``input_value`` to festim.Species objects. An empty dict if the value does
            not depend on other species
        fenics_interpolation_expression : The expression of the user input that is used
            to update the `fenics_object`
        fenics_object : The value of the user input in fenics format
        explicit_time_dependent : True if the user input value is explicitly time
            dependent
        temperature_dependent : True if the user input value is temperature dependent
        species_dependent : True if the user input value depends on the concentration of
            other species
    """

    input_value: (
        float | int | fem.Constant | fem.Expression | ufl.core.expr.Expr | fem.Function
    )
    species_dependent_value: dict[str, "Species"] | None

    ufl_expression: ufl.core.expr.Expr
    fenics_interpolation_expression: fem.Expression
    fenics_object: fem.Function | fem.Constant | ufl.core.expr.Expr
    explicit_time_dependent: bool
    temperature_dependent: bool
    species_dependent: bool

    def __init__(
        self, input_value, species_dependent_value: dict[str, "Species"] | None = None
    ):
        self.input_value = input_value
        self.species_dependent_value = species_dependent_value or {}

        self.ufl_expression = None
        self.fenics_interpolation_expression = None
        self.fenics_object = None

    def __repr__(self) -> str:
        return str(self.input_value)

    @property
    def input_value(self):
        return self._input_value

    @input_value.setter
    def input_value(self, value):
        if value is None:
            self._input_value = value
        elif isinstance(
            value,
            float
            | int
            | fem.Constant
            | fem.Expression
            | ufl.core.expr.Expr
            | fem.Function,
        ):
            self._input_value = value
        elif callable(value):
            self._input_value = value
        else:
            raise TypeError(
                "Value must be a float, int, fem.Constant, fem.Expression,"
                f" ufl.core.expr.Expr, fem.Function, or callable not {value}"
            )

    @property
    def explicit_time_dependent(self) -> bool:
        """Returns true if the value given is time dependent."""
        if self.input_value is None:
            return False
        if isinstance(self.input_value, fem.Constant | ufl.core.expr.Expr):
            return False
        if callable(self.input_value):
            arguments = self.input_value.__code__.co_varnames
            return "t" in arguments
        else:
            return False

    @property
    def species_dependent(self) -> bool:
        """Returns true if the value given depends on the concentration of other
        species."""
        if not callable(self.input_value):
            return False
        return bool(self.species_dependent_value)

    @property
    def temperature_dependent(self) -> bool:
        """Returns true if the value given is temperature dependent."""
        if self.input_value is None:
            return False
        if isinstance(self.input_value, fem.Constant | ufl.core.expr.Expr):
            return False
        if callable(self.input_value):
            arguments = self.input_value.__code__.co_varnames
            return "T" in arguments
        else:
            return False

    def convert_input_value(
        self,
        function_space: dolfinx.fem.function.FunctionSpace | None = None,
        t: fem.Constant | None = None,
        temperature: fem.Function | fem.Constant | ufl.core.expr.Expr | None = None,
        up_to_ufl_expr: bool | None = False,
        subdomain: "VolumeSubdomain | None" = None,
        mesh: dolfinx.mesh.Mesh | None = None,
        foreign_subdomain: "VolumeSubdomain | None" = None,
    ):
        """Converts a user given value to a relevent fenics object depending on the type
        of the value provided.

        Args:
            function_space: the function space of the fenics object, optional
            t: the time, optional
            temperature: the temperature, optional
            up_to_ufl_expr: if True, the value is only mapped to a function if the input
                is callable, not interpolated or converted to a function, optional
            subdomain: the volume subdomain on which the value is evaluated. Only needed
                in the discontinuous case to select the correct species solution,
                optional
            mesh: the mesh the integral carrying this value is assembled over.
                Defaults to ``function_space.mesh``. Pass it explicitly when the two
                differ -- a term coupling a codim-1 subdomain to the bulk is a
                parent-mesh facet integral although its unknowns live on submeshes --
                so that ``ufl.SpatialCoordinate`` and any ``fem.Constant`` are built
                on the integration domain, not on the space of the unknown. Only
                meaningful with ``up_to_ufl_expr=True``.
            foreign_subdomain: where to read a species that does not live on
                ``subdomain``. A term coupling a codim-1 subdomain to the bulk reaches
                into one particular side of it, and a bulk species defined on several
                subdomains has a solution on each; see :func:`solution_on`. Optional.
        """
        if mesh is None and function_space is not None:
            mesh = function_space.mesh

        if isinstance(
            self.input_value, fem.Constant | fem.Function | ufl.core.expr.Expr
        ):
            self.fenics_object = self.input_value

        elif isinstance(self.input_value, fem.Expression):
            self.fenics_interpolation_expression = self.input_value

        elif isinstance(self.input_value, float | int):
            self.fenics_object = as_fenics_constant(
                value=self.input_value, mesh=function_space.mesh
            )

        elif callable(self.input_value):
            args = self.input_value.__code__.co_varnames
            if (
                "t" in args
                and "x" not in args
                and "T" not in args
                and not self.species_dependent_value
            ):
                if not isinstance(self.input_value(t=float(t)), float | int):
                    raise ValueError(
                        "self.value should return a float or an int, not "
                        + f"{type(self.input_value(t=float(t)))} "
                    )
                self.fenics_object = as_fenics_constant(
                    value=self.input_value(t=float(t)), mesh=mesh
                )
            elif up_to_ufl_expr:
                self.fenics_object = as_mapped_function(
                    value=self.input_value,
                    function_space=function_space,
                    mesh=mesh,
                    t=t,
                    temperature=temperature,
                    species_dependent_value=self.species_dependent_value,
                    subdomain=subdomain,
                    foreign_subdomain=foreign_subdomain,
                )

            else:
                if mesh is not function_space.mesh:
                    raise ValueError(
                        "a value interpolated into `function_space` must be built on "
                        "that space's mesh; `mesh` may only differ from "
                        "`function_space.mesh` with `up_to_ufl_expr=True`."
                    )
                self.fenics_interpolation_expression, self.fenics_object = (
                    as_fenics_interp_expr_and_function(
                        value=self.input_value,
                        function_space=function_space,
                        t=t,
                        temperature=temperature,
                        species_dependent_value=self.species_dependent_value,
                        subdomain=subdomain,
                    )
                )

    def update(self, t: float):
        """Updates the value.

        Args:
            t: the time
        """
        if callable(self.input_value):
            arguments = self.input_value.__code__.co_varnames

            if isinstance(self.fenics_object, fem.Constant) and "t" in arguments:
                self.fenics_object.value = float(self.input_value(t=t))

            elif isinstance(self.fenics_object, fem.Function):
                if self.fenics_interpolation_expression is not None:
                    self.fenics_object.interpolate(self.fenics_interpolation_expression)


def nmm_interpolate(
    f_out: fem.Function,
    f_in: fem.Function,
    cells: dolfinx.mesh.MeshTags | None = None,
    padding: float | None = 1e-11,
):
    """Non Matching Mesh Interpolate: interpolate one function (f_in) from one mesh into
    another function (f_out) with a mismatching mesh

    args:
        f_out: function to interpolate into
        f_in: function to interpolate from

    notes:
    https://fenicsproject.discourse.group/t/gjk-error-in-interpolation-between-non-matching-second-ordered-3d-meshes/16086/6
    """

    if cells is None:
        dim = f_out.function_space.mesh.topology.dim
        index_map = f_out.function_space.mesh.topology.index_map(dim)
        ncells = index_map.size_local + index_map.num_ghosts
        cells = np.arange(ncells, dtype=np.int32)

    interpolation_data = fem.create_interpolation_data(
        f_out.function_space, f_in.function_space, cells, padding=padding
    )
    f_out.interpolate_nonmatching(f_in, cells, interpolation_data=interpolation_data)


def is_it_time_to_export(
    times: list | None, current_time: float, atol=0, rtol=1.0e-5
) -> bool:
    """Checks if the exported field should be written to a file or not based on the
    current time and the times in `export.times`

    After a successful match, the corresponding time is removed from the list to
    prevent multiple exports for the same target time.


    Args:
        current_time: the current simulation time
        atol: absolute tolerance for time comparison
        rtol: relative tolerance for time comparison
        times: the times at which the field should be exported, if None, returns True

    Returns:
        bool: True if the exported field should be written to a file, else False
    """
    if times is None:
        return True

    for i, time in enumerate(times):
        if np.isclose(time, current_time, atol=atol, rtol=rtol):
            times.pop(i)  # consume the time so it is not exported again
            return True

    return False


_residual0 = 0
_prev_xnorm = 0


def convergenceTest(snes, it, norms):
    global _residual0
    _xnorm, gnorm, f = norms  # ||x_k||, ||x_k-x_k-1||, ||F(x_k)||

    rtol, atol, stol, max_its = snes.getTolerances()

    if it == 0:
        _residual0 = f
    if it > max_its:
        return snes.ConvergedReason.DIVERGED_MAX_IT
    elif f < atol:
        # elif f < atol and it > 0:
        return snes.ConvergedReason.CONVERGED_FNORM_ABS
    elif f / _residual0 < rtol:
        return snes.ConvergedReason.CONVERGED_FNORM_RELATIVE
    elif gnorm < stol * _xnorm and it > 0:
        return snes.ConvergedReason.CONVERGED_SNORM_RELATIVE
    else:
        return snes.ConvergedReason.ITERATING


def SnesMonitor(snes, iter, rnorm):
    global _prev_xnorm
    # Vec.norm() is collective: every rank must call it, so it cannot sit behind
    # a rank 0 guard. Only the logging below is rank 0 only.
    rtol, atol, stol, _max_its = snes.getTolerances()
    x = snes.getSolution()
    xnorm = x.norm()

    if MPI.COMM_WORLD.rank == 0:
        stepsize_rel = abs(xnorm - _prev_xnorm) / xnorm if iter > 0 else float("inf")
        if iter == 0:
            relative_residual = float("inf")
        else:
            relative_residual = rnorm / _residual0

        dolfinx.log.log(
            dolfinx.log.LogLevel.INFO,
            f"SNES {iter=} ; {rnorm=:.5e} ({atol=}) ; {relative_residual=:.5e} ({rtol=}) ; {stepsize_rel=:.5e} ({stol=:.5e})",  # noqa: E501
        )

    # Update previous xnorm
    _prev_xnorm = xnorm


def KSPMonitor(ksp, iter, rnorm):
    dolfinx.log.log(dolfinx.log.LogLevel.DEBUG, f"KSP {iter=}, {_residual0=:.5e}")
    if MPI.COMM_WORLD.rank == 0:
        dolfinx.log.log(dolfinx.log.LogLevel.DEBUG, f"KSP {iter=} {rnorm=:.5e}")


_solver_prefix_counter = itertools.count()


def unique_solver_prefix() -> str:
    """Return a PETSc options prefix that no other FESTIM solver uses.

    Problems are created collectively, so every MPI rank draws the same number.
    """
    return f"festim_solver_{next(_solver_prefix_counter)}_"


def _delete_petsc_options(prefix: str, keys: list[str]):
    if PETSc.Sys.isFinalized():
        return
    opts = PETSc.Options()
    for k in keys:
        del opts[f"{prefix}{k}"]


def keep_petsc_options(solver, petsc_options: dict[str, Any]):
    """Keep ``petsc_options`` in the PETSc options database while ``solver`` lives.

    ``dolfinx.fem.petsc.NonlinearProblem`` removes its options from the global
    database right after ``SNESSetFromOptions``. PETSc reads nested options such as
    ``sub_pc_type`` (bjacobi/ASM), ``fieldsplit_*`` or ``mg_levels_*`` later, when
    the preconditioner is set up during the first solve, so they would otherwise be
    silently ignored. The options are put back under the solver's own prefix, which
    is unique per FESTIM solver (see :func:`unique_solver_prefix`) so they cannot
    leak into another problem, and removed when the solver is garbage collected
    (https://gitlab.com/petsc/petsc/-/issues/1201).

    Args:
        solver: the ``dolfinx.fem.petsc.NonlinearProblem`` built with
            ``petsc_options``.
        petsc_options: the options passed to the solver.
    """
    prefix = solver.solver.getOptionsPrefix()
    opts = PETSc.Options()
    for k, v in petsc_options.items():
        opts[f"{prefix}{k}"] = v
    # Also runs at interpreter exit (before PETSc is finalized), so PETSc does not
    # report the options as unused.
    weakref.finalize(solver, _delete_petsc_options, prefix, list(petsc_options.keys()))
