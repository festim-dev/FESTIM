import gc

from mpi4py import MPI
from petsc4py import PETSc

import dolfinx
import numpy as np
import pytest
import ufl

import festim as F

from .test_multi_mat_penalty import generate_mesh
from .tools import error_L2


def test_petsc_options():
    if not PETSc.Sys().hasExternalPackage("mumps"):
        pytest.skip("MUMPS is required to test MUMPS-specific PETSc options")

    my_model = F.HydrogenTransportProblem(
        petsc_options={
            "ksp_type": "preonly",
            "pc_type": "lu",
            "pc_factor_mat_solver_type": "mumps",
            "coucoucou": 3,
        }
    )

    tungsten = F.Material(D_0=1, E_D=0, K_S_0=1, E_K_S=0)

    my_model.mesh = F.Mesh1D(vertices=np.linspace(0, 1, num=100))
    vol1 = F.VolumeSubdomain1D(id=1, material=tungsten, borders=[0, 1])
    surface1 = F.SurfaceSubdomain1D(id=4, x=0)
    surface2 = F.SurfaceSubdomain1D(id=5, x=1)

    my_model.subdomains = [vol1, surface1, surface2]

    mobile = F.Species(name="H", mobile=True)

    my_model.species = [mobile]

    my_model.temperature = 600

    my_model.boundary_conditions = [
        F.FixedConcentrationBC(subdomain=surface1, species=mobile, value=1),
        F.FixedConcentrationBC(subdomain=surface2, species=mobile, value=0),
    ]

    my_model.settings = F.Settings(atol=1e-6, rtol=1e-6, transient=False)

    my_model.initialise()
    my_model.run()


def _1d_model(petsc_options):
    model = F.HydrogenTransportProblem(petsc_options=petsc_options)
    model.mesh = F.Mesh1D(vertices=np.linspace(0, 1, num=50))
    material = F.Material(D_0=1, E_D=0)
    vol = F.VolumeSubdomain1D(id=1, material=material, borders=[0, 1])
    left = F.SurfaceSubdomain1D(id=1, x=0)
    right = F.SurfaceSubdomain1D(id=2, x=1)
    model.subdomains = [vol, left, right]
    H = F.Species("H")
    model.species = [H]
    model.temperature = 600
    model.boundary_conditions = [
        F.FixedConcentrationBC(subdomain=left, species=H, value=1),
        F.FixedConcentrationBC(subdomain=right, species=H, value=0),
    ]
    model.settings = F.Settings(atol=1e-10, rtol=1e-10, transient=False)
    return model


def _sub_pc_types(model):
    pc = model.solver.solver.getKSP().getPC()
    return {ksp.getPC().getType() for ksp in pc.getBJacobiSubKSP()}


def _bjacobi_options(sub_pc_type):
    return {"ksp_type": "gmres", "pc_type": "bjacobi", "sub_pc_type": sub_pc_type}


@pytest.mark.parametrize("sub_pc_type", ["jacobi", "sor"])
def test_nested_petsc_options_are_applied(sub_pc_type):
    """Nested options (here ``sub_pc_type``) are only read by PETSc when the
    preconditioner is set up during the first solve; they must not be removed from
    the options database before that."""
    model = _1d_model(_bjacobi_options(sub_pc_type))
    model.initialise()
    model.run()

    assert _sub_pc_types(model) == {sub_pc_type}


def test_nested_petsc_options_are_applied_discontinuous():
    mesh, mt, ct = generate_mesh(10)

    model = F.HydrogenTransportProblemDiscontinuous(
        petsc_options=_bjacobi_options("jacobi")
    )
    model.mesh = F.Mesh(mesh)
    model.volume_meshtags = ct
    model.facet_meshtags = mt
    material_bottom = F.Material(D_0=1, E_D=0, K_S_0=2.0, E_K_S=0)
    material_top = F.Material(D_0=1, E_D=0, K_S_0=4.0, E_K_S=0)
    top_domain = F.VolumeSubdomain(4, material=material_top)
    bottom_domain = F.VolumeSubdomain(3, material=material_bottom)
    top_surface = F.SurfaceSubdomain(id=1)
    bottom_surface = F.SurfaceSubdomain(id=2)
    model.subdomains = [bottom_domain, top_domain, top_surface, bottom_surface]
    model.interfaces = [F.Interface(5, (bottom_domain, top_domain))]
    H = F.Species("H", mobile=True, subdomains=[bottom_domain, top_domain])
    model.species = [H]
    model.boundary_conditions = [
        F.FixedConcentrationBC(top_surface, value=1.0, species=H),
        F.FixedConcentrationBC(bottom_surface, value=0.0, species=H),
    ]
    model.temperature = 300
    model.settings = F.Settings(atol=1e-10, rtol=1e-10, transient=False)

    model.initialise()
    model.run()

    assert _sub_pc_types(model) == {"jacobi"}


def test_petsc_options_do_not_leak_between_problems():
    """Two problems initialised before either is solved each keep their own
    options (e.g. the coupled heat transfer / hydrogen transport problem)."""
    model_a = _1d_model(_bjacobi_options("jacobi"))
    model_b = _1d_model(_bjacobi_options("sor"))
    model_a.initialise()
    model_b.initialise()
    model_a.run()
    model_b.run()

    assert _sub_pc_types(model_a) == {"jacobi"}
    assert _sub_pc_types(model_b) == {"sor"}


def test_petsc_options_removed_when_solver_is_deleted():
    model = _1d_model(_bjacobi_options("jacobi"))
    model.initialise()
    prefix = model.solver.solver.getOptionsPrefix()
    opts = PETSc.Options()
    assert opts.hasName(f"{prefix}sub_pc_type")

    del model
    gc.collect()

    assert not opts.hasName(f"{prefix}sub_pc_type")
    assert not opts.hasName(f"{prefix}pc_type")


@pytest.mark.parametrize(
    "petsc_options",
    [
        {"ksp_type": "gmres", "pc_type": "ilu"},
        {"ksp_type": "cg", "pc_type": "icc"},
    ],
)
def test_incomplete_factorisations_do_not_need_a_solver_type(petsc_options):
    """The default factorisation package (MUMPS) belongs to the default LU: asking
    for ILU or ICC alone must not fail with 'MatSolverType mumps does not support
    factorization type ILU'."""
    if MPI.COMM_WORLD.size > 1:
        pytest.skip("PETSc's ILU and ICC are serial")
    reference = _1d_model(None)
    reference.initialise()
    reference.run()
    model = _1d_model(petsc_options)
    model.initialise()
    model.run()

    assert model.solver.solver.getKSP().getPC().getType() == petsc_options["pc_type"]
    assert np.allclose(model.u.x.array, reference.u.x.array, atol=1e-8)


@pytest.mark.parametrize(
    "petsc_options, expected",
    [
        (None, True),
        ({"pc_type": "lu"}, True),
        ({"pc_type": "cholesky"}, True),
        ({"ksp_type": "gmres"}, True),
        ({"pc_type": "ilu"}, False),
        ({"pc_type": "hypre"}, False),
        ({"pc_type": "ilu", "pc_factor_mat_solver_type": "petsc"}, True),
    ],
)
def test_default_factor_solver_type_only_kept_for_direct_solves(
    petsc_options, expected
):
    model = _1d_model(petsc_options)
    options = model.get_petsc_options()
    assert ("pc_factor_mat_solver_type" in options) == expected
    if petsc_options and "pc_factor_mat_solver_type" in petsc_options:
        assert options["pc_factor_mat_solver_type"] == "petsc"


def test_options_still_applied_after_a_failed_solver_setup():
    """A solver whose setup fails must not leave its options prefix pushed on the
    global options database, which would make every later problem in the same
    process silently ignore its options."""
    if not PETSc.Sys().hasExternalPackage("mumps"):
        pytest.skip("needs MUMPS to build an invalid option combination")
    broken = _1d_model({"pc_type": "ilu", "pc_factor_mat_solver_type": "mumps"})
    with pytest.raises(PETSc.Error):
        broken.initialise()

    model = _1d_model(_bjacobi_options("jacobi"))
    model.initialise()
    model.run()

    assert _sub_pc_types(model) == {"jacobi"}
    opts = PETSc.Options()
    opts["festim_test_probe"] = 1
    assert opts.hasName("festim_test_probe"), "an options prefix is still pushed"
    del opts["festim_test_probe"]


def test_D_global_on_2d_mesh():
    """Test that the D_global is defined correctly on a 2D mesh with two different
    materials.

    The D_global should be defined as a piecewise constant function with two different
    values, one for each material.
    """
    mesh, mt, ct = generate_mesh(20)

    my_model = F.HydrogenTransportProblem()
    my_model.mesh = F.Mesh(mesh)
    my_model.volume_meshtags = ct
    my_model.facet_meshtags = mt

    material_top = F.Material(D_0=5.0, E_D=0)
    material_bottom = F.Material(D_0=1.0, E_D=0)

    top_domain = F.VolumeSubdomain(4, material=material_top)
    bottom_domain = F.VolumeSubdomain(3, material=material_bottom)

    top_surface = F.SurfaceSubdomain(id=1)
    bottom_surface = F.SurfaceSubdomain(id=2)
    my_model.subdomains = [
        bottom_domain,
        top_domain,
        top_surface,
        bottom_surface,
    ]

    H = F.Species("H", mobile=True)
    my_model.species = [H]

    my_model.boundary_conditions = []

    my_model.temperature = 500.0

    my_model.settings = F.Settings(atol=1e-10, rtol=1e-10, transient=False)

    my_model.initialise()

    # run

    D, _ = my_model.define_D_global(species=H)

    # test that there are two values in D
    assert len(np.unique(D.x.array[:])) == 2


@pytest.mark.parametrize(
    "species",
    [
        [F.Species("H", mobile=True)],
        [F.Species("H", mobile=True), F.Species("D", mobile=True)],
    ],
)
def test_min_max_vol_on_2d_mesh(species):
    """Added test that catches bug #908."""
    mesh, mt, ct = generate_mesh(10)

    my_model = F.HydrogenTransportProblem()
    my_model.mesh = F.Mesh(mesh)
    my_model.volume_meshtags = ct
    my_model.facet_meshtags = mt

    material_bottom = F.Material(D_0=1, E_D=0, K_S_0=1, E_K_S=0)
    material_top = F.Material(D_0=1, E_D=0, K_S_0=1, E_K_S=0)

    top_domain = F.VolumeSubdomain(4, material=material_top)
    bottom_domain = F.VolumeSubdomain(3, material=material_bottom)

    top_surface = F.SurfaceSubdomain(id=1)
    bottom_surface = F.SurfaceSubdomain(id=2)
    my_model.subdomains = [
        bottom_domain,
        top_domain,
        top_surface,
        bottom_surface,
    ]

    H = species[0]

    my_model.species = species

    my_model.boundary_conditions = [
        F.FixedConcentrationBC(top_surface, value=1, species=H),
        F.FixedConcentrationBC(bottom_surface, value=0, species=H),
    ]

    my_model.temperature = 500.0

    my_model.settings = F.Settings(atol=1e-10, rtol=1e-10, transient=False)
    max_top = F.MaximumVolume(field=H, volume=top_domain)
    max_bottom = F.MaximumVolume(field=H, volume=bottom_domain)
    max_top_boundary = F.MaximumSurface(field=H, surface=top_surface)
    max_bottom_boundary = F.MaximumSurface(field=H, surface=bottom_surface)
    min_top = F.MinimumVolume(field=H, volume=top_domain)
    min_bottom = F.MinimumVolume(field=H, volume=bottom_domain)
    min_top_boundary = F.MinimumSurface(field=H, surface=top_surface)
    min_bottom_boundary = F.MinimumSurface(field=H, surface=bottom_surface)
    my_model.exports = [
        max_top,
        max_bottom,
        max_top_boundary,
        max_bottom_boundary,
        min_top,
        min_bottom,
        min_top_boundary,
        min_bottom_boundary,
    ]
    if len(species) == 2:
        my_model.boundary_conditions.append(
            F.FixedConcentrationBC(top_surface, value=0, species=species[1])
        )
        my_model.boundary_conditions.append(
            F.FixedConcentrationBC(bottom_surface, value=1, species=species[1])
        )
        my_model.exports += [
            F.MaximumVolume(field=species[1], volume=top_domain),
            F.MaximumVolume(field=species[1], volume=bottom_domain),
            F.MaximumSurface(field=species[1], surface=top_surface),
            F.MaximumSurface(field=species[1], surface=bottom_surface),
            F.MinimumVolume(field=species[1], volume=top_domain),
            F.MinimumVolume(field=species[1], volume=bottom_domain),
            F.MinimumSurface(field=species[1], surface=top_surface),
            F.MinimumSurface(field=species[1], surface=bottom_surface),
        ]

    my_model.initialise()
    my_model.run()

    assert max_top.value != max_bottom.value
    assert max_top_boundary.value != max_bottom_boundary.value
    assert min_top.value != min_bottom.value
    assert min_top_boundary.value != min_bottom_boundary.value

    if len(species) == 2:
        assert my_model.exports[-1].value != my_model.exports[-2].value
        assert my_model.exports[-1].value != min_bottom_boundary.value


def test_temp_dependent_bc_mixed_domain_temperature_as_function():
    """Test to catch bug 986."""
    mesh, mt, ct = generate_mesh(8)

    V = dolfinx.fem.functionspace(mesh, ("Lagrange", 1))
    T = dolfinx.fem.Function(V)
    T.interpolate(lambda x: 800.0 + 100 * x[0] + x[1])

    my_model = F.HydrogenTransportProblemDiscontinuous()
    my_model.mesh = F.Mesh(mesh)
    my_model.volume_meshtags = ct
    my_model.facet_meshtags = mt

    material_top = F.Material(D_0=1, E_D=0, K_S_0=1, E_K_S=0)
    material_bottom = F.Material(D_0=1, E_D=0, K_S_0=1, E_K_S=0)

    top_domain = F.VolumeSubdomain(4, material=material_top)
    bottom_domain = F.VolumeSubdomain(3, material=material_bottom)

    top_surface = F.SurfaceSubdomain(id=1)
    bottom_surface = F.SurfaceSubdomain(id=2)
    my_model.subdomains = [
        bottom_domain,
        top_domain,
        top_surface,
        bottom_surface,
    ]

    H = F.Species("H", mobile=True, subdomains=[bottom_domain, top_domain])

    my_model.species = [H]

    my_model.boundary_conditions = [
        F.FixedConcentrationBC(top_surface, value=lambda T: 2 * T, species=H),
        F.FixedConcentrationBC(bottom_surface, value=0, species=H),
    ]

    my_model.temperature = T

    my_model.settings = F.Settings(atol=1e-10, rtol=1e-10, transient=False)

    my_model.initialise()
    my_model.run()

    expected_value = 2 * T.x.array[:].max()
    computed_value = (
        H.subdomain_to_post_processing_solution[top_domain].x.array[:].max()
    )
    assert np.isclose(computed_value, expected_value)


def test_del():
    """Test that deleting a model with exports works fine (no segfault)"""
    my_model = F.HydrogenTransportProblemDiscontinuous()
    H = F.Species("H")
    my_model.exports = [F.VTXSpeciesExport(filename="h.bp", field=H)]

    my_model.__del__()


def test_multispecies_with_immobile():
    """Test to catch bug 1036, that the diffusion coefficent for a non-mobile species is
    not requested in the dict given to material."""

    my_model = F.HydrogenTransportProblem()
    my_model.mesh = F.Mesh1D(vertices=np.linspace(0, 1, num=50))

    H = F.Species("H")
    D = F.Species("D")
    trap = F.Species("trap", mobile=False)
    trapping_site = F.ImplicitSpecies(n=100, others=[H])
    my_model.species = [H, trap]

    my_mat = F.Material(
        D_0={H: 1, D: 1},
        E_D={H: 0, D: 0},
    )
    vol = F.VolumeSubdomain1D(id=1, borders=[0, 1], material=my_mat)
    my_model.subdomains = [vol]

    my_model.reactions = [
        F.ArrheniusReaction(
            reactant=[H, trapping_site],
            k_0=1,
            E_k=0,
            p_0=1,
            E_p=0,
            product=[trap],
            volume=vol,
        )
    ]

    my_model.temperature = 500

    my_model.settings = F.Settings(transient=False, atol=1e-10, rtol=1e-10)

    my_model.initialise()


def test_implicit_species_bug_reaction():
    """This test catches the bug described in issue #1084."""
    tungsten = F.Material(
        D_0=1,
        E_D=0,
        K_S_0=1,
        E_K_S=0,
    )

    W_volume = F.VolumeSubdomain1D(id=6, borders=[0, 1], material=tungsten)

    my_model = F.HydrogenTransportProblemDiscontinuous()
    my_model.mesh = F.Mesh1D(np.linspace(0, 1, 100))

    my_model.subdomains = [W_volume]

    Deuterium = F.Species("D", subdomains=my_model.volume_subdomains)
    trapped_T = F.Species(
        "T_trapped", mobile=False, subdomains=my_model.volume_subdomains
    )

    empty_traps = F.ImplicitSpecies(n=1, others=[trapped_T], name="implicit_species")

    my_model.species = [trapped_T, Deuterium]

    my_model.reactions = [
        F.ArrheniusReaction(
            reactant=[empty_traps, Deuterium],
            product=[],
            k_0=1,
            E_k=0,
            volume=W_volume,
        ),
    ]

    my_model.temperature = 300

    my_model.settings = F.Settings(
        transient=False,
        atol=1e-8,
        rtol=1e-10,
    )

    my_model.initialise()
    my_model.run()


def test_timesteps():
    """Test that the timesteps are correctly saved in the model."""
    my_model = F.HydrogenTransportProblem()
    my_model.mesh = F.Mesh1D(vertices=np.linspace(0, 1, num=50))

    H = F.Species("H")
    my_model.species = [H]

    my_mat = F.Material(D_0=1, E_D=0)
    vol = F.VolumeSubdomain1D(id=1, borders=[0, 1], material=my_mat)
    my_model.subdomains = [vol]

    my_model.temperature = 500

    my_model.settings = F.Settings(
        transient=True, atol=1e-10, rtol=1e-10, final_time=10, stepsize=1
    )

    my_model.initialise()
    my_model.run()

    expected_timesteps = np.linspace(0, 10, num=10, endpoint=False)
    assert np.allclose(my_model.timesteps, expected_timesteps)


def test_sub_temperature_as_function_mixed_domain_not_updated():

    my_model = F.HydrogenTransportProblemDiscontinuous()

    n = 8
    mesh = dolfinx.mesh.create_unit_square(MPI.COMM_WORLD, n, n)
    my_model.mesh = F.Mesh(mesh)

    surface_1 = F.SurfaceSubdomain(id=1)

    material_1 = F.Material(D_0=1, E_D=0, name="material_1")
    volume_1 = F.VolumeSubdomain(id=2, material=material_1)

    my_model.subdomains = [surface_1, volume_1]

    H = F.Species(name="H", subdomains=my_model.volume_subdomains)
    my_model.species = [H]

    my_model.boundary_conditions = [
        F.FixedConcentrationBC(species=H, subdomain=surface_1, value=lambda T: 2 * T)
    ]

    my_model.temperature = lambda t, x: 1 + x[0] + x[1] + t

    my_model.settings = F.Settings(final_time=1, atol=1e-9, rtol=1e-9, stepsize=0.1)

    avg_surf = F.AverageSurface(field=H, surface=surface_1)
    my_model.exports = [avg_surf]

    my_model.initialise()
    my_model.run()

    assert not np.allclose(avg_surf.data, 4.0)


@pytest.mark.parametrize(
    "model_class", [F.HydrogenTransportProblem, F.HydrogenTransportProblemDiscontinuous]
)
def test_MMS_weak_dirichlet(
    model_class: type[F.HydrogenTransportProblem]
    | type[F.HydrogenTransportProblemDiscontinuous],
):
    """
    MMS test with one mobile species at steady state, with Dirichlet BCs enforced
    weakly.
    """

    def u_exact(mod):
        return lambda x: 1 + mod.sin(2 * mod.pi * x[0]) + mod.cos(2 * mod.pi * x[1])

    H_analytical_ufl = u_exact(ufl)
    H_analytical_np = u_exact(np)

    mesh = dolfinx.mesh.create_unit_square(MPI.COMM_WORLD, 50, 50)

    V = dolfinx.fem.functionspace(mesh, ("Lagrange", 1))
    T = dolfinx.fem.Function(V)

    D_0 = 1
    E_D = 0.1

    def T_expr(x):
        return 500 + 100 * x[0]

    T.interpolate(T_expr)
    D = D_0 * ufl.exp(-E_D / (F.k_B * T))

    my_model = model_class()
    my_model.mesh = F.Mesh(mesh=mesh)

    my_mat = F.Material(name="mat", D_0=D_0, E_D=E_D)
    vol = F.VolumeSubdomain(id=1, material=my_mat)
    left = F.SurfaceSubdomain(id=1, locator=lambda x: np.isclose(x[0], 0))
    right = F.SurfaceSubdomain(id=2, locator=lambda x: np.isclose(x[0], 1))
    my_model.subdomains = [vol, left, right]

    H = F.Species("H")
    H2 = F.Species("D")
    my_model.species = [H, H2]

    if isinstance(my_model, F.HydrogenTransportProblemDiscontinuous):
        H.subdomains = [vol]
        H2.subdomains = [vol]

    my_model.temperature = T_expr

    my_model.boundary_conditions = [
        F.FixedConcentrationBC(
            subdomain=left,
            value=H_analytical_ufl,
            species=H,
            enforce_weakly=True,
            penalty=300,
        ),
        F.FixedConcentrationBC(
            subdomain=right,
            value=H_analytical_ufl,
            species=H,
            enforce_weakly=True,
            penalty=300,
        ),
    ]

    x = ufl.SpatialCoordinate(mesh)
    f = -ufl.div(D * ufl.grad(H_analytical_ufl(x)))
    my_model.sources = [F.ParticleSource(value=f, volume=vol, species=H)]

    my_model.settings = F.Settings(atol=1e-10, rtol=1e-10, transient=False)

    my_model.initialise()
    my_model.run()

    if isinstance(my_model, F.HydrogenTransportProblemDiscontinuous):
        H_computed = H.subdomain_to_post_processing_solution[vol]
    else:
        H_computed = H.post_processing_solution

    L2_error = error_L2(H_computed, H_analytical_np)

    assert L2_error < 2e-3


def solve_weak_dirichlet_mms(
    N: int,
    D_0: float,
    penalty: float,
    model_class: type[F.HydrogenTransportProblem] = F.HydrogenTransportProblem,
) -> float:
    """Solves a 1D steady-state MMS problem with both Dirichlet BCs enforced weakly
    and returns the L2 error.

    Args:
        N: the number of cells of the mesh
        D_0: the pre-exponential factor of the diffusion coefficient
        penalty: the Nitsche penalty parameter
        model_class: the problem class to use

    Returns:
        the L2 error of the computed concentration
    """

    def u_exact(mod):
        return lambda x: 1 + mod.sin(2 * mod.pi * x[0])

    H_analytical_ufl = u_exact(ufl)
    H_analytical_np = u_exact(np)

    my_mesh = F.Mesh1D(np.linspace(0, 1, N + 1))
    x = ufl.SpatialCoordinate(my_mesh.mesh)

    my_model = model_class()
    my_model.mesh = my_mesh

    my_mat = F.Material(name="mat", D_0=D_0, E_D=0)
    vol = F.VolumeSubdomain1D(id=1, borders=[0, 1], material=my_mat)
    left = F.SurfaceSubdomain1D(id=1, x=0)
    right = F.SurfaceSubdomain1D(id=2, x=1)
    my_model.subdomains = [vol, left, right]

    H = F.Species("H")
    my_model.species = [H]
    if isinstance(my_model, F.HydrogenTransportProblemDiscontinuous):
        H.subdomains = [vol]

    my_model.temperature = 500

    my_model.boundary_conditions = [
        F.FixedConcentrationBC(
            subdomain=surf,
            value=H_analytical_ufl,
            species=H,
            enforce_weakly=True,
            penalty=penalty,
        )
        for surf in (left, right)
    ]

    # E_D = 0 so D is exactly D_0
    f = -ufl.div(D_0 * ufl.grad(H_analytical_ufl(x)))
    my_model.sources = [F.ParticleSource(value=f, volume=vol, species=H)]

    my_model.settings = F.Settings(atol=1e-12, rtol=1e-12, transient=False)

    my_model.initialise()
    my_model.run()

    if isinstance(my_model, F.HydrogenTransportProblemDiscontinuous):
        H_computed = H.subdomain_to_post_processing_solution[vol]
    else:
        H_computed = H.post_processing_solution

    return error_L2(H_computed, H_analytical_np)


@pytest.mark.parametrize(
    "model_class", [F.HydrogenTransportProblem, F.HydrogenTransportProblemDiscontinuous]
)
@pytest.mark.parametrize("D_0", [1.0, 0.01])
def test_weak_dirichlet_convergence_rate(
    model_class: type[F.HydrogenTransportProblem]
    | type[F.HydrogenTransportProblemDiscontinuous],
    D_0: float,
):
    """The weakly enforced Dirichlet BC must be consistent, ie. converge at the
    optimal order 2 in L2 for P1 elements, for any diffusion coefficient.

    ``D_0 != 1`` is the case that matters: omitting D from the Nitsche consistency
    and symmetry terms leaves a scheme that is only consistent when D == 1, and drops
    this rate to ~0.85 at D_0 = 0.01.
    """
    mesh_sizes = [20, 40, 80, 160]
    errors = [
        solve_weak_dirichlet_mms(N=N, D_0=D_0, penalty=100, model_class=model_class)
        for N in mesh_sizes
    ]

    rates = np.log(np.array(errors[:-1]) / np.array(errors[1:])) / np.log(2)

    assert np.all(rates > 1.8), f"convergence rates {rates} are not close to 2"


@pytest.mark.parametrize(
    "model_class", [F.HydrogenTransportProblem, F.HydrogenTransportProblemDiscontinuous]
)
def test_weak_dirichlet_insensitive_to_penalty(
    model_class: type[F.HydrogenTransportProblem]
    | type[F.HydrogenTransportProblemDiscontinuous],
):
    """A consistent Nitsche scheme converges to the same solution regardless of the
    penalty value. With D missing from the consistency and symmetry terms, the error
    instead swings by more than an order of magnitude across these penalties.
    """
    errors = [
        solve_weak_dirichlet_mms(N=40, D_0=0.01, penalty=p, model_class=model_class)
        for p in (10, 100, 1000)
    ]

    assert np.max(errors) / np.min(errors) < 2, (
        f"errors {errors} depend too strongly on the penalty parameter"
    )


@pytest.mark.parametrize(
    "model_class", [F.HydrogenTransportProblem, F.HydrogenTransportProblemDiscontinuous]
)
def test_weak_dirichlet_penalty_is_dimensionless(
    model_class: type[F.HydrogenTransportProblem]
    | type[F.HydrogenTransportProblemDiscontinuous],
):
    """The Nitsche penalty scales as ``penalty * D / h``, so at a fixed ``penalty`` the
    discrete problem is D * (a fixed unit problem) and the error does not depend on the
    diffusion coefficient. This is what makes ``penalty`` a material-independent knob:
    a value tuned on one material stays valid on another.
    """
    errors = [
        solve_weak_dirichlet_mms(N=40, D_0=D_0, penalty=100, model_class=model_class)
        for D_0 in (1e2, 1.0, 1e-4, 1e-10)
    ]

    assert np.allclose(errors, errors[0], rtol=1e-8), (
        f"errors {errors} depend on the diffusion coefficient"
    )


@pytest.mark.parametrize(
    "model_class", [F.HydrogenTransportProblem, F.HydrogenTransportProblemDiscontinuous]
)
def test_custom_quantity_with_immobile_species(model_class):
    """
    Test that a CustomQuantity can be defined on an immobile species.
    See issue #1211
    """
    my_model = model_class()
    my_model.mesh = F.Mesh1D([1, 2, 3])

    mat = F.Material(D_0=1.0, E_D=0.0)

    vol = F.VolumeSubdomain1D(
        borders=[1, 3],
        id=1,
        material=mat,
    )

    my_model.subdomains = [vol]

    T = F.Species(name="T", mobile=False)
    T_mobile = F.Species(name="T_mobile", mobile=True)
    if isinstance(my_model, F.HydrogenTransportProblemDiscontinuous):
        T.subdomains = [vol]
        T_mobile.subdomains = [vol]

    my_model.species = [T, T_mobile]

    my_model.temperature = 300

    def quantity_expr(**kwargs):
        return 1

    outlet_total = F.CustomQuantity(
        expr=quantity_expr,
        subdomain=vol,
        title="Total T outlet rate",
    )

    my_model.exports = [outlet_total]

    my_model.settings = F.Settings(
        atol=1e8,
        rtol=1e-8,
        max_iterations=30,
        transient=False,
    )

    my_model.initialise()
    my_model.run()
