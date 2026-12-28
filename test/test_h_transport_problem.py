import mpi4py.MPI as MPI

import dolfinx.mesh
import numpy as np
import pytest
import tqdm.auto
import ufl
from dolfinx import default_scalar_type, fem

import festim as F

from .utils import evaluate_at_point

test_mesh = F.Mesh1D(vertices=np.array([0.0, 1.0, 2.0, 3.0, 4.0]))
x = ufl.SpatialCoordinate(test_mesh.mesh)
dummy_mat = F.Material(D_0=1, E_D=1, name="dummy_mat")


# TODO test all the methods in the class
@pytest.mark.parametrize(
    "value",
    [
        1,
        fem.Constant(test_mesh.mesh, default_scalar_type(1.0)),
        1.0,
        "coucou",
        lambda x: 2 * x[0],
    ],
)
def test_temperature_setter_type(value):
    """Test that the temperature type is correctly set."""
    my_model = F.HydrogenTransportProblem(
        mesh=test_mesh,
    )

    if not isinstance(value, (fem.Constant, int, float)):
        if callable(value):
            my_model.temperature = value
        else:
            with pytest.raises(TypeError):
                my_model.temperature = value


@pytest.mark.parametrize(
    "input, expected_value",
    [
        (1.0, False),
        (1, False),
        (lambda t: t, True),
        (lambda t: 1.0 + t, True),
        (lambda x: 1.0 + x[0], False),
        (lambda x, t: 1.0 + x[0] + t, True),
        (lambda x, t: ufl.conditional(ufl.lt(t, 1.0), 100.0 + x[0], 0.0), True),
    ],
)
def test_time_dependent_temperature_attribute(input, expected_value):
    """Test that the temperature_time_dependent attribute is correctly set."""

    my_model = F.HydrogenTransportProblem()
    my_model.temperature = input

    assert my_model.temperature_time_dependent is expected_value


def test_define_temperature_value_error_raised():
    """Test that a ValueError is raised when the temperature is None."""

    # BUILD
    my_model = F.HydrogenTransportProblem(mesh=test_mesh)

    my_model.temperature = None

    # TEST
    with pytest.raises(
        ValueError, match="the temperature attribute needs to be defined"
    ):
        my_model.define_temperature()


@pytest.mark.parametrize(
    "input, expected_type",
    [
        (1.0, fem.Constant),
        (1, fem.Constant),
        (fem.Constant(test_mesh.mesh, default_scalar_type(1.0)), fem.Constant),
        (lambda t: t, fem.Constant),
        (lambda t: 1.0 + t, fem.Constant),
        (lambda x: 1.0 + x[0], fem.Function),
        (lambda x, t: 1.0 + x[0] + t, fem.Function),
        (
            lambda x, t: ufl.conditional(ufl.lt(t, 1.0), 100.0 + x[0], 0.0),
            fem.Function,
        ),
        (lambda t: 100.0 if t < 1 else 0.0, fem.Constant),
    ],
)
def test_define_temperature(input, expected_type):
    """Test that the define_temperature method correctly sets the temperature_fenics
    attribute to either a fem.Constant or a fem.Function depending on the type of
    input."""

    # BUILD
    my_model = F.HydrogenTransportProblem(mesh=test_mesh)
    my_model.t = fem.Constant(test_mesh.mesh, 0.0)

    my_model.temperature = input

    # RUN
    my_model.define_temperature()

    # TEST
    assert isinstance(my_model.temperature_fenics, expected_type)


@pytest.mark.parametrize(
    "input",
    [
        lambda t: ufl.conditional(ufl.lt(t, 1.0), 1, 2),
        lambda t: 1 + ufl.conditional(ufl.lt(t, 1.0), 1, 2.0),
        lambda t: 2 * ufl.conditional(ufl.lt(t, 1.0), 1, 2.0),
        lambda t: 2 / ufl.conditional(ufl.lt(t, 1.0), 1, 2.0),
    ],
)
def test_define_temperature_error_if_ufl_conditional_t_only(input):
    """Test that a ValueError is raised when the temperature attribute is a callable of
    t only and contains a ufl conditional."""
    my_model = F.HydrogenTransportProblem(mesh=test_mesh)
    my_model.t = fem.Constant(test_mesh.mesh, 0.0)

    my_model.temperature = input

    with pytest.raises(
        ValueError,
        match=r"self.temperature should return a float or an int, not",
    ):
        my_model.define_temperature()


def test_iterate():
    """Test that the iterate method updates the solution and time correctly."""
    # BUILD
    my_model = F.HydrogenTransportProblem()

    my_model.settings = F.Settings(atol=1e-6, rtol=1e-6, final_time=10)
    my_model.settings.stepsize = 2.0

    my_model.progress_bar = tqdm.auto.tqdm(
        desc="Solving H transport problem",
        total=my_model.settings.final_time,
        unit_scale=True,
    )

    mesh = dolfinx.mesh.create_unit_square(MPI.COMM_WORLD, 10, 10)

    V = fem.functionspace(mesh, ("Lagrange", 1))
    my_model.u = fem.Function(V)
    my_model.u_n = fem.Function(V)
    my_model._dt = fem.Constant(mesh, 2.0)
    v = ufl.TestFunction(V)

    source_value = 2.0
    form = (
        my_model.u - my_model.u_n
    ) / my_model.dt * v * ufl.dx - source_value * v * ufl.dx

    problem = fem.petsc.NonlinearProblem(
        form, my_model.u, bcs=[], petsc_options_prefix="festim_solver"
    )
    my_model.solver = problem

    my_model.t = fem.Constant(mesh, 0.0)

    for i in range(10):
        # RUN
        my_model.iterate()

        # TEST

        # check that t evolves
        expected_t_value = (i + 1) * float(my_model.dt)
        assert np.isclose(float(my_model.t), expected_t_value)

        # check that u and u_n are updated
        expected_u_value = (i + 1) * float(my_model.dt) * source_value
        assert np.all(np.isclose(my_model.u.x.array, expected_u_value))


@pytest.mark.parametrize(
    "T_function, expected_values",
    [
        (lambda t: t, [1.0, 2.0, 3.0]),
        (lambda t: 1.0 + t, [2.0, 3.0, 4.0]),
        (lambda x, t: 1.0 + x[0] + t, [6.0, 7.0, 8.0]),
        (
            lambda x, t: ufl.conditional(ufl.lt(t, 1.5), 100.0 + x[0], 0.0),
            [104.0, 0.0, 0.0],
        ),
    ],
)
def test_update_time_dependent_values_temperature(T_function, expected_values):
    """Test that different time-dependent callable functions for the temperature are
    updated at each time step and match an expected value."""

    # BUILD
    my_model = F.HydrogenTransportProblem(
        mesh=test_mesh,
    )
    my_model.t = fem.Constant(my_model.mesh.mesh, 0.0)
    dt = fem.Constant(test_mesh.mesh, 1.0)

    my_model.temperature = T_function

    my_model.define_temperature()

    for i in range(3):
        # RUN
        my_model.t.value += dt.value
        my_model.update_time_dependent_values()

        # TEST
        if isinstance(my_model.temperature_fenics, fem.Constant):
            computed_value = float(my_model.temperature_fenics)
            assert np.isclose(computed_value, expected_values[i])


def test_initialise_exports_find_species_with_one_field():
    """Test that a species can be found from the model species if given as a string."""

    # BUILD
    my_model = F.HydrogenTransportProblem(
        mesh=F.Mesh1D(vertices=np.array([0.0, 1.0, 2.0, 3.0, 4.0])),
        species=[F.Species("H"), F.Species("D")],
        temperature=1,
    )
    surf = F.SurfaceSubdomain1D(id=1, x=1)

    my_model.exports = [F.SurfaceFlux(field="J", surface=surf)]
    my_model.define_function_spaces()

    # TEST
    with pytest.raises(ValueError, match="Species J not found in list of species"):
        my_model.initialise_exports()


def test_define_D_global_different_temperatures():
    """Test that the D_global object is correctly defined when the temperature is
    different in the volume subdomains."""
    D_0, E_D = 1.5, 0.1
    my_mat = F.Material(D_0=D_0, E_D=E_D, name="my_mat")
    F.SurfaceSubdomain1D(id=1, x=0)
    H = F.Species("H")

    my_model = F.HydrogenTransportProblem(
        mesh=F.Mesh1D(np.linspace(0, 4, num=101)),
        subdomains=[
            F.VolumeSubdomain1D(id=1, borders=[0, 2], material=my_mat),
            F.VolumeSubdomain1D(id=2, borders=[2, 4], material=my_mat),
        ],
        species=[H],
        temperature=lambda x: 100.0 * x[0] + 50,
    )

    my_model.define_function_spaces()
    my_model.define_meshtags_and_measures()
    my_model.t = 1
    my_model.define_temperature()

    D_computed, _D_expr = my_model.define_D_global(H)

    computed_values = [
        evaluate_at_point(D_computed, 0.0),
        evaluate_at_point(D_computed, 4.0),
    ]

    D_analytical_left = D_0 * np.exp(-E_D / (F.k_B * 50))
    D_analytical_right = D_0 * np.exp(-E_D / (F.k_B * 450))

    expected_values = [D_analytical_left, D_analytical_right]

    assert np.isclose(computed_values, expected_values).all()


def test_define_D_global_different_materials():
    """Test that the D_global object is correctly defined when the material is different
    in the volume subdomains."""
    D_0_left, E_D_left = 1.0, 0.1
    D_0_right, E_D_right = 2.0, 0.2
    my_mat_L = F.Material(D_0=D_0_left, E_D=E_D_left, name="my_mat_L")
    my_mat_R = F.Material(D_0=D_0_right, E_D=E_D_right, name="my_mat_R")
    H = F.Species("H")

    my_model = F.HydrogenTransportProblem(
        mesh=F.Mesh1D(np.linspace(0, 4, num=101)),
        subdomains=[
            F.VolumeSubdomain1D(id=1, borders=[0, 2], material=my_mat_L),
            F.VolumeSubdomain1D(id=2, borders=[2, 4], material=my_mat_R),
        ],
        species=[H],
        temperature=500,
    )

    my_model.define_function_spaces()
    my_model.define_meshtags_and_measures()
    my_model.t = 0
    my_model.define_temperature()

    D_computed, _D_expr = my_model.define_D_global(H)

    computed_values = [
        evaluate_at_point(D_computed, 0.0),
        evaluate_at_point(D_computed, 4.0),
    ]

    D_expected_left = D_0_left * np.exp(-E_D_left / (F.k_B * my_model.temperature))
    D_expected_right = D_0_right * np.exp(-E_D_right / (F.k_B * my_model.temperature))

    expected_values = [D_expected_left, D_expected_right]

    assert np.isclose(computed_values, expected_values).all()


@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("scalar_left", [True, False], ids=["mixed", "tensors"])
@pytest.mark.parametrize("reverse_subdomains", [False, True])
def test_legacy_global_diffusivity_preserves_material_tensors(
    dim, scalar_left, reverse_subdomains
):
    """The legacy export field preserves tensor components and scalar promotion."""
    if dim == 2:
        mesh = dolfinx.mesh.create_unit_square(MPI.COMM_WORLD, 4, 2)
    else:
        mesh = dolfinx.mesh.create_unit_cube(MPI.COMM_WORLD, 4, 2, 2)
    temperature = fem.Constant(mesh, default_scalar_type(400.0))
    left_tensor = 2.0 * np.eye(dim)
    left_tensor[0, 1] = left_tensor[1, 0] = 0.2
    left_prefactor = 2.0 if scalar_left else left_tensor
    right_prefactor = np.diag(np.arange(1.0, dim + 1.0))
    right_prefactor[0, 1] = right_prefactor[1, 0] = 0.5
    volumes = [
        F.VolumeSubdomain(
            id=1,
            material=F.Material(D_0=left_prefactor, E_D=0.1),
            locator=lambda x: x[0] <= 0.5 + 1e-14,
        ),
        F.VolumeSubdomain(
            id=2,
            material=F.Material(D_0=right_prefactor, E_D=0.2),
            locator=lambda x: x[0] >= 0.5 - 1e-14,
        ),
    ]
    if reverse_subdomains:
        volumes.reverse()
    c = F.Species("c")
    model = F.HydrogenTransportProblem(
        mesh=F.Mesh(mesh), subdomains=volumes, species=[c], temperature=temperature
    )
    model.define_function_spaces()
    model.define_meshtags_and_measures()
    model.define_temperature()
    D, expression = model.define_D_global(c)
    assert D.ufl_shape == (dim, dim)
    for value in [400.0, 800.0]:
        temperature.value = value
        D.interpolate(expression)
        D.x.scatter_forward()
        for volume_id, prefactor, energy in [
            (1, 2.0 * np.eye(dim) if scalar_left else left_tensor, 0.1),
            (2, right_prefactor, 0.2),
        ]:
            expected = ufl.as_matrix(prefactor * np.exp(-energy / (F.k_B * value)))
            error = fem.assemble_scalar(
                fem.form(ufl.inner(D - expected, D - expected) * model.dx(volume_id))
            )
            assert mesh.comm.allreduce(error, op=MPI.SUM) < 1e-24


@pytest.mark.parametrize("container", [list, tuple, np.asarray])
def test_legacy_global_diffusivity_converts_numeric_matrix(container):
    """A direct numeric tensor remains unchanged in the legacy export coefficient."""
    mesh = dolfinx.mesh.create_unit_square(MPI.COMM_WORLD, 2, 2)
    expected = np.array([[3.0, 0.4], [0.4, 1.0]])
    volume = F.VolumeSubdomain(
        id=1,
        material=F.Material(D=container(expected.tolist())),
        locator=lambda x: np.full_like(x[0], True, dtype=bool),
    )
    c = F.Species("c")
    model = F.HydrogenTransportProblem(
        mesh=F.Mesh(mesh), subdomains=[volume], species=[c]
    )
    D, expression = model.define_D_global(c)
    assert isinstance(D, fem.Constant)
    assert D.ufl_shape == (2, 2)
    np.testing.assert_allclose(D.value, expected)
    assert expression is None


def test_legacy_global_diffusivity_rejects_tensor_dimension_mismatch():
    """The legacy global field rejects tensors incompatible with its mesh."""
    mesh = dolfinx.mesh.create_unit_square(MPI.COMM_WORLD, 2, 2)
    volume = F.VolumeSubdomain(
        id=1,
        material=F.Material(D_0=np.eye(3), E_D=0.0),
        locator=lambda x: np.full_like(x[0], True, dtype=bool),
    )
    c = F.Species("c")
    model = F.HydrogenTransportProblem(
        mesh=F.Mesh(mesh), subdomains=[volume], species=[c], temperature=500.0
    )
    model.define_function_spaces()
    model.define_meshtags_and_measures()
    model.define_temperature()
    with pytest.raises(ValueError, match=r"D_0 tensor must have shape \(2, 2\)"):
        model.define_D_global(c)


@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("scalar_left", [True, False], ids=["mixed", "tensors"])
@pytest.mark.parametrize("reverse_subdomains", [False, True])
def test_discontinuous_diffusion_coefficient_materials(
    dim, scalar_left, reverse_subdomains
):
    """Each material's scalar or tensor coefficient follows its Arrhenius law."""
    if dim == 2:
        mesh = dolfinx.mesh.create_unit_square(MPI.COMM_WORLD, 4, 2)
    else:
        mesh = dolfinx.mesh.create_unit_cube(MPI.COMM_WORLD, 4, 2, 2)
    T = fem.Constant(mesh, default_scalar_type(400.0))
    left_tensor = 2.0 * np.eye(dim)
    left_tensor[0, 1] = left_tensor[1, 0] = 0.2
    left_prefactor = 2.0 if scalar_left else left_tensor
    right_prefactor = np.diag(np.arange(1.0, dim + 1.0))
    right_prefactor[0, 1] = right_prefactor[1, 0] = 0.5
    E_left, E_right = 0.1, 0.2
    volumes = [
        F.VolumeSubdomain(
            id=1,
            material=F.Material(D_0=left_prefactor, E_D=E_left),
            locator=lambda x: x[0] <= 0.5 + 1e-14,
        ),
        F.VolumeSubdomain(
            id=2,
            material=F.Material(D_0=right_prefactor, E_D=E_right),
            locator=lambda x: x[0] >= 0.5 - 1e-14,
        ),
    ]
    if reverse_subdomains:
        volumes.reverse()
    c = F.Species("c", subdomains=volumes)
    model = F.HydrogenTransportProblemDiscontinuous(
        mesh=F.Mesh(mesh),
        subdomains=volumes,
        species=[c],
        temperature=T,
        settings=F.Settings(atol=1e-12, rtol=1e-12, transient=False),
    )
    model.show_progress_bar = False
    model.initialise()
    coefficients = {
        volume: model.diffusion_coefficient(volume, c) for volume in volumes
    }
    expected_materials = {
        1: (left_prefactor, E_left),
        2: (right_prefactor, E_right),
    }
    for temperature in [400.0, 800.0]:
        T.value = temperature
        for volume, D in coefficients.items():
            prefactor, energy = expected_materials[volume.id]
            value = prefactor * np.exp(-energy / (F.k_B * temperature))
            if np.ndim(prefactor) == 0:
                assert D.ufl_shape == ()
                expected = ufl.as_ufl(value)
            else:
                assert D.ufl_shape == (dim, dim)
                expected = ufl.as_matrix(value)
            error = fem.assemble_scalar(
                fem.form(ufl.inner(D - expected, D - expected) * model.dx(volume.id))
            )
            assert mesh.comm.allreduce(error, op=MPI.SUM) < 1e-24


def test_discontinuous_rejects_tensor_dimension_mismatch():
    mesh = dolfinx.mesh.create_unit_square(MPI.COMM_WORLD, 2, 2)
    volume = F.VolumeSubdomain(
        id=1,
        material=F.Material(D_0=np.eye(3), E_D=0.0),
        locator=lambda x: np.full_like(x[0], True, dtype=bool),
    )
    c = F.Species("c", subdomains=[volume])
    model = F.HydrogenTransportProblemDiscontinuous(
        mesh=F.Mesh(mesh),
        subdomains=[volume],
        species=[c],
        temperature=500.0,
        settings=F.Settings(atol=1e-12, rtol=1e-12, transient=False),
    )
    with pytest.raises(ValueError, match="Dimension mismatch"):
        model.initialise()


def test_discontinuous_rejects_symbolic_array_entries():
    """Initialization must not freeze symbolic prefactors into numeric values."""
    mesh = dolfinx.mesh.create_unit_square(MPI.COMM_WORLD, 2, 2)
    T = fem.Constant(mesh, dolfinx.default_scalar_type(400.0))
    volume = F.VolumeSubdomain(
        id=1,
        material=F.Material(D_0=[[T, 0.0], [0.0, 1.0]], E_D=0.0),
        locator=lambda x: np.full_like(x[0], True, dtype=bool),
    )
    c = F.Species("c", subdomains=[volume])
    model = F.HydrogenTransportProblemDiscontinuous(
        mesh=F.Mesh(mesh),
        subdomains=[volume],
        species=[c],
        temperature=T,
        settings=F.Settings(atol=1e-12, rtol=1e-12, transient=False),
    )
    with pytest.raises(TypeError, match="Symbolic array entries"):
        model.initialise()


def test_initialise_exports_multiple_exports_same_species():
    """Test that the diffusion coefficient within the D_global object function is the
    same for multiple exports of the same species, and that D_global object is only
    created once per species."""

    D_0, E_D = 1.5, 0.1
    my_mat = F.Material(D_0=D_0, E_D=E_D, name="my_mat")
    surf_1 = F.SurfaceSubdomain1D(id=1, x=0)
    surf_2 = F.SurfaceSubdomain1D(id=1, x=4)
    H = F.Species("H")

    my_model = F.HydrogenTransportProblem(
        mesh=F.Mesh1D(np.linspace(0, 4, num=101)),
        subdomains=[
            F.VolumeSubdomain1D(id=1, borders=[0, 2], material=my_mat),
            F.VolumeSubdomain1D(id=2, borders=[2, 4], material=my_mat),
        ],
        species=[H],
        temperature=500,
        exports=[
            F.SurfaceFlux(
                field=H,
                surface=surf_1,
            ),
            F.SurfaceFlux(
                field=H,
                surface=surf_2,
            ),
        ],
    )

    my_model.define_function_spaces()
    my_model.define_meshtags_and_measures()
    my_model.t = 0
    my_model.define_temperature()
    my_model.initialise_exports()

    Ds = [export.D for export in my_model.exports]

    assert Ds[0].x.array[0] == Ds[1].x.array[0]


def test_export_resets_quantities():
    """Test that the export.data and export.t are correctly reset every time a
    simulation is initiated."""
    my_mat = F.Material(D_0=1, E_D=0)
    H = F.Species("H")
    surf = F.SurfaceSubdomain1D(id=1, x=4)

    my_export = F.SurfaceFlux(
        field=H,
        surface=surf,
    )

    my_model = F.HydrogenTransportProblem(
        mesh=F.Mesh1D([0, 1, 2, 3, 4]),
        subdomains=[F.VolumeSubdomain1D(id=1, borders=[0, 4], material=my_mat), surf],
        species=[H],
        temperature=400,
        exports=[my_export],
    )

    my_model.settings = F.Settings(atol=1e-15, rtol=1e-15, transient=False)

    for i in range(3):
        my_model.initialise()
        my_model.run()

        assert my_model.exports[0].t == [0.0]
        assert my_model.exports[0].data == [0.0]


def test_define_D_global_multispecies():
    """Test that the D_global object is correctly defined when there are multiple
    species in one subdomain."""
    A = F.Species("A")
    B = F.Species("B")

    D_0_A, D_0_B = 1.0, 2.0
    E_D_A, E_D_B = 0.1, 0.2

    my_mat = F.Material(
        D_0={A: D_0_A, B: D_0_B}, E_D={A: E_D_A, B: E_D_B}, name="my_mat"
    )
    F.SurfaceSubdomain1D(id=1, x=1)

    my_model = F.HydrogenTransportProblem(
        mesh=F.Mesh1D(np.linspace(0, 1, num=101)),
        subdomains=[
            F.VolumeSubdomain1D(id=1, borders=[0, 1], material=my_mat),
        ],
        species=[F.Species("A"), F.Species("B")],
        temperature=500,
    )

    my_model.define_function_spaces()
    my_model.define_meshtags_and_measures()
    my_model.t = 0
    my_model.define_temperature()

    D_A_computed, _D_A_expr = my_model.define_D_global(A)
    D_B_computed, _D_B_expr = my_model.define_D_global(B)

    computed_values = [D_A_computed.x.array[-1], D_B_computed.x.array[-1]]

    D_expected_A = D_0_A * np.exp(-E_D_A / (F.k_B * my_model.temperature))
    D_expected_B = D_0_B * np.exp(-E_D_B / (F.k_B * my_model.temperature))

    expected_values = [D_expected_A, D_expected_B]

    assert np.isclose(computed_values, expected_values).all()


def test_post_processing_update_D_global():
    """Test that the D_global object is updated at each time step when temperture is
    time dependent."""
    my_mesh = F.Mesh1D(np.linspace(0, 1, num=11))
    my_mat = F.Material(D_0=1.5, E_D=0.1, name="my_mat")
    surf = F.SurfaceSubdomain1D(id=1, x=1)

    # create species and interpolate solution
    H = F.Species("H")
    V = fem.functionspace(my_mesh.mesh, ("Lagrange", 1))
    u = fem.Function(V)
    u.interpolate(lambda x: 2 * x[0] ** 2 + 1)
    H.solution = u

    my_export = F.SurfaceFlux(
        field=H,
        surface=surf,
    )

    # Build the model
    my_model = F.HydrogenTransportProblem(
        mesh=my_mesh,
        subdomains=[
            F.VolumeSubdomain1D(id=1, borders=[0, 1], material=my_mat),
            surf,
        ],
        species=[H],
        temperature=lambda t: 500 * t,
        exports=[my_export],
    )

    my_model.define_function_spaces()
    my_model.assign_functions_to_species()
    my_model.define_meshtags_and_measures()
    my_model.t = fem.Constant(my_model.mesh.mesh, 1.0)
    my_model.define_temperature()
    my_model.initialise_exports()

    # RUN
    my_model.post_processing()
    value_t_1 = my_export.D.x.array[-1]

    my_model.t = fem.Constant(my_model.mesh.mesh, 2.0)
    my_model.update_time_dependent_values()
    my_model.post_processing()
    value_t_2 = my_export.D.x.array[-1]

    # TEST
    assert value_t_1 != value_t_2


def test_post_processing_update_D_global_2():
    """Test that the D_global object is updated at each time step when temperture is
    time dependent."""
    my_mesh = F.Mesh1D(np.linspace(0, 1, num=11))
    my_mat = F.Material(D_0=1.5, E_D=0.1, name="my_mat")
    surf = F.SurfaceSubdomain1D(id=1, x=1)

    # create species and interpolate solution
    H = F.Species("H")
    V = fem.functionspace(my_mesh.mesh, ("Lagrange", 1))
    u = fem.Function(V)
    u.interpolate(lambda x: x[0] ** 2 + 100)
    H.post_processing_solution = u

    my_export = F.MaximumSurface(
        field=H,
        surface=surf,
    )

    # Build the model
    my_model = F.HydrogenTransportProblem(
        mesh=my_mesh,
        subdomains=[
            F.VolumeSubdomain1D(id=1, borders=[0, 1], material=my_mat),
            surf,
        ],
        species=[H],
        temperature=lambda t: 500 * t,
        exports=[my_export],
    )

    my_model.define_function_spaces()
    my_model.assign_functions_to_species()
    my_model.define_meshtags_and_measures()
    my_model.t = fem.Constant(my_model.mesh.mesh, 1.0)
    my_model.define_temperature()
    my_model.initialise_exports()

    # RUN
    my_model.post_processing()
    my_value = my_export.D.x.array[-1]
    assert isinstance(my_value, float)


def test_post_processing_update_D_global_volume_1():
    """Test that the D_global object is updated at each time step when temperture is
    time dependent."""
    my_mesh = F.Mesh1D(np.linspace(0, 1, num=11))
    my_mat = F.Material(D_0=1.5, E_D=0.1, name="my_mat")
    my_vol = F.VolumeSubdomain1D(id=1, borders=[0, 1], material=my_mat)

    # create species and interpolate solution
    H = F.Species("H")
    V = fem.functionspace(my_mesh.mesh, ("Lagrange", 1))
    u = fem.Function(V)
    u.interpolate(lambda x: x[0] ** 2 + 100)
    H.solution = u

    my_export = F.AverageVolume(field=H, volume=my_vol)

    # Build the model
    my_model = F.HydrogenTransportProblem(
        mesh=my_mesh,
        subdomains=[my_vol],
        species=[H],
        temperature=lambda t: 500 * t,
        exports=[my_export],
    )

    my_model.define_function_spaces()
    my_model.assign_functions_to_species()
    my_model.define_meshtags_and_measures()
    my_model.t = fem.Constant(my_model.mesh.mesh, 1.0)
    my_model.define_temperature()
    my_model.initialise_exports()

    # RUN
    my_model.post_processing()
    my_value = my_model.exports[0].data[-1]
    assert isinstance(my_value, float)


def test_post_processing_update_D_global_volume_2():
    """Test that the D_global object is updated at each time step when temperture is
    time dependent."""
    my_mesh = F.Mesh1D(np.linspace(0, 1, num=11))
    my_mat = F.Material(D_0=1.5, E_D=0.1, name="my_mat")
    my_vol = F.VolumeSubdomain1D(id=1, borders=[0, 1], material=my_mat)

    # create species and interpolate solution
    H = F.Species("H")
    V = fem.functionspace(my_mesh.mesh, ("Lagrange", 1))
    u = fem.Function(V)
    u.interpolate(lambda x: x[0] ** 2 + 100)
    H.post_processing_solution = u

    my_export = F.MaximumVolume(field=H, volume=my_vol)

    # Build the model
    my_model = F.HydrogenTransportProblem(
        mesh=my_mesh,
        subdomains=[my_vol],
        species=[H],
        temperature=lambda t: 500 * t,
        exports=[my_export],
    )

    my_model.define_function_spaces()
    my_model.assign_functions_to_species()
    my_model.define_meshtags_and_measures()
    my_model.t = fem.Constant(my_model.mesh.mesh, 1.0)
    my_model.define_temperature()
    my_model.initialise_exports()

    # RUN
    my_model.post_processing()
    my_value = my_model.exports[0].data[-1]
    assert isinstance(my_value, float)


@pytest.mark.parametrize(
    "temperature_value, bc_value, expected_values",
    [
        (5, 1.0, [1.0, 1.0, 1.0]),
        (lambda t: t + 1, lambda T: T, [2.0, 3.0, 4.0]),
        (lambda x: 1 + x[0], lambda T: 2 * T, [10.0, 10.0, 10.0]),
        (lambda x, t: t + x[0], lambda T: 0.5 * T, [2.5, 3.0, 3.5]),
        (
            lambda x, t: ufl.conditional(ufl.lt(t, 2), 3 + x[0], 0.0),
            lambda T: T,
            [7.0, 0.0, 0.0],
        ),
    ],
)
def test_update_time_dependent_bcs_with_time_dependent_temperature(
    temperature_value, bc_value, expected_values
):
    """Test that temperature dependent bcs are updated at each time step when the
    temperature is time dependent, and match an expected value."""

    # BUILD
    H = F.Species("H")
    volume_subdomain = F.VolumeSubdomain1D(id=1, borders=[0, 4], material=dummy_mat)
    surface_subdomain = F.SurfaceSubdomain1D(id=1, x=4)
    my_model = F.HydrogenTransportProblem(
        mesh=test_mesh,
        species=[H],
        subdomains=[volume_subdomain, surface_subdomain],
    )
    my_model.t = fem.Constant(my_model.mesh.mesh, 0.0)
    dt = fem.Constant(test_mesh.mesh, 1.0)

    my_model.temperature = temperature_value
    my_bc = F.DirichletBC(species=H, value=bc_value, subdomain=surface_subdomain)
    my_model.boundary_conditions = [my_bc]

    my_model.define_temperature()
    my_model.define_function_spaces()
    my_model.assign_functions_to_species()
    my_model.define_meshtags_and_measures()
    my_model.create_dirichletbc_form(my_bc)

    for i in range(3):
        # RUN
        my_model.t.value += dt.value
        my_model.update_time_dependent_values()

        # TEST
        if isinstance(my_model.boundary_conditions[0].value_fenics, fem.Constant):
            computed_value = float(my_model.boundary_conditions[0].value_fenics)
            assert np.isclose(computed_value, expected_values[i])


@pytest.mark.parametrize(
    "source_value, expected_values",
    [
        (lambda t: t, [1.0, 2.0, 3.0]),
        (lambda t: 1.0 + t, [2.0, 3.0, 4.0]),
        (lambda x, t: 1.0 + x[0] + t, [6.0, 7.0, 8.0]),
        (lambda T, t: T + 2 * t, [12.0, 14.0, 16.0]),
        (
            lambda x, t: ufl.conditional(ufl.lt(t, 1.5), 100.0 + x[0], 0.0),
            [104.0, 0.0, 0.0],
        ),
    ],
)
def test_update_time_dependent_values_source(source_value, expected_values):
    """Test that time dependent sources are updated at each time step, and match an
    expected value."""
    # BUILD
    my_vol = F.VolumeSubdomain1D(id=1, borders=[0, 4], material=dummy_mat)
    H = F.Species("H")
    my_model = F.HydrogenTransportProblem(
        mesh=test_mesh, temperature=10, subdomains=[my_vol], species=[H]
    )
    my_model.t = fem.Constant(my_model.mesh.mesh, 0.0)
    dt = fem.Constant(test_mesh.mesh, 1.0)

    my_source = F.ParticleSource(value=source_value, volume=my_vol, species=H)
    my_model.sources = [my_source]

    my_model.define_function_spaces()
    my_model.define_meshtags_and_measures()
    my_model.assign_functions_to_species()
    my_model.define_temperature()
    my_model.create_sources_from_reactions()
    my_model.convert_source_input_values_to_fenics_objects()

    for i in range(3):
        # RUN
        my_model.t.value += dt.value
        my_model.update_time_dependent_values()

        # TEST
        if isinstance(my_model.sources[0].value.fenics_object, fem.Constant):
            computed_value = float(my_model.sources[0].value.fenics_object)
            assert np.isclose(computed_value, expected_values[i])


@pytest.mark.parametrize(
    "forward_rate, expected_values",
    [
        (lambda t: t, [1.0, 2.0, 3.0]),
        (lambda t: 1.0 + t, [2.0, 3.0, 4.0]),
    ],
)
def test_update_time_dependent_reaction_rate(forward_rate, expected_values):
    """Test that an explicitly time-dependent reaction rate coefficient is updated
    at each time step."""
    # BUILD
    my_vol = F.VolumeSubdomain1D(id=1, borders=[0, 4], material=dummy_mat)
    A, B = F.Species("A"), F.Species("B")
    my_model = F.HydrogenTransportProblem(
        mesh=test_mesh, temperature=10, subdomains=[my_vol], species=[A, B]
    )
    my_model.t = fem.Constant(my_model.mesh.mesh, 0.0)
    dt = fem.Constant(test_mesh.mesh, 1.0)

    reaction = F.GenericReaction(
        reactant=A, product=B, forward_rate=forward_rate, volume=my_vol
    )
    my_model.reactions = [reaction]

    my_model.define_function_spaces()
    my_model.define_meshtags_and_measures()
    my_model.assign_functions_to_species()
    my_model.define_temperature()
    my_model.convert_reaction_rates_to_fenics_objects()

    for i in range(3):
        # RUN
        my_model.t.value += dt.value
        my_model.update_time_dependent_values()

        # TEST
        computed_value = float(reaction.forward_rate.fenics_object)
        assert np.isclose(computed_value, expected_values[i])


def test_unpacked_sources_initialises_as_empty_list():
    """Test that _unpacked_sources initialises as an empty list before reactions
    are expanded (create_sources_from_reactions not called)."""
    # BUILD
    my_vol = F.VolumeSubdomain1D(id=1, borders=[0, 4], material=dummy_mat)
    H = F.Species("H")
    source = F.ParticleSource(value=1.0, volume=my_vol, species=H)
    my_model = F.HydrogenTransportProblem(
        mesh=test_mesh, subdomains=[my_vol], species=[H], sources=[source]
    )

    # TEST
    assert my_model._unpacked_sources == []


def test_create_sources_from_reactions_leaves_sources_unchanged():
    """Test that expanding reactions into sources does not mutate the user-provided
    sources attribute."""
    # BUILD
    my_vol = F.VolumeSubdomain1D(id=1, borders=[0, 4], material=dummy_mat)
    A, B = F.Species("A"), F.Species("B")
    source = F.ParticleSource(value=1.0, volume=my_vol, species=A)
    reaction = F.GenericReaction(reactant=A, product=B, forward_rate=1.0, volume=my_vol)
    my_model = F.HydrogenTransportProblem(
        mesh=test_mesh,
        temperature=10,
        subdomains=[my_vol],
        species=[A, B],
        sources=[source],
        reactions=[reaction],
    )
    my_model.t = fem.Constant(my_model.mesh.mesh, 0.0)
    my_model.define_function_spaces()
    my_model.define_meshtags_and_measures()
    my_model.assign_functions_to_species()
    my_model.define_temperature()
    my_model.convert_reaction_rates_to_fenics_objects()

    # RUN
    my_model.create_sources_from_reactions()

    # TEST
    assert my_model.sources == [source]


def test_create_sources_from_reactions_populates_unpacked_sources():
    """Test that _unpacked_sources holds the user sources plus one source per
    species participating in each reaction."""
    # BUILD
    my_vol = F.VolumeSubdomain1D(id=1, borders=[0, 4], material=dummy_mat)
    A, B = F.Species("A"), F.Species("B")
    source = F.ParticleSource(value=1.0, volume=my_vol, species=A)
    reaction = F.GenericReaction(reactant=A, product=B, forward_rate=1.0, volume=my_vol)
    my_model = F.HydrogenTransportProblem(
        mesh=test_mesh,
        temperature=10,
        subdomains=[my_vol],
        species=[A, B],
        sources=[source],
        reactions=[reaction],
    )
    my_model.t = fem.Constant(my_model.mesh.mesh, 0.0)
    my_model.define_function_spaces()
    my_model.define_meshtags_and_measures()
    my_model.assign_functions_to_species()
    my_model.define_temperature()
    my_model.convert_reaction_rates_to_fenics_objects()

    # RUN
    my_model.create_sources_from_reactions()

    # TEST
    # 1 user source + 1 reactant (A) + 1 product (B) = 3 sources
    assert len(my_model._unpacked_sources) == 3


@pytest.mark.parametrize(
    "temperature_value, source_value, expected_values",
    [
        (5, 1.0, [1.0, 1.0, 1.0]),
        (lambda t: t + 1, lambda T: T, [2.0, 3.0, 4.0]),
        (lambda x: 1 + x[0], lambda T: 2 * T, [10.0, 10.0, 10.0]),
        (lambda x, t: t + x[0], lambda T: 0.5 * T, [2.5, 3.0, 3.5]),
        (
            lambda x, t: ufl.conditional(ufl.lt(t, 2), 3 + x[0], 0.0),
            lambda T: T,
            [7.0, 0.0, 0.0],
        ),
    ],
)
def test_update_sources_with_time_dependent_temperature(
    temperature_value, source_value, expected_values
):
    """Test that temperature dependent source terms are updated at each time step when
    the temperature is time dependent, and match an expected value."""

    # BUILD
    H = F.Species("H")
    volume_subdomain = F.VolumeSubdomain1D(id=1, borders=[0, 4], material=dummy_mat)
    surface_subdomain = F.SurfaceSubdomain1D(id=1, x=4)
    my_model = F.HydrogenTransportProblem(
        mesh=test_mesh,
        species=[H],
        subdomains=[volume_subdomain, surface_subdomain],
        temperature=temperature_value,
    )
    my_model.t = fem.Constant(my_model.mesh.mesh, 0.0)
    dt = fem.Constant(test_mesh.mesh, 1.0)

    my_model.sources = [
        F.ParticleSource(value=source_value, volume=volume_subdomain, species=H)
    ]

    my_model.define_temperature()
    my_model.define_function_spaces()
    my_model.assign_functions_to_species()
    my_model.define_meshtags_and_measures()
    my_model.create_sources_from_reactions()
    my_model.convert_source_input_values_to_fenics_objects()

    for i in range(3):
        # RUN
        my_model.t.value += dt.value
        my_model.update_time_dependent_values()

        # TEST
        if isinstance(my_model.sources[0].value.fenics_object, fem.Constant):
            computed_value = float(my_model.sources[0].value.fenics_object)
            assert np.isclose(computed_value, expected_values[i])


def test_convert_source_input_values_to_fenics_objects_multispecies():
    """Test that the define_sources method correctly sets the value_fenics attribute in
    a multispecies case."""
    # BUILD
    my_vol = F.VolumeSubdomain1D(id=1, borders=[0, 4], material=dummy_mat)
    H, D = F.Species("H"), F.Species("D")
    my_model = F.HydrogenTransportProblem(
        mesh=test_mesh,
        temperature=10,
        subdomains=[my_vol],
        species=[H, D],
    )
    my_model.t = fem.Constant(my_model.mesh.mesh, 4.0)

    my_source_1 = F.ParticleSource(value=lambda t: t + 1, volume=my_vol, species=H)
    my_source_2 = F.ParticleSource(value=lambda t: 2 * t + 3, volume=my_vol, species=D)
    my_model.sources = [my_source_1, my_source_2]

    my_model.define_function_spaces()
    my_model.define_meshtags_and_measures()
    my_model.assign_functions_to_species()
    my_model.define_temperature()

    # RUN
    my_model.create_sources_from_reactions()
    my_model.convert_source_input_values_to_fenics_objects()

    # TEST
    assert np.isclose(float(my_model.sources[0].value.fenics_object), 5)
    assert np.isclose(float(my_model.sources[1].value.fenics_object), 11)


def test_species_dependent_source_continuous():
    """Integration test that a species-dependent source is converted to a fenics object
    that depends on the concentration of the referenced species (continuous case)."""
    # BUILD
    my_vol = F.VolumeSubdomain1D(id=1, borders=[0, 4], material=dummy_mat)
    A, B = F.Species("A"), F.Species("B")
    my_model = F.HydrogenTransportProblem(
        mesh=test_mesh,
        temperature=10,
        subdomains=[my_vol],
        species=[A, B],
    )
    my_model.t = fem.Constant(my_model.mesh.mesh, 0.0)

    # source on A that depends on the concentration of B
    my_source = F.ParticleSource(
        value=lambda B: 2 * B,
        volume=my_vol,
        species=A,
        species_dependent_value={"B": B},
    )
    my_model.sources = [my_source]

    my_model.define_function_spaces()
    my_model.define_meshtags_and_measures()
    my_model.assign_functions_to_species()
    my_model.define_temperature()

    # RUN
    my_model.create_sources_from_reactions()
    my_model.convert_source_input_values_to_fenics_objects()

    # TEST
    # the converted value should be a ufl expression built from B's concentration,
    # whose underlying coefficient is the shared solution function my_model.u
    fenics_object = my_model.sources[0].value.fenics_object
    coefficients = ufl.algorithms.analysis.extract_coefficients(fenics_object)
    assert my_model.u in coefficients


def test_species_dependent_source_discontinuous():
    """Integration test that a species-dependent source in the discontinuous case is
    resolved on the source's own volume (source.volume), not any other subdomain."""
    # BUILD
    my_model = F.HydrogenTransportProblemDiscontinuous()
    vertices = np.concatenate((np.linspace(0, 0.5, 20), np.linspace(0.5, 1, 20)))
    my_model.mesh = F.Mesh1D(vertices)

    left_surf = F.SurfaceSubdomain1D(id=1, x=0)
    right_surf = F.SurfaceSubdomain1D(id=2, x=1)
    mat = F.Material(D_0=1, E_D=0, K_S_0=1, E_K_S=0)
    vol1 = F.VolumeSubdomain1D(id=1, borders=[0, 0.5], material=mat)
    vol2 = F.VolumeSubdomain1D(id=2, borders=[0.5, 1], material=mat)
    my_model.subdomains = [vol1, vol2, left_surf, right_surf]

    A = F.Species("A", subdomains=[vol1, vol2])
    B = F.Species("B", subdomains=[vol1, vol2])
    my_model.species = [A, B]
    my_model.interfaces = [
        F.Interface(id=3, subdomains=[vol1, vol2], penalty_term=1000)
    ]
    my_model.temperature = 300

    # source on A, applied only on vol1, depending on the concentration of B
    my_model.sources = [
        F.ParticleSource(
            value=lambda B: 2 * B,
            volume=vol1,
            species=A,
            species_dependent_value={"B": B},
        )
    ]
    my_model.boundary_conditions = [
        F.FixedConcentrationBC(left_surf, value=1, species=A),
        F.FixedConcentrationBC(right_surf, value=0, species=A),
        F.FixedConcentrationBC(left_surf, value=1, species=B),
        F.FixedConcentrationBC(right_surf, value=0, species=B),
    ]
    my_model.settings = F.Settings(
        atol=1e-10, rtol=1e-10, final_time=1, stepsize=F.Stepsize(0.5)
    )

    # RUN
    my_model.initialise()

    # TEST
    # the converted value must be built from B's solution on vol1 (source.volume),
    # whose underlying coefficient is vol1.u, and not from vol2's solution (vol2.u)
    fenics_object = my_model.sources[0].value.fenics_object
    coefficients = ufl.algorithms.analysis.extract_coefficients(fenics_object)
    assert vol1.u in coefficients
    assert vol2.u not in coefficients


def _change_var_model_with_species_dependent(species_dependent_on):
    """Builds a HydrogenTransportProblemDiscontinuousChangeVar with a species-dependent
    source or flux BC. `species_dependent_on` is either "source" or "flux"."""
    my_model = F.HydrogenTransportProblemDiscontinuousChangeVar()
    my_model.mesh = F.Mesh1D(np.linspace(0, 1, 11))
    mat = F.Material(D_0=1, E_D=0, K_S_0=2.0, E_K_S=0)
    vol = F.VolumeSubdomain1D(id=1, borders=[0, 1], material=mat)
    left_surf = F.SurfaceSubdomain1D(id=2, x=0)
    right_surf = F.SurfaceSubdomain1D(id=3, x=1)
    my_model.subdomains = [vol, left_surf, right_surf]

    A, B = F.Species("A"), F.Species("B")
    my_model.species = [A, B]
    my_model.temperature = 500
    my_model.settings = F.Settings(atol=1e-10, rtol=1e-10, transient=False)
    my_model.boundary_conditions = [
        F.FixedConcentrationBC(left_surf, value=1, species=A),
        F.FixedConcentrationBC(right_surf, value=0, species=A),
        F.FixedConcentrationBC(left_surf, value=1, species=B),
        F.FixedConcentrationBC(right_surf, value=0, species=B),
    ]

    if species_dependent_on == "source":
        my_model.sources = [
            F.ParticleSource(
                value=lambda B: 2 * B,
                volume=vol,
                species=A,
                species_dependent_value={"B": B},
            )
        ]
    else:
        my_model.boundary_conditions.append(
            F.ParticleFluxBC(
                subdomain=right_surf,
                value=lambda B: 2 * B,
                species=A,
                species_dependent_value={"B": B},
            )
        )

    return my_model


@pytest.mark.parametrize("species_dependent_on", ["source", "flux"])
def test_species_dependent_value_not_implemented_for_change_var(species_dependent_on):
    """Test that a species-dependent source or flux BC raises an error with the change
    of variable, where the solution of a mobile species is the chemical potential and
    not the concentration."""
    # BUILD
    my_model = _change_var_model_with_species_dependent(species_dependent_on)

    # RUN + TEST
    with pytest.raises(ValueError, match="concentration-dependent not implemented"):
        my_model.initialise()


def test_non_species_dependent_source_works_with_change_var():
    """Test that a source that doesn't depend on other species is still accepted with
    the change of variable."""
    # BUILD
    my_model = _change_var_model_with_species_dependent("source")
    my_model.sources = [
        F.ParticleSource(
            value=lambda x: 1 + x[0],
            volume=my_model.subdomains[0],
            species=my_model.species[0],
        )
    ]

    # RUN + TEST (should not raise)
    my_model.initialise()
    my_model.run()


# TODO replace this by a proper MMS test
def test_run_in_steady_state():
    """Test that the run method works in steady state."""
    # BUILD
    my_vol = F.VolumeSubdomain1D(id=1, borders=[0, 4], material=dummy_mat)
    my_model = F.HydrogenTransportProblem(
        mesh=test_mesh,
        temperature=500,
        settings=F.Settings(atol=1e-10, rtol=1e-10, transient=False),
        subdomains=[my_vol],
        species=[F.Species("H")],
    )

    my_model.initialise()

    # RUN
    my_model.run()

    # TEST
    assert my_model.t.value == 0.0


def test_species_setter():
    """Test that a TypeError is rasied when a species of type other than F.Species is
    given."""

    my_model = F.HydrogenTransportProblem()

    with pytest.raises(
        TypeError,
        match=r"elements of species must be of type festim.Species not <class 'int'>",
    ):
        my_model.species = [1, 2, 3]


def test_create_initial_conditions_ValueError_raised_when_not_transient():
    """Test that ValueError is raised if initial conditions are defined in a steady
    state simulation."""

    my_vol = F.VolumeSubdomain1D(id=1, borders=[0, 4], material=dummy_mat)
    H = F.Species("H")
    my_model = F.HydrogenTransportProblem(
        mesh=test_mesh,
        temperature=10,
        subdomains=[my_vol],
        species=[H],
        initial_conditions=[
            F.InitialConcentration(value=1.0, species=H, volume=my_vol)
        ],
        settings=F.Settings(atol=1, rtol=0.9999, transient=False),
    )

    with pytest.raises(
        ValueError,
        match="Initial conditions can only be defined for transient simulations",
    ):
        my_model.initialise()


@pytest.mark.parametrize(
    "input_value, expected_value",
    [
        (1.0, 1.0),
        (1, 1.0),
        (lambda T: 1.0 + T, 11.0),
        (lambda x: 1.0 + x[0], 5.0),
        (lambda x, T: 1.0 + x[0] + T, 15.0),
    ],
)
def test_create_initial_conditions_expr_fenics(input_value, expected_value):
    """Test that after calling create_initial_conditions, the prev_solution attribute of
    the species has the correct value at x=4.0."""

    # BUILD
    vol_subdomain = F.VolumeSubdomain1D(1, borders=[0, 4], material=dummy_mat)
    H = F.Species("H")
    my_model = F.HydrogenTransportProblem(
        mesh=test_mesh,
        temperature=10,
        subdomains=[vol_subdomain],
        species=[H],
        initial_conditions=[
            F.InitialConcentration(value=input_value, species=H, volume=vol_subdomain)
        ],
        settings=F.Settings(atol=1, rtol=0.9999, final_time=2, stepsize=1),
    )

    # RUN
    my_model.initialise()
    prev_solution = my_model.u_n.sub(0).collapse()
    assert np.isclose(
        evaluate_at_point(prev_solution, 4.0),
        expected_value,
    )


def test_create_species_from_trap():
    "Test that a new species and reaction is created when a trap is given"

    # BUILD
    my_model = F.HydrogenTransportProblem(mesh=test_mesh)
    my_mobile_species = F.Species("test_mobile")
    mat = F.Material(D_0=1, E_D=1, name="mat")
    my_vol = F.VolumeSubdomain1D(id=1, borders=[0, 4], material=mat)
    my_trap = F.Trap(
        name="test_trap",
        mobile_species=my_mobile_species,
        k_0=1,
        E_k=1,
        p_0=1,
        E_p=1,
        n=1,
        volume=my_vol,
    )
    my_settings = F.Settings(atol=1, rtol=0.9999, transient=False)
    my_model = F.HydrogenTransportProblem(
        mesh=test_mesh,
        subdomains=[my_vol],
        species=[my_mobile_species],
        traps=[my_trap],
        temperature=100,
        settings=my_settings,
    )

    # RUN
    my_model.initialise()

    # TEST
    # test that an additional species is generated
    assert len(my_model.species) == 2
    assert isinstance(my_model.species[1], F.Species)

    assert len(my_model.reactions) == 1
    assert isinstance(my_model.reactions[0], F.ArrheniusReaction)


@pytest.mark.parametrize(
    "input_value_1, input_value_2, expected_value_1, expected_value_2",
    [
        (1.0, 1.0, 1.0, 1.0),
        (1.0, 1, 1.0, 1.0),
        (1.0, lambda T: 1.0 + T, 1.0, 11.0),
        (1.0, lambda x: 1.0 + x[0], 1.0, 5.0),
        (1.0, lambda x, T: 1.0 + x[0] + T, 1.0, 15.0),
    ],
)
def test_create_initial_conditions_value_fenics_multispecies(
    input_value_1, input_value_2, expected_value_1, expected_value_2
):
    """Test that after calling create_initial_conditions, the prev_solution attribute of
    each species has the correct value at x=4.0 in a multispecies case."""

    # BUILD
    test_mesh = F.Mesh1D(vertices=np.linspace(0, 4, num=101))
    vol_subdomain = F.VolumeSubdomain1D(1, borders=[0, 4], material=dummy_mat)
    H, D = F.Species("H"), F.Species("D")
    my_model = F.HydrogenTransportProblem(
        mesh=test_mesh,
        temperature=10,
        subdomains=[vol_subdomain],
        species=[H, D],
        initial_conditions=[
            F.InitialConcentration(
                value=input_value_2, species=D, volume=vol_subdomain
            ),
            F.InitialConcentration(
                value=input_value_1, species=H, volume=vol_subdomain
            ),
        ],
        settings=F.Settings(atol=1, rtol=0.9999, final_time=2, stepsize=1),
    )

    # RUN
    my_model.initialise()

    # TEST
    # Collapse each species' sub-space so the check is independent of both the
    # DOF ordering and the per-node block layout.

    # test value of H at x = 4.0
    assert np.isclose(
        evaluate_at_point(my_model.u_n.sub(0).collapse(), 4.0), expected_value_1
    )

    # test value of D at x = 4.0
    assert np.isclose(
        evaluate_at_point(my_model.u_n.sub(1).collapse(), 4.0), expected_value_2
    )


def test_adaptive_timestepping_grows():
    """Tests that the stepsize grows."""
    # BUILD
    my_vol = F.VolumeSubdomain1D(id=1, borders=[0, 4], material=dummy_mat)
    my_model = F.HydrogenTransportProblem(
        mesh=test_mesh,
        temperature=500,
        settings=F.Settings(atol=1e-10, rtol=1e-10, transient=True, final_time=10),
        subdomains=[my_vol],
        species=[F.Species("H")],
    )

    stepsize = F.Stepsize(initial_value=1)
    stepsize.growth_factor = 1.2
    stepsize.target_nb_iterations = 100  # force it to always grow
    my_model.settings.stepsize = stepsize

    my_model.initialise()

    my_model.progress_bar = tqdm.auto.tqdm(
        desc="Solving H transport problem",
        total=my_model.settings.final_time,
        unit_scale=True,
    )

    # RUN & TEST
    previous_value = stepsize.initial_value
    while my_model.t.value < my_model.settings.final_time:
        my_model.iterate()

        # check that the current value is greater than the previous one
        assert my_model.dt.value > previous_value

        previous_value = float(my_model.dt)


def test_adaptive_timestepping_shrinks():
    """Tests that the stepsize shrinks."""
    # BUILD
    my_vol = F.VolumeSubdomain1D(id=1, borders=[0, 4], material=dummy_mat)
    my_model = F.HydrogenTransportProblem(
        mesh=test_mesh,
        temperature=500,
        settings=F.Settings(atol=1e-10, rtol=1e-10, transient=True, final_time=10),
        subdomains=[my_vol],
        species=[F.Species("H")],
    )

    stepsize = F.Stepsize(initial_value=1)
    stepsize.cutback_factor = 0.8
    stepsize.target_nb_iterations = -1  # force it to always shrink
    my_model.settings.stepsize = stepsize

    my_model.initialise()

    my_model.progress_bar = tqdm.auto.tqdm(
        desc="Solving H transport problem",
        total=my_model.settings.final_time,
        unit_scale=True,
    )

    # RUN & TEST
    previous_value = stepsize.initial_value
    while my_model.t.value < my_model.settings.final_time and my_model.dt.value > 0.1:
        my_model.iterate()

        # check that the current value is smaller than the previous one
        assert my_model.dt.value < previous_value

        previous_value = float(my_model.dt)


@pytest.mark.parametrize(
    "attribute, value",
    [
        ("species", F.Species("test")),
        ("reactions", None),
        ("sources", None),
        ("subdomains", None),
        ("boundary_conditions", None),
        ("exports", None),
    ],
)
def test_reinstantiation_of_class(attribute, value):
    """Test that when an attribute defaults to empty list, when the class is
    reinstantiated the list is not passed to the new class object."""

    model_1 = F.HydrogenTransportProblem()
    getattr(model_1, attribute).append(value)

    model_2 = F.HydrogenTransportProblem()
    assert len(getattr(model_2, attribute)) == 0


def test_define_meshtags_and_measures_with_custom_fenics_mesh():
    """Test that the define_meshtags_and_measures method works when the mesh is a custom
    fenics mesh."""

    # BUILD
    mesh_1D = dolfinx.mesh.create_unit_interval(MPI.COMM_WORLD, 10)
    # 1D meshtags
    my_surface_meshtags = dolfinx.mesh.meshtags(
        mesh_1D,
        0,
        np.array([0, 10], dtype=np.int32),
        np.array([1, 2], dtype=np.int32),
    )

    num_cells = mesh_1D.topology.index_map(1).size_local
    my_volume_meshtags = dolfinx.mesh.meshtags(
        mesh_1D,
        1,
        np.arange(num_cells, dtype=np.int32),
        np.full(num_cells, 1, dtype=np.int32),
    )

    my_mesh = F.Mesh(mesh=mesh_1D)

    my_model = F.HydrogenTransportProblem(mesh=my_mesh)
    my_model.facet_meshtags = my_surface_meshtags
    my_model.volume_meshtags = my_volume_meshtags

    # TEST
    my_model.define_meshtags_and_measures()


def test_error_raised_when_custom_fenics_mesh_wrong_facet_meshtags_type():
    """Test the facet_meshtags type hinting raises error when given as wrong type."""

    # BUILD
    mesh_1D = dolfinx.mesh.create_unit_interval(MPI.COMM_WORLD, 10)
    my_mesh = F.Mesh(mesh=mesh_1D)
    my_model = F.HydrogenTransportProblem(mesh=my_mesh)

    # TEST
    with pytest.raises(TypeError, match=r"value must be of type dolfinx.mesh.MeshTags"):
        my_model.facet_meshtags = [0, 1]


def test_error_raised_when_custom_fenics_mesh_wrong_volume_meshtags_type():
    """Test the volume_meshtags type hinting raises error when given as wrong type."""

    # BUILD
    mesh_1D = dolfinx.mesh.create_unit_interval(MPI.COMM_WORLD, 10)
    my_mesh = F.Mesh(mesh=mesh_1D)
    my_model = F.HydrogenTransportProblem(mesh=my_mesh)

    # TEST
    with pytest.raises(TypeError, match=r"value must be of type dolfinx.mesh.MeshTags"):
        my_model.volume_meshtags = [0, 1]


@pytest.mark.parametrize(
    "bc_value, expected_values",
    [
        (lambda t: t, [1.0, 2.0, 3.0]),
        (lambda t: 1.0 + t, [2.0, 3.0, 4.0]),
        (lambda x, t: 1.0 + x[0] + t, [6.0, 7.0, 8.0]),
        (lambda T, t: T + 2 * t, [12.0, 14.0, 16.0]),
        (
            lambda x, t: ufl.conditional(ufl.lt(t, 1.5), 100.0 + x[0], 0.0),
            [104.0, 0.0, 0.0],
        ),
    ],
)
def test_update_time_dependent_values_flux(bc_value, expected_values):
    """Test that time dependent fluxes are updated at each time step, and match an
    expected value."""
    # BUILD
    my_vol = F.VolumeSubdomain1D(id=1, borders=[0, 4], material=dummy_mat)
    surface = F.SurfaceSubdomain1D(id=2, x=0)
    H = F.Species("H")
    my_model = F.HydrogenTransportProblem(
        mesh=test_mesh,
        temperature=10,
        subdomains=[my_vol, surface],
        species=[H],
    )
    my_model.t = fem.Constant(my_model.mesh.mesh, 0.0)
    dt = fem.Constant(test_mesh.mesh, 1.0)

    my_bc = F.ParticleFluxBC(subdomain=surface, value=bc_value, species=H)
    my_model.boundary_conditions = [my_bc]

    my_model.define_function_spaces()
    my_model.define_meshtags_and_measures()
    my_model.assign_functions_to_species()
    my_model.define_temperature()
    my_model.define_boundary_conditions()

    for i in range(3):
        # RUN
        my_model.t.value += dt.value
        my_model.update_time_dependent_values()

        # TEST
        if isinstance(my_model.boundary_conditions[0].value_fenics, fem.Constant):
            computed_value = float(my_model.boundary_conditions[0].value_fenics)
            assert np.isclose(computed_value, expected_values[i])


@pytest.mark.parametrize(
    "temperature_value, bc_value, expected_values",
    [
        (5, 1.0, [1.0, 1.0, 1.0]),
        (lambda t: t + 1, lambda T: T, [2.0, 3.0, 4.0]),
        (lambda x: 1 + x[0], lambda T: 2 * T, [10.0, 10.0, 10.0]),
        (lambda x, t: t + x[0], lambda T: 0.5 * T, [2.5, 3.0, 3.5]),
        (
            lambda x, t: ufl.conditional(ufl.lt(t, 2), 3 + x[0], 0.0),
            lambda T: T,
            [7.0, 0.0, 0.0],
        ),
    ],
)
def test_update_fluxes_with_time_dependent_temperature(
    temperature_value, bc_value, expected_values
):
    """Test that temperature dependent flux terms are updated at each time step when the
    temperature is time dependent, and match an expected value."""

    # BUILD
    H = F.Species("H")
    volume_subdomain = F.VolumeSubdomain1D(id=1, borders=[0, 4], material=dummy_mat)
    surface_subdomain = F.SurfaceSubdomain1D(id=1, x=4)
    my_model = F.HydrogenTransportProblem(
        mesh=test_mesh,
        species=[H],
        subdomains=[volume_subdomain, surface_subdomain],
        temperature=temperature_value,
    )
    my_model.t = fem.Constant(my_model.mesh.mesh, 0.0)
    dt = fem.Constant(test_mesh.mesh, 1.0)

    my_model.boundary_conditions = [
        F.ParticleFluxBC(subdomain=surface_subdomain, value=bc_value, species=H)
    ]

    my_model.define_temperature()
    my_model.define_function_spaces()
    my_model.assign_functions_to_species()
    my_model.define_meshtags_and_measures()
    my_model.define_boundary_conditions()

    for i in range(3):
        # RUN
        my_model.t.value += dt.value
        my_model.update_time_dependent_values()

        # TEST
        if isinstance(my_model.boundary_conditions[0].value_fenics, fem.Constant):
            computed_value = float(my_model.boundary_conditions[0].value_fenics)
            assert np.isclose(computed_value, expected_values[i])


def test_create_flux_values_fenics_multispecies():
    """Test that the create_flux_values_fenics method correctly sets the value_fenics
    attribute in a multispecies case."""
    # BUILD
    my_vol = F.VolumeSubdomain1D(id=1, borders=[0, 4], material=dummy_mat)
    surface = F.SurfaceSubdomain1D(id=2, x=0)
    H, D = F.Species("H"), F.Species("D")
    my_model = F.HydrogenTransportProblem(
        mesh=test_mesh,
        temperature=10,
        subdomains=[my_vol, surface],
        species=[H, D],
    )
    my_model.t = fem.Constant(my_model.mesh.mesh, 4.0)

    my_bc_1 = F.ParticleFluxBC(subdomain=surface, value=lambda t: t + 1, species=H)
    my_bc_2 = F.ParticleFluxBC(subdomain=surface, value=lambda t: 2 * t + 3, species=D)
    my_model.boundary_conditions = [my_bc_1, my_bc_2]

    my_model.define_function_spaces()
    my_model.define_meshtags_and_measures()
    my_model.assign_functions_to_species()
    my_model.define_temperature()

    # RUN
    my_model.create_flux_values_fenics()

    # TEST
    assert np.isclose(float(my_model.boundary_conditions[0].value_fenics), 5)
    assert np.isclose(float(my_model.boundary_conditions[1].value_fenics), 11)


def test_not_implemented_error_raised_with_D_as_function():
    """Test that NotImplementedError is raised when D is a function and more than one
    volume subdomain has been defined."""

    # BUILD
    test_mesh = F.Mesh1D(vertices=np.linspace(0, 1, num=101))
    V = fem.functionspace(test_mesh.mesh, ("Lagrange", 1))
    D_func = fem.Function(V)
    D_func.x.array[:] = 7.0

    my_mat = F.Material(D=D_func)
    vol_1 = F.VolumeSubdomain1D(id=1, borders=[0, 0.5], material=my_mat)
    vol_2 = F.VolumeSubdomain1D(id=1, borders=[0.5, 1], material=my_mat)
    H = F.Species("H")
    my_model = F.HydrogenTransportProblem(
        mesh=test_mesh,
        temperature=10,
        subdomains=[vol_1, vol_2],
        species=[F.Species("H")],
    )

    my_model.define_function_spaces()
    my_model.assign_functions_to_species()

    # TEST
    with pytest.raises(
        NotImplementedError,
        match=(
            "Giving the diffusion coefficient as a function is currently only "
            "supported for a single volume subdomain case"
        ),
    ):
        my_model.define_D_global(H)


def test_define_D_global_with_D_as_function():
    """Test that if a function is given as diffusion coeff of a material, that it is
    passed to D_global."""

    # BUILD
    test_mesh = F.Mesh1D(vertices=np.linspace(0, 1, num=101))
    V = fem.functionspace(test_mesh.mesh, ("Lagrange", 1))
    D_func = fem.Function(V)
    D_func.interpolate(lambda x: x[0] * 5.0)

    my_mat = F.Material(D=D_func)
    vol = F.VolumeSubdomain1D(id=1, borders=[0, 1], material=my_mat)
    H = F.Species("H")
    my_model = F.HydrogenTransportProblem(
        mesh=test_mesh,
        temperature=10,
        subdomains=[vol],
        species=[F.Species("H")],
    )

    my_model.define_function_spaces()
    my_model.assign_functions_to_species()
    D, D_expr = my_model.define_D_global(H)

    # TEST
    assert D_expr is None
    assert D == D_func


@pytest.mark.parametrize("coord_sys", ["cylindrical", "spherical"])
def test_exports_cyl_sph_coord_system_raise_not_implemented(coord_sys):
    """Test that NotImplementedError is raised when trying to use exports in a
    cylindrical or spherical coordinate system."""

    # BUILD
    my_mesh = F.Mesh1D(np.linspace(0, 1, num=11), coordinate_system=coord_sys)
    my_mat = F.Material(D_0=1.5, E_D=0.1, name="my_mat")
    my_vol = F.VolumeSubdomain1D(id=1, borders=[0, 1], material=my_mat)
    surf = F.SurfaceSubdomain1D(id=2, x=1)
    H = F.Species("H")

    my_export = F.TotalVolume(field=H, volume=my_vol)
    my_export_2 = F.TotalSurface(field=H, surface=surf)

    my_model = F.HydrogenTransportProblem(
        mesh=my_mesh,
        subdomains=[my_vol, surf],
        species=[H],
        exports=[my_export, my_export_2],
    )

    # TEST
    with pytest.raises(
        NotImplementedError,
        match=f"Derived quantity exports are not implemented for {coord_sys} meshes",
    ):
        my_model.initialise_exports()


def test_traps_with_CG_elements():
    """Test that when creating species from traps, if the element for traps is set to
    CG, the created species has a CG element as well."""

    # BUILD
    my_mesh = F.Mesh1D(np.linspace(0, 1, num=11))
    my_mat = F.Material(D_0=1.5, E_D=0.1, name="my_mat")
    my_vol = F.VolumeSubdomain1D(id=1, borders=[0, 1], material=my_mat)
    trap = F.Species(name="trap1", mobile=False)

    my_model = F.HydrogenTransportProblem(
        mesh=my_mesh,
        subdomains=[my_vol],
        species=[trap],
    )

    my_model._element_for_traps = "Lagrange"

    my_model.create_species_from_traps()
    my_model.define_function_spaces(element_degree=1)

    # TEST
    assert my_model.function_space.sub(0).element.basix_element.discontinuous is False


def test_surface_reaction_BC_discontinuous():
    """Test that surface reaction BC conserves flux."""

    # BUILD
    my_model = F.HydrogenTransportProblemDiscontinuous()

    right_mat = F.Material(
        D_0=1,
        E_D=0,
        K_S_0=1,
        E_K_S=0,
    )
    left_mat = F.Material(D_0=1, E_D=0, K_S_0=2, E_K_S=0)

    left_vol = F.VolumeSubdomain1D(id=1, borders=[0, 1], material=left_mat)
    right_vol = F.VolumeSubdomain1D(
        id=2,
        borders=[1, 2],
        material=right_mat,
    )

    vertices_left = np.linspace(0, 1, num=1000, endpoint=False)
    vertices_right = np.linspace(1, 2, num=1000)
    vertices = np.concatenate([vertices_left, vertices_right])
    my_model.mesh = F.Mesh1D(vertices)

    inlet = F.SurfaceSubdomain1D(id=3, x=0)
    outlet = F.SurfaceSubdomain1D(id=4, x=2)

    my_model.subdomains = [
        left_vol,
        right_vol,
        inlet,
        outlet,
    ]

    my_model.method_interface = F.InterfaceMethod.nitsche
    my_model.interfaces = [
        F.Interface(id=5, subdomains=[left_vol, right_vol], penalty_term=10),
    ]

    H = F.Species("H", subdomains=my_model.volume_subdomains)
    my_model.species = [H]

    my_model.temperature = 600

    my_model.boundary_conditions = [
        F.FixedConcentrationBC(
            subdomain=inlet,
            value=1,
            species=H,
        ),
        F.SurfaceReactionBC(
            reactant=[H, H],
            gas_pressure=0,
            k_r0=1,
            E_kr=0,
            k_d0=0,
            E_kd=0,
            subdomain=outlet,
        ),
    ]
    permeation_flux = F.SurfaceFlux(field=H, surface=outlet)
    inlet_flux = F.SurfaceFlux(field=H, surface=inlet)
    my_model.exports = [permeation_flux, inlet_flux]

    my_model.settings = F.Settings(
        atol=1e-10,
        rtol=1e-09,
        transient=False,
    )

    my_model.initialise()
    my_model.run()

    # TEST
    assert np.isclose(permeation_flux.data[-1], -inlet_flux.data[-1], rtol=1e-5)


def test_temperature_as_function_in_discontinuous():
    """Test that a discontinuous problem can be initialised with a temperature field
    given as a function."""

    # BUILD
    my_model = F.HydrogenTransportProblemDiscontinuous()

    mat = F.Material(D_0=1, E_D=0, K_S_0=1, E_K_S=0)
    vol1 = F.VolumeSubdomain1D(id=1, borders=[0, 1], material=mat)
    vol2 = F.VolumeSubdomain1D(id=2, borders=[1, 2], material=mat)

    vertices_left = np.linspace(0, 1, num=100, endpoint=False)
    vertices_right = np.linspace(1, 2, num=100)
    vertices = np.concatenate([vertices_left, vertices_right])
    my_model.mesh = F.Mesh1D(vertices)
    my_model.mesh = F.Mesh1D(vertices)

    my_model.subdomains = [vol1, vol2]

    my_model.method_interface = F.InterfaceMethod.penalty
    my_model.interfaces = [
        F.Interface(id=5, subdomains=[vol1, vol2], penalty_term=100),
    ]

    H = F.Species("H", subdomains=my_model.volume_subdomains)
    my_model.species = [H]

    V = fem.functionspace(my_model.mesh.mesh, ("Lagrange", 1))
    u = fem.Function(V)
    u.interpolate(lambda x: 100 + x[0])
    u.x.array[:] = 100
    my_model.temperature = u

    my_model.settings = F.Settings(
        atol=1e-10,
        rtol=1e-09,
        transient=False,
    )

    my_model.initialise()


def test_wrong_element_for_immobile_species():
    """Test that an error is raised when an immobile species is defined on a subdomain
    with an element that is incorrect."""
    my_model = F.HydrogenTransportProblem()

    with pytest.raises(ValueError, match="element_immobile should be in"):
        my_model.element_immobile = "coucou"


@pytest.mark.parametrize(
    "element_type, expected_element", [("CG", "CG"), ("DG", "DG"), ("P", "CG")]
)
def test_element_for_immobile_species(element_type, expected_element):
    """Test that the element for immobile species is correctly set when the user sets it
    to CG or DG."""
    my_model = F.HydrogenTransportProblem()

    my_model.element_immobile = element_type
    assert my_model.element_immobile == expected_element


def test_nb_dofs_dg_or_cg():
    """Test that the number of dofs is different when using CG or DG elements for
    immobile species."""

    # BUILD
    my_model = F.HydrogenTransportProblem()

    mat = F.Material(D_0=1, E_D=0, K_S_0=1, E_K_S=0)
    vol = F.VolumeSubdomain1D(id=1, borders=[0, 1], material=mat)

    vertices = np.linspace(0, 1, num=11)
    my_model.mesh = F.Mesh1D(vertices)

    my_model.subdomains = [vol]

    H = F.Species("H", subdomains=my_model.volume_subdomains, mobile=False)
    my_model.species = [H]

    my_model.temperature = 600

    # CG case
    my_model.element_immobile = "CG"
    my_model.define_function_spaces()
    nb_dofs_cg = my_model.function_space.sub(0).dofmap.index_map.size_global

    # DG case
    my_model.element_immobile = "DG"
    my_model.define_function_spaces()
    nb_dofs_dg = my_model.function_space.sub(0).dofmap.index_map.size_global

    # TEST
    assert nb_dofs_dg > nb_dofs_cg


@pytest.mark.parametrize(
    "dofs",
    [
        np.array([3, 1, 4, 5], dtype=np.int32),
        [np.array([3, 1], dtype=np.int32), np.array([4, 5], dtype=np.int32)],
    ],
)
def test_collapsed_dofs_is_one_flat_array(dofs):
    """The collapse dof map is flat whether DOLFINx gives one array or a list."""
    # RUN
    flat = F.hydrogen_transport_problem._collapsed_dofs(dofs)

    # TEST
    np.testing.assert_array_equal(flat, [3, 1, 4, 5])


@pytest.mark.parametrize(
    "temperature",
    [
        lambda t: 500 + 100 * t,
        lambda x, t: 500 + 100 * t + 0 * x[0],
    ],
    ids=["constant_in_space", "function_of_space"],
)
def test_change_of_var_conserves_inventory_with_transient_temperature(temperature):
    """With no flux through the boundaries the concentration cannot change, even if the
    temperature, and therefore the solubility, does (issue #956)"""
    my_model = F.HydrogenTransportProblemDiscontinuousChangeVar()
    my_model.mesh = F.Mesh1D(np.linspace(0, 1, 11))
    material = F.Material(D_0=1, E_D=0, K_S_0=1, E_K_S=0.2)
    volume = F.VolumeSubdomain1D(id=1, borders=[0, 1], material=material)
    left = F.SurfaceSubdomain1D(id=1, x=0)
    my_model.subdomains = [volume, left]

    H = F.Species("H")
    my_model.species = [H]
    my_model.temperature = temperature
    my_model.settings = F.Settings(atol=1e-10, rtol=1e-10, final_time=1, stepsize=0.25)

    my_model.initialise()

    # uniform initial concentration of 2: the solved variable is c / K_S(T(t=0))
    K_S_initial = np.exp(-0.2 / (F.k_B * 500))
    my_model.u_n.x.array[:] = 2 / K_S_initial

    my_model.run()

    computed = H.post_processing_solution.x.array
    np.testing.assert_allclose(computed, 2, rtol=1e-8)
