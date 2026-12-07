from mpi4py import MPI

import dolfinx
import numpy as np
import pytest
import ufl
from dolfinx import fem

import festim as F
from festim.helpers import as_fenics_constant

test_mesh = F.Mesh1D(vertices=np.array([0.0, 1.0, 2.0, 3.0, 4.0]))


def test_define_diffusion_coefficient():
    """Test that the diffusion coefficient is correctly defined."""
    T, D_0, E_D = 10, 1.2, 0.5
    dum_spe = F.Species("dummy")
    my_mat = F.Material(D_0=D_0, E_D=E_D)
    D = my_mat.get_diffusion_coefficient(test_mesh.mesh, T, species=dum_spe)

    D_analytical = D_0 * np.exp(-E_D / F.k_B / T)

    assert np.isclose(float(D), D_analytical)


def test_define_porous_diffusion_coefficient():
    """Test that the diffusion coefficient is correctly defined for a porous media."""
    T, D_0, E_D, porosity, tortuosity = 500, 1.2, 0.5, 0.36, 2.78
    dum_spe = F.Species("dummy")
    my_por_mat = F.PorousMaterial(
        D_0=D_0, E_D=E_D, porosity=porosity, tortuosity=tortuosity
    )
    D = my_por_mat.get_diffusion_coefficient(test_mesh.mesh, T, species=dum_spe)

    D_analytical = porosity / tortuosity * D_0 * np.exp(-E_D / F.k_B / T)

    assert np.isclose(float(D), D_analytical)


def test_multispecies_dict_strings():
    """Test that the diffusion coefficient is correctly defined when keys are
    strings."""
    T = 500
    D_0_A, D_0_B = 1, 2
    E_D_A, E_D_B = 0.1, 0.2
    A, B = F.Species("A"), F.Species("B")

    my_mat = F.Material(D_0={"A": D_0_A, "B": D_0_B}, E_D={"A": E_D_A, "B": E_D_B})
    D_A = my_mat.get_diffusion_coefficient(test_mesh.mesh, T, species=A)
    D_B = my_mat.get_diffusion_coefficient(test_mesh.mesh, T, species=B)

    D = [float(D_A), float(D_B)]

    D_A_analytical = D_0_A * np.exp(-E_D_A / F.k_B / T)
    D_B_analytical = D_0_B * np.exp(-E_D_B / F.k_B / T)

    D_analytical = [D_A_analytical, D_B_analytical]

    assert np.isclose(D, D_analytical).all()


def test_multispecies_dict_objects():
    """Test that the diffusion coefficient is correctly defined when keys are
    festim.Species objects."""
    T = 500
    D_0_A, D_0_B = 1, 2
    E_D_A, E_D_B = 0.1, 0.2

    A = F.Species("A")
    B = F.Species("B")

    my_mat = F.Material(D_0={A: D_0_A, B: D_0_B}, E_D={A: E_D_A, B: E_D_B})
    D_A = my_mat.get_diffusion_coefficient(test_mesh.mesh, T, species=A)
    D_B = my_mat.get_diffusion_coefficient(test_mesh.mesh, T, species=B)
    D = [float(D_A), float(D_B)]

    D_A_analytical = D_0_A * np.exp(-E_D_A / F.k_B / T)
    D_B_analytical = D_0_B * np.exp(-E_D_B / F.k_B / T)

    D_analytical = [D_A_analytical, D_B_analytical]

    assert np.isclose(D, D_analytical).all()


def test_multispecies_porous_dict_objects_and_strings():
    """Test that the diffusion coefficient is correctly defined for a porous media when
    keys are a mix of festim.Species objects and strings."""
    T = 500
    D_0_A, D_0_B = 1, 2
    E_D_A, E_D_B = 0.1, 0.2
    porosity, tortuosity = 0.36, 2.78

    A = F.Species("A")
    B = F.Species("B")

    my_por_mat = F.PorousMaterial(
        D_0={A: D_0_A, "B": D_0_B},
        E_D={A: E_D_A, "B": E_D_B},
        porosity=porosity,
        tortuosity=tortuosity,
    )
    D_A = my_por_mat.get_diffusion_coefficient(test_mesh.mesh, T, species=A)
    D_B = my_por_mat.get_diffusion_coefficient(test_mesh.mesh, T, species=B)
    D = [float(D_A), float(D_B)]

    D_A_analytical = porosity / tortuosity * D_0_A * np.exp(-E_D_A / F.k_B / T)
    D_B_analytical = porosity / tortuosity * D_0_B * np.exp(-E_D_B / F.k_B / T)

    D_analytical = [D_A_analytical, D_B_analytical]

    assert np.isclose(D, D_analytical).all()


def test_multispecies_dict_objects_and_strings():
    """Test that the diffusion coefficient is correctly defined when keys are a mix of
    festim.Species objects and strings."""
    T = 500
    D_0_A, D_0_B = 1, 2
    E_D_A, E_D_B = 0.1, 0.2

    A = F.Species("A")
    B = F.Species("B")

    my_mat = F.Material(D_0={A: D_0_A, "B": D_0_B}, E_D={A: E_D_A, "B": E_D_B})
    D_A = my_mat.get_diffusion_coefficient(test_mesh.mesh, T, species=A)
    D_B = my_mat.get_diffusion_coefficient(test_mesh.mesh, T, species=B)
    D = [float(D_A), float(D_B)]

    D_A_analytical = D_0_A * np.exp(-E_D_A / F.k_B / T)
    D_B_analytical = D_0_B * np.exp(-E_D_B / F.k_B / T)

    D_analytical = [D_A_analytical, D_B_analytical]

    assert np.isclose(D, D_analytical).all()


def test_multispecies_dict_different_keys():
    """Test that a value error is raised when the keys of the D_0 and E_D are not the
    same."""
    A = F.Species("A")
    my_mat = F.Material(D_0={"A": 1, "B": 2}, E_D={"A": 0.1, "B": 0.2, "C": 0.3})

    with pytest.raises(ValueError, match="D_0 and E_D have different keys"):
        my_mat.get_diffusion_coefficient(test_mesh.mesh, 500, species=A)


def test_D_0_type_raises_error():
    """Test that a value error is raised in the get_diffusion_coefficient function."""
    # TODO remove this when material class is updated
    A = F.Species("A")
    my_mat = F.Material(D_0=[1, 1], E_D=0.1)

    with pytest.raises(ValueError, match="D_0 and E_D must be either floats or dicts"):
        my_mat.get_diffusion_coefficient(test_mesh.mesh, 500, species=A)


def test_error_raised_when_species_not_given_with_dict():
    """Test that a value error is raised when a species has not been given in the
    get_diffusion_coefficient function when using a dict for properties."""
    A = F.Species("A")
    B = F.Species("B")
    my_mat = F.Material(D_0={A: 1, B: 1}, E_D={A: 0.1, B: 0.1})

    with pytest.raises(
        ValueError, match="species must be provided if D_0 and E_D are dicts"
    ):
        my_mat.get_diffusion_coefficient(test_mesh.mesh, 500)


def test_error_raised_when_species_not_not_in_D_0_dict():
    """Test that a value error is raised when a species has not been given but has no
    value in the dict."""
    A = F.Species("A")
    B = F.Species("B")
    J = F.Species("J")
    my_mat = F.Material(D_0={A: 1, B: 1}, E_D={A: 0.1, B: 0.1})

    with pytest.raises(ValueError, match="J is not in D_0 keys"):
        my_mat.get_diffusion_coefficient(test_mesh.mesh, 500, species=J)


def test_D_0_raises_ValueError_if_species_not_provided_in_dict():
    """Test that a value error is raised in the get_diffusion_coefficient function."""
    # TODO remove this when material class is updated
    A = F.Species("A")
    B = F.Species("B")
    my_mat = F.Material(D_0={A: 1, B: 2}, E_D=1)

    with pytest.raises(ValueError, match="species must be provided if D_0 is a dict"):
        my_mat.get_D_0()


def test_D_0_raises_ValueError_if_species_given_not_in_dict_keys():
    """Test that a value error is raised in the get_diffusion_coefficient function."""
    # TODO remove this when material class is updated
    A = F.Species("A")
    B = F.Species("B")
    J = F.Species("J")
    my_mat = F.Material(D_0={A: 1, B: 2}, E_D=1)

    with pytest.raises(ValueError, match="J is not in D_0 keys"):
        my_mat.get_D_0(species=J)


def test_raises_TypeError_when_D_0_is_not_correct_type():
    """Test that a TypeError is raised when D_0 is not a float or a dict."""

    my_mat = F.Material(D_0=[1, 2], E_D=1)

    with pytest.raises(TypeError, match="D_0 must be either a float, int or a dict"):
        my_mat.get_D_0()


def test_E_D_raises_ValueError_if_species_not_provided_in_dict():
    """Test that a value error is raised in the get_diffusion_coefficient function."""
    # TODO remove this when material class is updated
    A = F.Species("A")
    B = F.Species("B")
    my_mat = F.Material(D_0=1, E_D={A: 1, B: 2})

    with pytest.raises(ValueError, match="species must be provided if E_D is a dict"):
        my_mat.get_E_D()


def test_E_D_raises_ValueError_if_species_given_not_in_dict_keys():
    """Test that a value error is raised in the get_diffusion_coefficient function."""
    # TODO remove this when material class is updated
    A = F.Species("A")
    B = F.Species("B")
    J = F.Species("J")
    my_mat = F.Material(D_0=1, E_D={A: 1, B: 2})

    with pytest.raises(ValueError, match="J is not in E_D keys"):
        my_mat.get_E_D(species=J)


def test_raises_TypeError_when_E_D_is_not_correct_type():
    """Test that a TypeError is raised when E_D is not a float or a dict."""

    my_mat = F.Material(D_0=1, E_D=[1, 2])

    with pytest.raises(TypeError, match="E_D must be either a float, int or a dict"):
        my_mat.get_E_D()


@pytest.mark.parametrize(
    "input_value",
    [
        1.0,
        1,
        "coucou",
        lambda T: 1.0 + T,
        [1.0, 2.0],
        [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]],
    ],
)
def test_raises_TypeError_when_D_is_not_correct_type(input_value):
    """Test that a TypeError is raised when D is not one of the accepted types.

    A scalar is deliberately still rejected: a constant diffusivity goes in as
    ``D_0``/``E_D``. ``D`` takes a ready-made field or an anisotropic tensor.
    """

    with pytest.raises(TypeError, match=r"D must be"):
        F.Material(D=input_value)


@pytest.mark.parametrize(
    "porosity",
    [
        0,
        -1,
        1.1,
    ],
)
def test_porosity_out_of_range(porosity):
    with pytest.raises(ValueError, match="porosity must satisfy 0 < porosity <= 1"):
        F.PorousMaterial(D_0=1, E_D=0, porosity=porosity, tortuosity=2)


@pytest.mark.parametrize(
    "tortuosity",
    [
        0,
        -1,
        0.5,
    ],
)
def test_tortuosity_out_of_range(tortuosity):
    with pytest.raises(
        ValueError, match="tortuosity must be greater than or equal to 1"
    ):
        F.PorousMaterial(D_0=1, E_D=0, porosity=0.4, tortuosity=tortuosity)


@pytest.mark.parametrize(
    "input_por_value",
    [
        {"A": 0.3, "B": 0.5},
        "coucou",
        lambda T: 1.0 + T,
    ],
)
def test_raise_TypeError_when_porosity_is_not_correct_type(input_por_value):
    """Test that nonnumeric porosity raises a TypeError with a clear message."""

    with pytest.raises(TypeError, match=r"porosity must be an int or float"):
        F.PorousMaterial(D_0=1, E_D=0, porosity=input_por_value, tortuosity=2)


@pytest.mark.parametrize(
    "input_tor_value",
    [
        {"A": 3, "B": 2},
        "coucou",
        lambda T: 1.0 + T,
    ],
)
def test_raise_TypeError_when_tortuosity_is_not_correct_type(input_tor_value):
    """Test that nonnumeric tortuosity raises a TypeError with a clear message."""

    with pytest.raises(TypeError, match=r"tortuosity must be an int or float"):
        F.PorousMaterial(D_0=1, E_D=0, porosity=0.4, tortuosity=input_tor_value)


def test_get_diffusion_coefficient_returns_function_when_given_to_D():
    """Test that the diffusion coefficient is correctly defined when D is a function."""

    V = fem.functionspace(test_mesh.mesh, ("Lagrange", 1))
    D = fem.Function(V)
    D.x.array[:] = 2.0

    my_mat = F.Material(D=D)
    D_out = my_mat.get_diffusion_coefficient()

    assert D_out == D


def test_error_raised_when_D_and_D_0_given():
    """Test that a value error is raised when both D and D_0 are given."""

    V = fem.functionspace(test_mesh.mesh, ("Lagrange", 1))
    D_func = fem.Function(V)

    with pytest.raises(
        ValueError,
        match=r"D_0 and D cannot be set at the same time. Please set only one of them.",
    ):
        F.Material(D=D_func, D_0=1)


def test_error_raised_when_D_and_D_0_both_None():
    """Test that a value error is raised when both D and D_0 are None."""

    with pytest.raises(
        ValueError,
        match=r"D_0 and D cannot both be None. Please set one of them.",
    ):
        F.Material()


@pytest.mark.parametrize(
    "D_0, expected",
    [(2.0, False), (np.eye(2), True), ([[2.0, 0.5], [0.5, 1.0]], True)],
    ids=["scalar", "isotropic-tensor", "anisotropic-tensor"],
)
def test_diffusion_tensor_representation(D_0, expected):
    mat = F.Material(D_0=D_0, E_D=0.1)
    assert mat.is_tensor_valued() is expected


@pytest.mark.parametrize(
    "prefactor, species, error",
    [
        ([1.0, 2.0], None, TypeError),
        ({"known": np.eye(2)}, None, ValueError),
        ({"known": np.eye(2)}, F.Species("unknown"), ValueError),
    ],
    ids=["invalid-prefactor", "missing-species", "unknown-species"],
)
def test_tensor_detection_falls_back_without_hiding_prefactor_errors(
    prefactor, species, error
):
    """Shape detection is tolerant, but retrieving invalid prefactors still fails."""
    mat = F.Material(D_0=prefactor, E_D=0.0)
    assert mat.is_tensor_valued(species) is False
    with pytest.raises(error):
        mat.get_D_0(species)


def test_matrix_D_0_keeps_arrhenius():
    """``D_0 exp(-E_D / kT)``, with the exponential scaling every entry."""
    mesh = dolfinx.mesh.create_unit_square(MPI.COMM_WORLD, 4, 4)
    D_0 = np.array([[2.0, 0.5], [0.5, 1.0]])
    E_D, T = 0.2, 400.0
    mat = F.Material(D_0=D_0.tolist(), E_D=E_D)
    D = mat.get_diffusion_coefficient(mesh, as_fenics_constant(T, mesh))
    assert D.ufl_shape == (2, 2)

    V = fem.functionspace(mesh, ("DG", 0, (2, 2)))
    f = fem.Function(V)
    f.interpolate(fem.Expression(D, V.element.interpolation_points))
    expected = D_0 * np.exp(-E_D / (F.k_B * T))
    assert np.allclose(f.x.array.reshape(-1, 2, 2), expected)


def test_matrix_given_as_D():
    mesh = dolfinx.mesh.create_unit_square(MPI.COMM_WORLD, 4, 4)
    mat = F.Material(D=[[3.0, 0.0], [0.0, 1.0]])
    assert mat.is_tensor_valued()
    assert mat.get_diffusion_coefficient(mesh).ufl_shape == (2, 2)


def test_matrix_D_and_D_0_still_mutually_exclusive():
    """The check must survive a matrix, whose truth value is ambiguous."""
    with pytest.raises(ValueError, match="cannot be set at the same time"):
        F.Material(D_0=np.eye(2), E_D=0.0, D=np.eye(2))


@pytest.mark.parametrize("argument", ["D", "D_0"])
@pytest.mark.parametrize("container", [list, tuple, np.asarray])
def test_symbolic_arrays_are_rejected(argument, container):
    """Symbolic entries must never be evaluated into a fixed numeric array."""
    T = fem.Constant(test_mesh.mesh, dolfinx.default_scalar_type(400.0))
    entries = [[ufl.exp(-0.1 / (F.k_B * T)), 0.0], [0.0, 1.0]]
    material = F.Material(**{argument: container(entries)}, E_D=0.0)
    with pytest.raises(TypeError, match="Symbolic array entries"):
        material.get_diffusion_coefficient(test_mesh.mesh, T)


@pytest.mark.parametrize("tensor", [False, True], ids=["scalar", "tensor"])
@pytest.mark.parametrize("temperature_dependent", [False, True])
def test_ufl_diffusivity_is_rejected(tensor, temperature_dependent):
    T = fem.Constant(test_mesh.mesh, dolfinx.default_scalar_type(400.0))
    value = ufl.exp(-0.1 / (F.k_B * T)) if temperature_dependent else ufl.as_ufl(2.0)
    D = ufl.as_matrix([[value, 0.0], [0.0, value]]) if tensor else value
    with pytest.raises(TypeError, match="D must be"):
        F.Material(D=D)
