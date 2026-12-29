"""A problem can be modified and initialised again, eg. for a parametric study or a mesh
convergence study. Whatever was created by the first call to ``initialise()`` must not
leak into the second one."""

import warnings

import numpy as np
import pytest

import festim as F

HYDROGEN_PROBLEMS = [
    F.HydrogenTransportProblem,
    F.HydrogenTransportProblemDiscontinuous,
]


def permeation_model(problem_class, n_cells=10):
    """Steady-state permeation through a slab of thickness 1 with D = 1: the flux is
    equal to the difference of concentration between the two sides"""
    my_model = problem_class()
    my_model.mesh = F.Mesh1D(np.linspace(0, 1, n_cells + 1))
    material = F.Material(D_0=1.0, E_D=0.0, K_S_0=1.0, E_K_S=0.0)
    vol = F.VolumeSubdomain1D(id=1, borders=[0, 1], material=material)
    left = F.SurfaceSubdomain1D(id=1, x=0)
    right = F.SurfaceSubdomain1D(id=2, x=1)
    my_model.subdomains = [vol, left, right]
    H = F.Species("H", subdomains=[vol])
    my_model.species = [H]
    my_model.temperature = 500.0
    my_model.boundary_conditions = [
        F.FixedConcentrationBC(left, value=1.0, species=H),
        F.FixedConcentrationBC(right, value=0.0, species=H),
    ]
    my_model.exports = [F.SurfaceFlux(H, right), F.TotalVolume(H, vol)]
    my_model.settings = F.Settings(atol=1e-10, rtol=1e-10, transient=False)
    return my_model


def run(my_model):
    """Runs the model and returns the last value of its derived quantities"""
    my_model.initialise()
    my_model.run()
    return [float(export.data[-1]) for export in my_model.exports]


@pytest.mark.parametrize("problem_class", HYDROGEN_PROBLEMS)
def test_change_mesh(problem_class):
    """Tests that a finer mesh is entirely used: with the meshtags of the first mesh,
    only a part of the second one would be"""
    my_model = permeation_model(problem_class, n_cells=10)
    assert np.allclose(run(my_model), [1.0, 0.5])

    for n_cells in [20, 50]:
        my_model.mesh = F.Mesh1D(np.linspace(0, 1, n_cells + 1))
        assert np.allclose(run(my_model), [1.0, 0.5])


def test_change_mesh_heat_transfer():
    """Same as test_change_mesh for a heat transfer problem"""
    my_model = F.HeatTransferProblem()
    material = F.Material(D_0=1.0, E_D=0.0, thermal_conductivity=2.0)
    vol = F.VolumeSubdomain1D(id=1, borders=[0, 1], material=material)
    left = F.SurfaceSubdomain1D(id=1, x=0)
    right = F.SurfaceSubdomain1D(id=2, x=1)
    my_model.subdomains = [vol, left, right]
    my_model.boundary_conditions = [
        F.FixedTemperatureBC(left, value=300.0),
        F.FixedTemperatureBC(right, value=400.0),
    ]
    my_model.settings = F.Settings(atol=1e-10, rtol=1e-10, transient=False)

    for n_cells in [10, 20]:
        my_model.mesh = F.Mesh1D(np.linspace(0, 1, n_cells + 1))
        my_model.initialise()
        my_model.run()

        coordinates = my_model.u.function_space.tabulate_dof_coordinates()[:, 0]
        assert np.allclose(my_model.u.x.array, 300.0 + 100.0 * coordinates)


@pytest.mark.parametrize("problem_class", HYDROGEN_PROBLEMS)
def test_change_boundary_conditions(problem_class):
    """Tests that the boundary conditions of the first run are not applied anymore"""
    my_model = permeation_model(problem_class)
    left_bc, right_bc = my_model.boundary_conditions
    run(my_model)

    my_model.boundary_conditions = [left_bc]
    assert np.allclose(run(my_model), [0.0, 1.0])

    left_bc.value = 3.0
    my_model.boundary_conditions = [left_bc, right_bc]
    assert np.allclose(run(my_model), [3.0, 1.5])


@pytest.mark.parametrize("problem_class", HYDROGEN_PROBLEMS)
def test_change_subdomains(problem_class):
    """Tests that the volumes and surfaces are tagged again, on the same mesh"""
    my_model = permeation_model(problem_class)
    run(my_model)

    # split the slab in two
    H = my_model.species[0]
    material = my_model.volume_subdomains[0].material
    half_1 = F.VolumeSubdomain1D(id=3, borders=[0, 0.5], material=material)
    half_2 = F.VolumeSubdomain1D(id=4, borders=[0.5, 1], material=material)
    left, right = my_model.surface_subdomains
    my_model.subdomains = [half_1, half_2, left, right]
    H.subdomains = [half_1, half_2]
    if problem_class is F.HydrogenTransportProblemDiscontinuous:
        # large enough for the resistance of the interface to be negligible
        my_model.interfaces = [F.Interface(5, (half_1, half_2), penalty_term=1e4)]
    my_model.exports = [F.SurfaceFlux(H, right), F.TotalVolume(H, half_1)]

    # the concentration goes from 1 to 0.5 in the left half
    assert np.allclose(run(my_model), [1.0, 0.75 * 0.5], rtol=1e-2)


def test_meshtags_given_by_the_user_are_kept():
    """Tests that only the meshtags created by FESTIM are created again"""
    reference = permeation_model(F.HydrogenTransportProblem)
    run(reference)

    my_model = permeation_model(F.HydrogenTransportProblem)
    my_model.mesh = reference.mesh
    my_model.facet_meshtags = reference.facet_meshtags
    my_model.volume_meshtags = reference.volume_meshtags
    for _ in range(2):
        run(my_model)
        assert my_model.facet_meshtags is reference.facet_meshtags
        assert my_model.volume_meshtags is reference.volume_meshtags


def test_traps_are_not_duplicated():
    """Tests that the species and reactions made from the traps are replaced, and that
    the ones given by the user are kept"""
    my_model = F.HydrogenTransportProblem()
    my_model.mesh = F.Mesh1D(np.linspace(0, 1, 11))
    material = F.Material(D_0=1.0, E_D=0.0)
    vol = F.VolumeSubdomain1D(id=1, borders=[0, 1], material=material)
    my_model.subdomains = [vol]
    H = F.Species("H")
    my_model.species = [H]
    trap = F.Trap("trap", H, k_0=1.0, E_k=0.0, p_0=1.0, E_p=0.0, n=1.0, volume=vol)
    my_model.traps = [trap]
    my_model.sources = [F.ParticleSource(1.0, vol, H)]
    my_model.temperature = 500.0
    my_model.exports = [F.TotalVolume(H, vol)]
    my_model.settings = F.Settings(
        atol=1e-10, rtol=1e-10, final_time=1.0, stepsize=0.25
    )

    first = run(my_model)
    assert np.allclose(run(my_model), first)
    assert my_model.species == [H, trap.trapped_concentration]
    assert my_model.reactions == [trap.reaction]

    # nothing is trapped once the trap is removed
    my_model.traps = []
    assert np.allclose(run(my_model), 1.0)
    assert my_model.species == [H]
    assert my_model.reactions == []


def test_no_surface_to_volume_warning():
    """Tests that a user who never set surface_to_volume is not told to remove it"""
    my_model = permeation_model(F.HydrogenTransportProblemDiscontinuous)
    my_model.initialise()

    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="The surface_to_volume attribute")
        my_model.initialise()


def test_change_mesh_with_temperature_export(tmp_path):
    """Tests that a constant temperature is exported on the new mesh"""
    my_model = permeation_model(F.HydrogenTransportProblem, n_cells=10)
    my_model.exports = [F.VTXTemperatureExport(tmp_path / "temperature.bp")]
    my_model.initialise()

    my_model.mesh = F.Mesh1D(np.linspace(0, 1, 21))
    my_model.initialise()

    exported = my_model._temperature_as_function
    assert exported.function_space.mesh is my_model.mesh.mesh
