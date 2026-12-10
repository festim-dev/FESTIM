"""Tests of ``SurfaceFlux(method="consistent")``, the flux the discrete equations
balance at the nodes of a surface."""

from mpi4py import MPI

import numpy as np
import pytest
from dolfinx.mesh import create_unit_square

import festim as F

S = 3.0  # volume source
D = 2.0  # diffusivity


def source_1d_model(problem_class, n_cells: int):
    """Steady -D c'' = S on [0, 1] with c = 0 at both ends. The outflow at each end is
    S / 2 on any mesh, and the P1 solution is exact at the nodes."""
    model = problem_class()
    model.mesh = F.Mesh1D(np.linspace(0.0, 1.0, n_cells + 1))
    material = F.Material(D_0=D, E_D=0.0, K_S_0=1.0, E_K_S=0.0)
    volume = F.VolumeSubdomain1D(id=1, borders=[0.0, 1.0], material=material)
    left = F.SurfaceSubdomain1D(id=1, x=0.0)
    right = F.SurfaceSubdomain1D(id=2, x=1.0)
    model.subdomains = [volume, left, right]
    H = F.Species("H")
    if problem_class is F.HydrogenTransportProblemDiscontinuous:
        H.subdomains = [volume]
    model.species = [H]
    model.temperature = 300.0
    model.sources = [F.ParticleSource(value=S, volume=volume, species=H)]
    model.boundary_conditions = [
        F.FixedConcentrationBC(subdomain=surface, value=0.0, species=H)
        for surface in (left, right)
    ]
    model.settings = F.Settings(atol=1e-12, rtol=1e-12, transient=False)
    return model, H, left, right


@pytest.mark.parametrize(
    "problem_class",
    [
        F.HydrogenTransportProblem,
        F.HydrogenTransportProblemDiscontinuous,
        F.HydrogenTransportProblemDiscontinuousChangeVar,
    ],
)
@pytest.mark.parametrize("n_cells", [4, 10])
def test_consistent_flux_exact_with_a_source(problem_class, n_cells):
    """The consistent flux is S / 2 at each end on any mesh. The gradient flux misses
    the source in the half cell next to the surface: S (1 - h) / 2."""
    model, H, left, right = source_1d_model(problem_class, n_cells)
    consistent = [F.SurfaceFlux(H, s, method="consistent") for s in (left, right)]
    gradient = [F.SurfaceFlux(H, s) for s in (left, right)]
    model.exports = consistent + gradient

    model.initialise()
    model.run()

    h = 1.0 / n_cells
    for export in consistent:
        assert np.isclose(export.data[-1], S / 2, rtol=1e-10)
    for export in gradient:
        assert np.isclose(export.data[-1], S * (1 - h) / 2, rtol=1e-8)


def test_consistent_flux_balance_2d_shared_corners():
    """Unit square with a source, c = 0 on the left, bottom and right faces (which share
    the bottom corners) and an insulated top. The consistent outflows add up to the
    source, and the insulated face has none."""
    mesh = create_unit_square(MPI.COMM_WORLD, 8, 8)
    model = F.HydrogenTransportProblem()
    model.mesh = F.Mesh(mesh)
    volume = F.VolumeSubdomain(id=1, material=F.Material(D_0=D, E_D=0.0))
    left = F.SurfaceSubdomain(id=1, locator=lambda x: np.isclose(x[0], 0.0))
    bottom = F.SurfaceSubdomain(id=2, locator=lambda x: np.isclose(x[1], 0.0))
    right = F.SurfaceSubdomain(id=3, locator=lambda x: np.isclose(x[0], 1.0))
    top = F.SurfaceSubdomain(id=4, locator=lambda x: np.isclose(x[1], 1.0))
    model.subdomains = [volume, left, bottom, right, top]
    H = F.Species("H")
    model.species = [H]
    model.temperature = 300.0
    model.sources = [F.ParticleSource(value=S, volume=volume, species=H)]
    model.boundary_conditions = [
        F.FixedConcentrationBC(subdomain=s, value=0.0, species=H)
        for s in (left, bottom, right)
    ]
    model.settings = F.Settings(atol=1e-12, rtol=1e-12, transient=False)
    consistent = {
        s.id: F.SurfaceFlux(H, s, method="consistent")
        for s in (left, bottom, right, top)
    }
    gradient = {s.id: F.SurfaceFlux(H, s) for s in (left, bottom, right, top)}
    model.exports = list(consistent.values()) + list(gradient.values())

    model.initialise()
    model.run()

    total_consistent = sum(consistent[s.id].data[-1] for s in (left, bottom, right))
    total_gradient = sum(gradient[s.id].data[-1] for s in (left, bottom, right, top))
    assert np.isclose(total_consistent, S, rtol=1e-10)
    assert consistent[top.id].data[-1] == 0.0
    # the gradient fluxes miss the source next to the surfaces
    assert not np.isclose(total_gradient, S, rtol=1e-2)


def test_consistent_flux_weakly_imposed_dirichlet():
    """With Nitsche's method, the consistent flux is the numerical flux of the boundary
    condition, and the outflows add up to the source."""
    model, H, left, right = source_1d_model(F.HydrogenTransportProblem, 10)
    model.boundary_conditions = [
        F.FixedConcentrationBC(
            subdomain=s, value=0.0, species=H, enforce_weakly=True, penalty=10.0
        )
        for s in (left, right)
    ]
    consistent = [F.SurfaceFlux(H, s, method="consistent") for s in (left, right)]
    model.exports = consistent

    model.initialise()
    model.run()

    assert np.isclose(consistent[0].data[-1], consistent[1].data[-1], rtol=1e-10)
    assert np.isclose(consistent[0].data[-1] + consistent[1].data[-1], S, rtol=1e-10)


@pytest.mark.skipif(
    MPI.COMM_WORLD.size > 1,
    reason="this 1D two-material problem does not converge in parallel, with or "
    "without these exports",
)
def test_consistent_flux_two_materials_flux_bc():
    """Two materials with an interface, a source, c = 0 on the left and an imposed
    inflow g on the right. The consistent flux is -g on the right, and S + g on the
    left by conservation, whatever the mesh and the interface method."""
    g = 0.7
    model = F.HydrogenTransportProblemDiscontinuous()
    model.mesh = F.Mesh1D(np.linspace(0.0, 1.0, 21))
    left_volume = F.VolumeSubdomain1D(
        id=1,
        borders=[0.0, 0.5],
        material=F.Material(D_0=D, E_D=0.0, K_S_0=1.0, E_K_S=0.0),
    )
    right_volume = F.VolumeSubdomain1D(
        id=2,
        borders=[0.5, 1.0],
        material=F.Material(D_0=5.0, E_D=0.0, K_S_0=3.0, E_K_S=0.0),
    )
    left = F.SurfaceSubdomain1D(id=1, x=0.0)
    right = F.SurfaceSubdomain1D(id=2, x=1.0)
    model.subdomains = [left_volume, right_volume, left, right]
    model.interfaces = [F.Interface(id=3, subdomains=[left_volume, right_volume])]
    H = F.Species("H", subdomains=[left_volume, right_volume])
    model.species = [H]
    model.temperature = 300.0
    model.sources = [
        F.ParticleSource(value=S, volume=v, species=H)
        for v in (left_volume, right_volume)
    ]
    model.boundary_conditions = [
        F.FixedConcentrationBC(subdomain=left, value=0.0, species=H),
        F.ParticleFluxBC(subdomain=right, value=g, species=H),
    ]
    model.settings = F.Settings(atol=1e-12, rtol=1e-12, transient=False)
    consistent = [F.SurfaceFlux(H, s, method="consistent") for s in (left, right)]
    model.exports = consistent

    model.initialise()
    model.run()

    assert np.isclose(consistent[1].data[-1], -g, rtol=1e-12)
    assert np.isclose(consistent[0].data[-1], S + g, rtol=1e-9)


def test_consistent_flux_two_materials_2d_shared_corner():
    """Unit square split at x = 0.5 into two materials with an interface, a source,
    c = 0 on the left face and on the bottom face of the left material (which share
    the corner (0, 0)) and an imposed inflow g on the right face. The consistent flux
    is -g on the right face, and the two Dirichlet surfaces take out S + g."""
    g = 0.7
    model = F.HydrogenTransportProblemDiscontinuous()
    model.mesh = F.Mesh(create_unit_square(MPI.COMM_WORLD, 8, 8))
    left_volume = F.VolumeSubdomain(
        id=1,
        material=F.Material(D_0=D, E_D=0.0, K_S_0=1.0, E_K_S=0.0),
        locator=lambda x: x[0] <= 0.5 + 1e-14,
    )
    right_volume = F.VolumeSubdomain(
        id=2,
        material=F.Material(D_0=5.0, E_D=0.0, K_S_0=3.0, E_K_S=0.0),
        locator=lambda x: x[0] >= 0.5 - 1e-14,
    )
    left = F.SurfaceSubdomain(id=1, locator=lambda x: np.isclose(x[0], 0.0))
    bottom_left = F.SurfaceSubdomain(
        id=2, locator=lambda x: np.isclose(x[1], 0.0) & (x[0] <= 0.5 + 1e-14)
    )
    right = F.SurfaceSubdomain(id=3, locator=lambda x: np.isclose(x[0], 1.0))
    model.subdomains = [left_volume, right_volume, left, bottom_left, right]
    model.interfaces = [F.Interface(id=4, subdomains=[left_volume, right_volume])]
    H = F.Species("H", subdomains=[left_volume, right_volume])
    model.species = [H]
    model.temperature = 300.0
    model.sources = [
        F.ParticleSource(value=S, volume=v, species=H)
        for v in (left_volume, right_volume)
    ]
    model.boundary_conditions = [
        F.FixedConcentrationBC(subdomain=left, value=0.0, species=H),
        F.FixedConcentrationBC(subdomain=bottom_left, value=0.0, species=H),
        F.ParticleFluxBC(subdomain=right, value=g, species=H),
    ]
    model.settings = F.Settings(atol=1e-10, rtol=1e-10, transient=False)
    consistent = {
        s.id: F.SurfaceFlux(H, s, method="consistent")
        for s in (left, bottom_left, right)
    }
    model.exports = list(consistent.values())

    model.initialise()
    model.run()

    out_left = consistent[left.id].data[-1]
    out_bottom = consistent[bottom_left.id].data[-1]
    assert np.isclose(consistent[right.id].data[-1], -g, rtol=1e-12)
    assert np.isclose(out_left + out_bottom, S + g, rtol=1e-8)
    assert out_left > 0 and out_bottom > 0


def test_consistent_flux_transient_balance_with_trap():
    """1D slab with a trap, c = 1 on the left and a recombination outlet on the right,
    from an empty slab. At every step the consistent flux at the outlet is the
    recombination flux, and absorbed = outflow + d(inventory)/dt."""
    K_r = 1e-2
    model = F.HydrogenTransportProblem()
    model.mesh = F.Mesh1D(np.linspace(0.0, 1.0, 21))
    volume = F.VolumeSubdomain1D(
        id=1, borders=[0.0, 1.0], material=F.Material(D_0=1.0, E_D=0.0)
    )
    left = F.SurfaceSubdomain1D(id=1, x=0.0)
    right = F.SurfaceSubdomain1D(id=2, x=1.0)
    model.subdomains = [volume, left, right]
    H = F.Species("H")
    trapped = F.Species("trapped", mobile=False)
    empty = F.ImplicitSpecies(n=10.0, others=[trapped])
    model.species = [H, trapped]
    model.reactions = [
        F.ArrheniusReaction(
            reactant=[H, empty],
            product=[trapped],
            k_0=10.0,
            E_k=0.0,
            p_0=1.0,
            E_p=0.0,
            volume=volume,
        )
    ]
    model.temperature = 300.0
    model.boundary_conditions = [
        F.FixedConcentrationBC(subdomain=left, value=1.0, species=H),
        F.ParticleFluxBC(
            subdomain=right,
            value=lambda c: -K_r * c**2,
            species=H,
            species_dependent_value={"c": H},
        ),
    ]
    dt = 0.05
    model.settings = F.Settings(
        atol=1e-12, rtol=1e-12, final_time=1.0, stepsize=F.Stepsize(dt)
    )
    absorbed = F.SurfaceFlux(H, left, method="consistent")
    outflow = F.SurfaceFlux(H, right, method="consistent")
    recombination = F.CustomQuantity(
        expr=lambda **kw: K_r * kw["H"] ** 2, subdomain=right, title="K_r c^2"
    )
    inventory = [F.TotalVolume(H, volume), F.TotalVolume(trapped, volume)]
    model.exports = [absorbed, outflow, recombination, *inventory]

    model.initialise()
    model.run()

    assert np.allclose(outflow.data, recombination.data, rtol=1e-10, atol=1e-15)
    total = np.add(inventory[0].data, inventory[1].data)
    dI_dt = np.diff(total, prepend=0.0) / dt  # backward Euler, from an empty slab
    residual = -np.array(absorbed.data) - (np.array(outflow.data) + dI_dt)
    assert np.allclose(residual, 0.0, atol=1e-8 * max(np.abs(absorbed.data)))


def test_method_must_be_valid():
    with pytest.raises(ValueError, match="method should be one of"):
        F.SurfaceFlux(F.Species("H"), F.SurfaceSubdomain(id=1), method="exact")


def test_consistent_flux_needs_set_up():
    export = F.SurfaceFlux(
        F.Species("H"), F.SurfaceSubdomain(id=1), method="consistent"
    )
    with pytest.raises(RuntimeError, match="has not been set up"):
        export.compute(u=None, ds=None)


def test_consistent_flux_not_in_cylindrical_coordinates():
    model, H, _left, right = source_1d_model(F.HydrogenTransportProblem, 4)
    model.mesh = F.Mesh1D(np.linspace(0.0, 1.0, 5), coordinate_system="cylindrical")
    model.exports = [F.SurfaceFlux(H, right, method="consistent")]
    with pytest.raises(NotImplementedError, match="Cartesian"):
        model.initialise()


def test_consistent_flux_of_immobile_species():
    model, H, left, _right = source_1d_model(F.HydrogenTransportProblem, 4)
    trapped = F.Species("trapped", mobile=False)
    model.species = [H, trapped]
    model.settings = F.Settings(atol=1e-12, rtol=1e-12, final_time=1.0, stepsize=0.1)
    model.exports = [F.SurfaceFlux(trapped, left, method="consistent")]
    with pytest.raises(ValueError, match="immobile"):
        model.initialise()
