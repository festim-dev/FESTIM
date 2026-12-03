"""Derived quantities compile their forms once, and still follow the values of the
solution and of the temperature-dependent coefficients at every time step."""

from mpi4py import MPI

import numpy as np
import pytest
import ufl
from dolfinx import fem
from dolfinx.mesh import create_unit_square
from scifem import assemble_scalar

import festim as F

from .test_multi_mat_penalty import generate_mesh

CACHED_EXPORTS = (
    F.SurfaceFlux,
    F.TotalSurface,
    F.AverageSurface,
    F.TotalVolume,
    F.AverageVolume,
)


def _temperature(t):
    # a ramp, so that the diffusion coefficient changes at every time step
    return 300 + 50 * t


def _single_material_problem():
    model = F.HydrogenTransportProblem()
    model.mesh = F.Mesh1D(np.linspace(0, 1, 40))
    material = F.Material(D_0=2.0, E_D=0.2)
    volume = F.VolumeSubdomain1D(id=1, borders=[0, 1], material=material)
    left = F.SurfaceSubdomain1D(id=1, x=0)
    right = F.SurfaceSubdomain1D(id=2, x=1)
    model.subdomains = [volume, left, right]
    H = F.Species("H")
    model.species = [H]
    model.boundary_conditions = [
        F.FixedConcentrationBC(subdomain=left, value=lambda t: 1 + t, species=H),
        F.FixedConcentrationBC(subdomain=right, value=0, species=H),
    ]
    model.temperature = _temperature
    model.exports = [
        F.SurfaceFlux(field=H, surface=left),
        F.SurfaceFlux(field=H, surface=right),
        F.TotalSurface(field=H, surface=left),
        F.AverageSurface(field=H, surface=left),
        F.TotalVolume(field=H, volume=volume),
        F.AverageVolume(field=H, volume=volume),
    ]
    model.settings = F.Settings(atol=1e-10, rtol=1e-10, final_time=1, stepsize=0.1)
    model.show_progress_bar = False
    return model


def _multi_material_problem():
    mesh, mt, ct = generate_mesh(10)
    model = F.HydrogenTransportProblemDiscontinuous()
    model.mesh = F.Mesh(mesh)
    model.volume_meshtags = ct
    model.facet_meshtags = mt
    bottom = F.VolumeSubdomain(3, material=F.Material(D_0=2, E_D=0.2, K_S_0=2, E_K_S=0))
    top = F.VolumeSubdomain(4, material=F.Material(D_0=1, E_D=0.1, K_S_0=4, E_K_S=0))
    top_surface = F.SurfaceSubdomain(id=1)
    bottom_surface = F.SurfaceSubdomain(id=2)
    model.subdomains = [bottom, top, top_surface, bottom_surface]
    model.interfaces = [F.Interface(5, (bottom, top))]
    H = F.Species("H", mobile=True, subdomains=[bottom, top])
    model.species = [H]
    model.boundary_conditions = [
        F.FixedConcentrationBC(top_surface, value=lambda t: 1 + t, species=H),
        F.FixedConcentrationBC(bottom_surface, value=0.0, species=H),
    ]
    model.temperature = _temperature
    model.exports = [
        F.SurfaceFlux(field=H, surface=top_surface),
        F.SurfaceFlux(field=H, surface=bottom_surface),
        F.TotalSurface(field=H, surface=top_surface),
        F.AverageSurface(field=H, surface=top_surface),
        F.TotalVolume(field=H, volume=bottom),
        F.AverageVolume(field=H, volume=top),
    ]
    model.settings = F.Settings(atol=1e-10, rtol=1e-10, final_time=1, stepsize=0.1)
    model.show_progress_bar = False
    return model


def _run(make_problem):
    model = make_problem()
    model.initialise()
    model.run()
    return model


@pytest.mark.parametrize(
    "make_problem", [_single_material_problem, _multi_material_problem]
)
def test_cached_forms_give_the_same_values_as_rebuilt_forms(make_problem, monkeypatch):
    cached = _run(make_problem)

    # compile every form at every time step, as before
    monkeypatch.setattr(
        F.DerivedQuantity,
        "assemble",
        lambda self, ufl_form, entity_maps=None: assemble_scalar(
            fem.form(ufl_form, entity_maps=entity_maps)
        ),
    )
    rebuilt = _run(make_problem)

    for export_cached, export_rebuilt in zip(cached.exports, rebuilt.exports):
        assert len(export_cached.data) == 11
        # identical in serial; in parallel two identical runs can differ by round-off
        scale = np.max(np.abs(export_rebuilt.data))
        assert np.allclose(
            export_cached.data, export_rebuilt.data, rtol=1e-12, atol=1e-12 * scale
        ), export_cached.title
    # the values do change with time, so a stale form would have been caught
    assert len(set(np.round(cached.exports[0].data, 12))) > 5


@pytest.mark.parametrize(
    "make_problem", [_single_material_problem, _multi_material_problem]
)
def test_forms_are_compiled_once(make_problem):
    model = _run(make_problem)

    for export in model.exports:
        assert isinstance(export, CACHED_EXPORTS)
        # 11 exported steps, but one compiled form per quantity (two for averages):
        # a form compiled anew at every step would have filled the cache
        expected = 2 if "Average" in export.title else 1
        assert len(export._compiled_forms) == expected, export.title


class _Quantity(F.DerivedQuantity):
    title = "test"

    def compute(self):
        pass


def test_form_is_compiled_again_when_a_coefficient_is_replaced():
    mesh = create_unit_square(MPI.COMM_WORLD, 4, 4)
    V = fem.functionspace(mesh, ("Lagrange", 1))
    a, b = fem.Function(V), fem.Function(V)
    a.x.array[:] = 2.0
    b.x.array[:] = 3.0
    quantity = _Quantity()

    # the same coefficient, in a rebuilt expression: compiled once
    assert np.isclose(quantity.assemble(a * ufl.dx), 2.0)
    assert np.isclose(quantity.assemble(a * ufl.dx), 2.0)
    assert len(quantity._compiled_forms) == 1
    # its values are updated in place: same compiled form, new value
    a.x.array[:] = 5.0
    assert np.isclose(quantity.assemble(a * ufl.dx), 5.0)
    assert len(quantity._compiled_forms) == 1
    # another coefficient, or another measure: compiled again
    assert np.isclose(quantity.assemble(b * ufl.dx), 3.0)
    assert np.isclose(quantity.assemble(a * ufl.ds), 20.0)
    assert len(quantity._compiled_forms) == 3


def test_number_of_compiled_forms_is_bounded():
    """A form that changes at every step must not pile up compiled forms."""
    mesh = create_unit_square(MPI.COMM_WORLD, 2, 2)
    quantity = _Quantity()
    for i in range(20):
        constant = fem.Constant(mesh, float(i))
        assert np.isclose(quantity.assemble(constant * ufl.dx(domain=mesh)), i)
    assert len(quantity._compiled_forms) == 8
