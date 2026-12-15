"""Derived quantities compile their forms once, and still follow the values of the
solution and of the temperature-dependent coefficients at every time step."""

import numpy as np
import pytest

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

    # rebuild every form at every time step, as before
    monkeypatch.setattr(
        F.DerivedQuantity, "compiled_form", lambda self, name, build: build()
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
def test_forms_are_compiled_once(make_problem, monkeypatch):
    builds = []
    original = F.DerivedQuantity.compiled_form

    def counting(self, name, build):
        def counted_build():
            builds.append((self.title, name))
            return build()

        return original(self, name, counted_build)

    monkeypatch.setattr(F.DerivedQuantity, "compiled_form", counting)
    model = _run(make_problem)

    for export in model.exports:
        assert isinstance(export, CACHED_EXPORTS)
        names = [name for title, name in builds if title == export.title]
        # one form per quantity (two for averages), however many time steps
        assert len(names) == len(set(names)), export.title
        assert len(names) == (2 if "Average" in export.title else 1), export.title


@pytest.mark.parametrize(
    "make_problem", [_single_material_problem, _multi_material_problem]
)
def test_forms_follow_a_new_initialisation(make_problem):
    """Initialising a model again creates new solution functions: the forms must be
    compiled again from them, not reused from the previous run."""

    def new_bc_value(t):
        return 2 + 3 * t

    model = make_problem()
    model.initialise()
    model.run()
    model.boundary_conditions[0].value = new_bc_value
    model.initialise()
    model.run()

    fresh = make_problem()
    fresh.boundary_conditions[0].value = new_bc_value
    fresh.initialise()
    fresh.run()

    for export, fresh_export in zip(model.exports, fresh.exports):
        scale = np.max(np.abs(fresh_export.data))
        assert np.allclose(
            export.data, fresh_export.data, rtol=1e-12, atol=1e-12 * scale
        ), export.title


def test_compiled_form_is_built_once_until_reset():
    class Quantity(F.DerivedQuantity):
        title = "test"

        def compute(self):
            pass

    quantity = Quantity()
    builds = []

    def build():
        builds.append(1)
        return object()

    first = quantity.compiled_form("form", build)
    assert quantity.compiled_form("form", build) is first
    assert len(builds) == 1
    quantity.compiled_form("other form", build)
    assert len(builds) == 2

    quantity.reset_compiled_forms()
    assert quantity.compiled_form("form", build) is not first
    assert len(builds) == 3
