"""Regression tests for meshes whose partitioning across MPI processes changed the
results: an interface or a manifold on a process boundary.

They run on two MPI engines with ipyparallel, as ``test_mesh.py`` does, so that they
are exercised by a plain ``pytest`` run. The functions sent to the engines import
everything they use.
"""

import logging
from pathlib import Path

import numpy as np
import pytest

ipp = pytest.importorskip("ipyparallel")

REPO_ROOT = str(Path(__file__).resolve().parents[1])


@pytest.fixture(scope="module")
def cluster():
    cluster = ipp.Cluster(engines="mpi", n=2, log_level=logging.ERROR)
    rc = cluster.start_and_connect_sync()
    yield rc
    cluster.stop_cluster_sync()


def run_on_engines(cluster, function, *args):
    query = cluster[:].apply_async(function, *args)
    query.wait()
    assert query.successful(), query.error
    return query.get()


def test_mesh1d_ghosts_the_cells_across_process_boundaries(cluster):
    """Every owned vertex of a ``Mesh1D`` is connected to all its cells on the process
    that owns it, so that an interior facet on a process boundary is still interior."""

    def connected_cells():
        import numpy as np

        import festim as F

        vertices = np.linspace(0.0, 1.0, 21)
        mesh = F.Mesh1D(vertices).mesh
        mesh.topology.create_connectivity(0, 1)
        mesh.topology.create_connectivity(1, 0)
        vertex_to_cell = mesh.topology.connectivity(0, 1)
        # the number of cells of each owned vertex, and how many it should have
        owned = range(mesh.topology.index_map(0).size_local)
        x = mesh.geometry.x[mesh.geometry.dofmap[:, :2].ravel(), 0]
        x_of_vertex = dict(zip(mesh.topology.connectivity(1, 0).array, x))
        found = [len(vertex_to_cell.links(v)) for v in owned]
        expected = [
            1
            if np.isclose(x_of_vertex[v], 0.0) or np.isclose(x_of_vertex[v], 1.0)
            else 2
            for v in owned
        ]
        return found, expected

    for found, expected in run_on_engines(cluster, connected_cells):
        assert found == expected


def test_1d_interface_on_a_process_boundary(cluster):
    """Two materials joined by an interface at x = 0.5, with 20 cells split over two
    processes so that the interface is the process boundary. Without ghost cells the
    interface terms were dropped and the solver did not converge. By conservation the
    outflow on the left is the source plus the inflow on the right."""

    def left_outflow():
        import numpy as np

        import festim as F

        S, g = 3.0, 0.7
        model = F.HydrogenTransportProblemDiscontinuous()
        model.mesh = F.Mesh1D(np.linspace(0.0, 1.0, 21))
        left_volume = F.VolumeSubdomain1D(
            id=1,
            borders=[0.0, 0.5],
            material=F.Material(D_0=2.0, E_D=0.0, K_S_0=1.0, E_K_S=0.0),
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
        model.exports = [F.SurfaceFlux(H, left)]
        model.initialise()
        model.run()
        return model.exports[0].data[-1], S + g

    for flux, expected in run_on_engines(cluster, left_outflow):
        # the gradient flux misses the source in the cell next to the surface
        assert np.isclose(flux, expected, rtol=0.05)


def test_manifold_boundary_on_a_process_boundary(cluster):
    """The submesh of a manifold can be ghosted on one side of a process boundary
    only, so that a point inside it has a single local cell. Only its two ends are on
    its boundary."""

    def boundary_points():
        from mpi4py import MPI

        import numpy as np
        from dolfinx.mesh import create_submesh, create_unit_square, locate_entities

        import festim as F

        # n = 5 puts the process boundary of the submesh where it is ghosted on one
        # side only
        mesh = create_unit_square(MPI.COMM_WORLD, 5, 5)
        mesh.topology.create_connectivity(1, 2)
        facets = locate_entities(mesh, 1, lambda x: np.isclose(x[0], 0.0))
        submesh = create_submesh(mesh, 1, facets)[0]
        everywhere = F.SurfaceSubdomain(
            id=1, dim=0, locator=lambda x: np.full_like(x[0], True, dtype=bool)
        )
        found = everywhere.locate_boundary_facet_indices(submesh)
        owned = found[found < submesh.topology.index_map(0).size_local]
        return MPI.COMM_WORLD.allreduce(len(owned))

    for n_points in run_on_engines(cluster, boundary_points):
        assert n_points == 2


def test_interior_manifold_on_a_process_boundary(cluster):
    """An interior manifold is recognised as such in parallel, although a ghost facet
    on the outer edge of the ghost layer has a single local cell."""

    def is_interior(repo_root):
        import sys

        sys.path.insert(0, repo_root)
        from test.system_tests.test_codim1_interface import build

        model, (_left, _right, gamma), _ = build(n=20)
        model.initialise()
        return model.manifold_is_interior(gamma)

    assert all(run_on_engines(cluster, is_interior, REPO_ROOT))
