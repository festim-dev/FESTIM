import logging

from mpi4py import MPI

import dolfinx
import numpy as np
import pytest
from dolfinx import fem

import festim as F

dummy_material = F.Material(D_0=1, E_D=0, name="dummy")


def make_species(mesh, function):
    """A species whose solution is a function interpolated on a dolfinx mesh, with one
    volume subdomain that covers the whole mesh."""
    c = fem.Function(fem.functionspace(mesh, ("Lagrange", 1)))
    c.interpolate(function)
    H = F.Species("H")
    H.post_processing_solution = c

    volume = F.VolumeSubdomain(id=1, material=dummy_material)
    tdim = mesh.topology.dim
    cells = np.arange(mesh.topology.index_map(tdim).size_local, dtype=np.int32)
    return H, volume, dolfinx.mesh.meshtags(mesh, tdim, cells, 1)


def point_values(mesh, function, points):
    H, volume, volume_meshtags = make_species(mesh, function)
    values = []
    for point in points:
        export = F.PointValue(field=H, volume=volume, x0=point)
        export.volume_meshtags = volume_meshtags
        export.compute()
        values.append(export.value)
    return np.array(values)


def make_mesh(dim, size=1.0, quads=False):
    comm = MPI.COMM_WORLD
    if dim == 1:
        return dolfinx.mesh.create_interval(comm, 7, [0, size])
    if dim == 2:
        cell_type = dolfinx.mesh.CellType.triangle
        if quads:
            cell_type = dolfinx.mesh.CellType.quadrilateral
        return dolfinx.mesh.create_rectangle(
            comm, [[0, 0], [size, size]], [7, 7], cell_type=cell_type
        )
    cell_type = dolfinx.mesh.CellType.tetrahedron
    if quads:
        cell_type = dolfinx.mesh.CellType.hexahedron
    return dolfinx.mesh.create_box(
        comm, [[0, 0, 0], [size, size, size]], [4, 4, 4], cell_type=cell_type
    )


@pytest.mark.parametrize("size", [1e3, 1, 1e-3, 1e-5, 1e-6, 1e-9])
@pytest.mark.parametrize(
    "dim, quads", [(1, False), (2, False), (2, True), (3, False), (3, True)]
)
def test_value_does_not_depend_on_the_size_of_the_mesh(dim, quads, size):
    """The right cell has to be found on a mesh of any size, unlike with the absolute
    tolerance of dolfinx.geometry.compute_colliding_cells."""

    def function(x):
        # not a sum of functions of x, y and z: the interpolant of a sum is the same
        # in the two triangles of a square, which would hide the use of a wrong cell
        return np.sin(4 * x[0]) * (1 + x[1] ** 2) * np.cos(2 * x[2] + x[0])

    points = np.random.default_rng(0).random((50, dim))
    reference = point_values(make_mesh(dim, quads=quads), function, points)
    values = point_values(
        make_mesh(dim, size, quads), lambda x: function(x / size), points * size
    )

    assert np.allclose(values, reference, rtol=1e-6, atol=1e-8)
    # up to the interpolation error on the coarse mesh
    exact_values = function(np.pad(points, ((0, 0), (0, 3 - dim))).T)
    assert np.allclose(values, exact_values, atol=0.5)


@pytest.mark.parametrize("size", [1, 1e-6])
def test_linear_function_is_exact_including_on_the_boundary(size):
    points = np.array([[0, 0], [1, 1], [1, 0.3], [2 / 7, 3 / 7], [0.123, 0.456]])
    values = point_values(
        make_mesh(2, size),
        lambda x: 1 + 2 * x[0] / size - 3 * x[1] / size,
        points * size,
    )
    assert np.allclose(values, 1 + 2 * points[:, 0] - 3 * points[:, 1])


def permeation_problem(problem_class, x0, **kwargs):
    """Two layers of 1 (left) and 2 (right) with a jump in solubility for the
    discontinuous problem classes, and c = 1 and c = 0 on the outer surfaces."""
    K_S = (1.0, 1.0) if problem_class is F.HydrogenTransportProblem else (1.0, 4.0)
    model = problem_class()
    model.mesh = F.Mesh1D(np.linspace(0, 3, 31))
    volumes = [
        F.VolumeSubdomain1D(
            id=i + 1,
            borders=borders,
            material=F.Material(D_0=1, E_D=0, K_S_0=K_S[i], E_K_S=0),
        )
        for i, borders in enumerate([[0, 1], [1, 3]])
    ]
    left = F.SurfaceSubdomain1D(id=3, x=0)
    right = F.SurfaceSubdomain1D(id=4, x=3)
    model.subdomains = [*volumes, left, right]
    H = F.Species("H", subdomains=volumes)
    model.species = [H]
    if problem_class is not F.HydrogenTransportProblem:
        model.surface_to_volume = {left: volumes[0], right: volumes[1]}
        model.interfaces = [F.Interface(id=5, subdomains=volumes, penalty_term=1e6)]
    model.temperature = 500
    model.boundary_conditions = [
        F.FixedConcentrationBC(left, value=1, species=H),
        F.FixedConcentrationBC(right, value=0, species=H),
    ]
    model.settings = F.Settings(atol=1e-10, rtol=1e-10, transient=False)
    model.exports = [
        F.PointValue(field=H, volume=volume, x0=x, **kwargs)
        for volume, x in zip(volumes, x0)
    ]

    def exact(i, x):
        # c/K_S is continuous and the flux is uniform
        flux = 1 / (1 / K_S[0] + 2 / K_S[1])
        return 1 - flux * x if i == 0 else flux * (3 - x)

    return model, exact


@pytest.mark.parametrize(
    "problem_class",
    [
        F.HydrogenTransportProblem,
        F.HydrogenTransportProblemDiscontinuous,
        F.HydrogenTransportProblemDiscontinuousChangeVar,
    ],
)
def test_against_exact_solution(problem_class):
    """x = 0.33 and x = 1.77 are inside of a cell. x = 1 is the interface, where the
    concentration has two values in the discontinuous problems."""
    for x0 in [(0.33, 1.77), (1, 1)]:
        model, exact = permeation_problem(problem_class, x0)
        model.initialise()
        model.run()

        for i, x in enumerate(x0):
            assert np.isclose(model.exports[i].value, exact(i, x), rtol=1e-4)


@pytest.mark.parametrize("position", [0, 1e-6])
def test_species_on_a_point_and_on_a_line(position):
    """The mesh of the species has fewer dimensions than the mesh of the problem."""
    material = F.Material(D_0=1, E_D=0)
    size = 1e-6

    # 0D: a point of a 1D mesh, with a source only
    point = F.VolumeSubdomain(
        id=2,
        dim=0,
        material=material,
        locator=lambda x: np.isclose(x[0], position, atol=1e-12),
    )
    bulk = F.VolumeSubdomain1D(id=1, borders=[0, size], material=material)
    H, H_point = F.Species("H", subdomains=[bulk]), F.Species("P", subdomains=[point])
    model = F.HydrogenTransportProblemDiscontinuous(
        mesh=F.Mesh1D(np.linspace(0, size, 5)),
        subdomains=[bulk, point],
        species=[H, H_point],
        temperature=500,
        sources=[F.ParticleSource(value=3, species=H_point, volume=point)],
        settings=F.Settings(atol=1e-12, rtol=1e-12, final_time=2, stepsize=1),
        exports=[F.PointValue(field=H_point, volume=point, x0=position)],
    )
    model.initialise()
    model.run()
    assert np.isclose(model.exports[0].value, 6)

    model.exports[0].x0 = size / 2
    with pytest.raises(ValueError, match="the point is not in volume 2"):
        model.initialise()

    # 1D: a side of a square, with fixed concentrations at its ends
    side = F.VolumeSubdomain(
        id=2,
        dim=1,
        material=material,
        locator=lambda x: np.isclose(x[0], position, atol=1e-12),
    )
    bulk = F.VolumeSubdomain(
        id=1, material=material, locator=lambda x: np.full_like(x[0], True, dtype=bool)
    )
    ends = [
        F.SurfaceSubdomain(
            id=i + 3, dim=0, locator=lambda x, y=y: np.isclose(x[1], y, atol=1e-12)
        )
        for i, y in enumerate([0, size])
    ]
    H, H_side = F.Species("H", subdomains=[bulk]), F.Species("S", subdomains=[side])
    model = F.HydrogenTransportProblemDiscontinuous(
        mesh=F.Mesh(make_mesh(2, size)),
        subdomains=[bulk, side, *ends],
        species=[H, H_side],
        temperature=500,
        boundary_conditions=[
            F.FixedConcentrationBC(subdomain=end, value=value, species=H_side)
            for end, value in zip(ends, [1, 3])
        ],
        settings=F.Settings(atol=1e-12, rtol=1e-12, final_time=1, stepsize=1),
        exports=[F.PointValue(field=H_side, volume=side, x0=[position, 0.3 * size])],
    )
    model.initialise()
    model.run()
    assert np.isclose(model.exports[0].value, 1.6)


def test_initialise_again_after_changing_the_point():
    model, exact = permeation_problem(F.HydrogenTransportProblem, (0.33, 1.77))
    model.initialise()
    model.run()

    model.exports[0].x0 = 0.71
    model.initialise()
    model.run()

    assert np.isclose(model.exports[0].value, exact(0, 0.71))
    assert np.isclose(model.exports[1].value, exact(1, 1.77))
    assert len(model.exports[0].data) == 1


def test_file_and_data_of_a_transient_problem(tmp_path):
    filename = str(tmp_path / "point.csv")
    model, _ = permeation_problem(F.HydrogenTransportProblem, (0.33, 1.77))
    export = model.exports[0]
    export.filename = filename
    model.settings.transient = True
    model.settings.final_time = 0.3
    model.settings.stepsize = 0.1
    model.initialise()
    model.run()

    data = np.genfromtxt(filename, delimiter=",", skip_header=1)
    assert np.allclose(data[:, 0], export.t)
    assert np.allclose(data[:, 1], export.data)
    assert np.all(np.diff(export.data) > 0)
    with open(filename) as file:
        assert file.readline().strip() == "t(s),H value at (0.33) volume 1"


@pytest.mark.parametrize(
    "problem_class",
    [F.HydrogenTransportProblem, F.HydrogenTransportProblemDiscontinuous],
)
@pytest.mark.parametrize("x", [-0.1, 1.05, 2, 4])
def test_point_outside_of_the_volume(problem_class, x):
    """The error is raised before the simulation starts."""
    model, _ = permeation_problem(problem_class, (x, 2))
    with pytest.raises(ValueError, match="the point is not in volume 1"):
        model.initialise()


def test_wrong_number_of_coordinates():
    model, _ = permeation_problem(F.HydrogenTransportProblem, ([0.5, 0.5], 2))
    with pytest.raises(ValueError, match=r"2 coordinate\(s\) but the mesh has 1"):
        model.initialise()


@pytest.mark.parametrize("x0", [[], [1, 2, 3, 4], [[0.1, 0.2]]])
def test_invalid_x0(x0):
    with pytest.raises(ValueError, match="between 1 and 3 coordinates"):
        F.PointValue(field=F.Species("H"), volume=None, x0=x0)


def test_title():
    volume = F.VolumeSubdomain(id=2, material=dummy_material)
    export = F.PointValue(field=F.Species("H"), volume=volume, x0=[1e-6, 0.5])
    assert export.title == "H value at (1e-06, 0.5) volume 2"


def test_in_parallel():
    """Every process gets the same value, equal to the one computed in serial, for
    points inside of the share of each process and on the boundary between them."""
    ipp = pytest.importorskip("ipyparallel")

    def compute_values():
        from mpi4py import MPI

        import numpy as np
        from dolfinx.mesh import create_unit_square

        import festim as F

        points = [[x, y] for x in np.linspace(0, 1, 9) for y in (0, 0.37, 1)]

        model = F.HydrogenTransportProblem()
        model.mesh = F.Mesh(create_unit_square(MPI.COMM_WORLD, 8, 8))
        volume = F.VolumeSubdomain(id=1, material=F.Material(D_0=1, E_D=0))
        left = F.SurfaceSubdomain(id=1, locator=lambda x: np.isclose(x[0], 0))
        right = F.SurfaceSubdomain(id=2, locator=lambda x: np.isclose(x[0], 1))
        model.subdomains = [volume, left, right]
        H = F.Species("H")
        model.species = [H]
        model.temperature = 500
        model.boundary_conditions = [
            F.FixedConcentrationBC(left, value=1, species=H),
            F.FixedConcentrationBC(right, value=3, species=H),
        ]
        model.settings = F.Settings(atol=1e-10, rtol=1e-10, transient=False)
        model.exports = [F.PointValue(H, volume, x0=point) for point in points]
        model.initialise()
        model.run()
        return points, [export.value for export in model.exports]

    cluster = ipp.Cluster(engines="mpi", n=2, log_level=logging.ERROR)
    rc = cluster.start_and_connect_sync()
    try:
        query = rc[:].apply_async(compute_values)
        query.wait()
        assert query.successful(), query.error
        results = query.get()
    finally:
        cluster.stop_cluster_sync()

    assert len(results) == 2
    for points, values in results:
        assert np.allclose(values, [1 + 2 * x for x, _ in points])
