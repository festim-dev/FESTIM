from collections.abc import Sequence

from mpi4py import MPI

import dolfinx
import numpy as np
import numpy.typing as npt

from festim.exports.volume_quantity import VolumeQuantity
from festim.species import Species
from festim.subdomain.volume_subdomain import VolumeSubdomain


class PointValue(VolumeQuantity):
    """Computes the value of a field at a point of a given volume.

    The point can be anywhere in the volume, it does not have to be a vertex of the
    mesh. On the boundary between two volumes, where the field may be discontinuous,
    ``volume`` sets the side the value is taken from.

    Args:
        field (festim.Species): species for which the value is computed
        volume (festim.VolumeSubdomain): volume subdomain the point belongs to
        x0 (float | Sequence[float]): coordinates of the point, one for each dimension
            of the mesh. A single number can be given in 1D
        filename (str, optional): name of the file to which the value is exported

    Attributes:
        see `festim.VolumeQuantity`
        x0: coordinates of the point
        volume_meshtags: the cell meshtags of the mesh the field is defined on. Is
            ``None`` when the field is defined on a submesh that already coincides
            with the volume subdomain (``festim.HydrogenTransportProblemDiscontinuous``)

    Examples:
        :: testsetup:: PointValue

            import festim as F
            H = F.Species("H")
            material = F.Material(D_0=1, E_D=0)
            volume = F.VolumeSubdomain(id=1, material=material)

        :: testcode:: PointValue

            F.PointValue(field=H, volume=volume, x0=0.5)
            F.PointValue(field=H, volume=volume, x0=[0.5, 0.2], filename="point.csv")
    """

    x0: npt.NDArray[np.float64]
    volume_meshtags: dolfinx.mesh.MeshTags | None = None

    # how far outside of a cell a point may be to count as inside, relative to the size
    # of the cell. This only has to absorb the round-off of the coordinates.
    _tolerance = 1e-6

    def __init__(
        self,
        field: Species | str,
        volume: VolumeSubdomain | int,
        x0: float | Sequence[float] | npt.NDArray,
        filename: str | None = None,
    ) -> None:
        super().__init__(field=field, volume=volume, filename=filename)
        self.x0 = x0

        # set by find_cell
        self._cell = None
        self._owner = None

    @property
    def x0(self):
        return self._x0

    @x0.setter
    def x0(self, value):
        x0 = np.atleast_1d(np.asarray(value, dtype=np.float64))
        if x0.ndim != 1 or not 1 <= x0.size <= 3:
            raise ValueError(f"x0 must have between 1 and 3 coordinates, got {value}")
        self._x0 = x0
        self._owner = None  # the cell has to be searched again

    @property
    def title(self):
        x0 = ", ".join(f"{x:g}" for x in self.x0)
        return f"{self.field.name} value at ({x0}) volume {self.volume.id}"

    @property
    def is_submesh(self) -> bool:
        """Whether the field's solution lives on a submesh of ``volume`` itself, as in
        ``festim.HydrogenTransportProblemDiscontinuous``. See issue #1191."""
        return self.volume in self.field.subdomain_to_post_processing_solution

    @property
    def solution(self):
        if self.is_submesh:
            return self.field.subdomain_to_post_processing_solution[self.volume]
        return self.field.post_processing_solution

    def find_cell(self):
        """Finds the cell of the volume subdomain that contains the point, and the
        process that owns it. The mesh does not move, so this is done only once.

        Raises:
            ValueError: if the number of coordinates is not the dimension of the mesh,
                or if the point is not in the volume subdomain
        """
        mesh = self.solution.function_space.mesh
        if self.x0.size != mesh.geometry.dim:
            raise ValueError(
                f"Cannot compute {self.title}: x0 has {self.x0.size} coordinate(s) "
                f"but the mesh has {mesh.geometry.dim} dimension(s)"
            )

        # a cell is owned by exactly one process, so ghost cells are not needed
        tdim = mesh.topology.dim
        num_owned_cells = mesh.topology.index_map(tdim).size_local
        if self.is_submesh:
            # the mesh of the field is the volume subdomain itself (submesh case)
            cells = np.arange(num_owned_cells, dtype=np.int32)
        else:
            assert self.volume_meshtags is not None, (
                "volume_meshtags must be set before computing the point value"
            )
            cells = self.volume_meshtags.find(self.volume.id)
            cells = cells[cells < num_owned_cells]

        self._cell = self._find_local_cell(mesh, cells)

        # a point on a process boundary is found by several processes: the lowest rank
        # provides the value
        comm = mesh.comm
        owner = comm.allreduce(
            comm.size if self._cell is None else comm.rank, op=MPI.MIN
        )
        if owner == comm.size:
            raise ValueError(
                f"Cannot compute {self.title}: the point is not in volume "
                f"{self.volume.id}"
            )
        self._owner = owner

    def _find_local_cell(self, mesh: dolfinx.mesh.Mesh, cells: npt.NDArray):
        """Returns the one of the given cells that contains the point, None if there is
        no such cell on this process.

        ``dolfinx.geometry.compute_colliding_cells`` is not used here because its
        tolerance is an absolute distance in dolfinx 0.10 and 0.11. With cells of a few
        micrometres it also returns cells next to the point, where the value would be
        extrapolated, or no cell at all. Here all distances are relative to the size of
        the cell.
        """
        point = self._padded_x0
        nodes = mesh.geometry.x[mesh.geometry.dofmap[cells]]  # (cell, node, xyz)
        lower, upper = nodes.min(axis=1), nodes.max(axis=1)
        sizes = (upper - lower).max(axis=1)
        if mesh.topology.dim == 0:
            # the cells of a 0D subdomain are points: compare to the coordinates instead
            sizes[:] = max(np.abs(point).max(), np.finfo(np.float64).tiny)

        margin = self._tolerance * sizes[:, np.newaxis]
        in_bounding_box = np.all(
            (point >= lower - margin) & (point <= upper + margin), axis=1
        )
        for i in np.flatnonzero(in_bounding_box):
            distance = dolfinx.geometry.compute_distance_gjk(
                (nodes[i] - point) / sizes[i], np.zeros((1, 3))
            )
            # versions of dolfinx after 0.11 also return whether it converged
            if isinstance(distance, tuple):
                distance = distance[0]
            if np.linalg.norm(distance) <= self._tolerance:
                return cells[i]
        return None

    @property
    def _padded_x0(self):
        """The point with three coordinates, as DOLFINx expects in any dimension."""
        return np.pad(self.x0, (0, 3 - self.x0.size))

    def compute(self):
        """
        Computes the value of the solution at the point, and appends it to the data
        list. The value is the same on every process.
        """
        if self._owner is None:
            self.find_cell()

        solution = self.solution
        comm = solution.function_space.mesh.comm
        value = None
        if comm.rank == self._owner:
            if solution.function_space.mesh.topology.dim == 0:
                # Function.eval does not support 0D cells, which have a single dof
                dofs = solution.function_space.dofmap.cell_dofs(self._cell)
                value = float(solution.x.array[dofs[0]])
            else:
                value = float(solution.eval(self._padded_x0, self._cell)[0])

        self.value = comm.bcast(value, root=self._owner)
        self.data.append(self.value)
