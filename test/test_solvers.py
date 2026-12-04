import re

from mpi4py import MPI
from petsc4py import PETSc

import numpy as np
import pytest
from dolfinx.mesh import create_unit_cube

import festim as F


def _cube_problem(petsc_options, transient, traps):
    """3D diffusion between c=1 and c=0 on two opposite faces, optionally with a
    trap, so that the presets are tested on the kind of problem they target."""
    model = F.HydrogenTransportProblem(petsc_options=petsc_options)
    model.mesh = F.Mesh(create_unit_cube(MPI.COMM_WORLD, 6, 6, 6))
    material = F.Material(D_0=1.0, E_D=0.0)
    vol = F.VolumeSubdomain(id=1, material=material)
    left = F.SurfaceSubdomain(id=1, locator=lambda x: np.isclose(x[0], 0.0))
    right = F.SurfaceSubdomain(id=2, locator=lambda x: np.isclose(x[0], 1.0))
    model.subdomains = [vol, left, right]
    H = F.Species("H")
    model.species = [H]
    if traps:
        trapped = F.Species("trapped_H", mobile=False)
        empty = F.ImplicitSpecies(n=2.0, others=[trapped])
        model.species.append(trapped)
        model.reactions = [
            F.Reaction(
                reactant=[H, empty],
                product=[trapped],
                k_0=1.0,
                E_k=0.0,
                p_0=0.1,
                E_p=0.0,
                volume=vol,
            )
        ]
    model.boundary_conditions = [
        F.FixedConcentrationBC(subdomain=left, value=1.0, species=H),
        F.FixedConcentrationBC(subdomain=right, value=0.0, species=H),
    ]
    model.temperature = 500.0
    if transient:
        model.settings = F.Settings(
            atol=1e-10, rtol=1e-10, final_time=0.03, stepsize=0.01
        )
    else:
        model.settings = F.Settings(atol=1e-10, rtol=1e-10, transient=False)
    model.show_progress_bar = False
    return model


def _solve(petsc_options, transient, traps):
    model = _cube_problem(petsc_options, transient, traps)
    model.initialise()
    model.run()
    return model


@pytest.mark.parametrize(
    "preset, transient, traps, pc_type",
    [
        (F.solvers.ILU, True, True, "bjacobi"),
        (F.solvers.ILU, True, False, "bjacobi"),
        (F.solvers.ILU, False, True, "bjacobi"),
        (F.solvers.AMG_3D, False, False, "hypre"),
    ],
)
def test_preset_matches_direct_solver(preset, transient, traps, pc_type):
    if pc_type == "hypre" and not PETSc.Sys.hasExternalPackage("hypre"):
        pytest.skip("PETSc is built without hypre")

    reference = _solve(None, transient, traps)
    model = _solve(preset, transient, traps)

    ksp = model.solver.solver.getKSP()
    assert ksp.getType() == preset["ksp_type"]
    assert ksp.getPC().getType() == pc_type
    assert np.allclose(model.u.x.array, reference.u.x.array, rtol=0, atol=1e-8)


def test_ilu_preset_sub_preconditioner_is_applied():
    model = _solve(F.solvers.ILU, transient=True, traps=False)
    pc = model.solver.solver.getKSP().getPC()
    assert {ksp.getPC().getType() for ksp in pc.getBJacobiSubKSP()} == {"ilu"}


def _view(petsc_object, path):
    viewer = PETSc.Viewer().createASCII(str(path), comm=petsc_object.getComm())
    petsc_object.view(viewer)
    viewer.destroy()
    return path.read_text()


def test_amg_preset_hypre_options_are_applied(tmp_path):
    if not PETSc.Sys.hasExternalPackage("hypre"):
        pytest.skip("PETSc is built without hypre")
    if MPI.COMM_WORLD.size > 1:
        pytest.skip("reads the preconditioner view from a file, serial only")
    model = _solve(F.solvers.AMG_3D, transient=False, traps=False)
    pc = model.solver.solver.getKSP().getPC()

    view = _view(pc, tmp_path / "pc_view.txt")

    assert pc.getHYPREType() == "boomeramg"
    assert re.search(r"Threshold for strong coupling\s+0\.7\b", view)
    assert re.search(r"Coarsen type\s+HMIS\b", view)
    assert re.search(r"Interpolation type\s+ext\+i\b", view)


@pytest.mark.parametrize("preset", [F.solvers.ILU, F.solvers.AMG_3D])
def test_presets_are_read_only(preset):
    with pytest.raises(TypeError):
        preset["ksp_type"] = "cg"


def test_preset_can_be_extended():
    options = {**F.solvers.ILU, "ksp_rtol": 1e-9}
    model = _solve(options, transient=True, traps=False)
    ksp = model.solver.solver.getKSP()
    assert ksp.getType() == "gmres"
    assert ksp.getTolerances()[0] == pytest.approx(1e-9)
    assert "ksp_rtol" not in F.solvers.ILU
