"""Ready-made PETSc linear solver settings for the ``petsc_options`` argument.

FESTIM's default linear solver is a direct LU factorisation (MUMPS when available).
It is robust and the fastest choice for small problems, but its time and memory grow
quickly with the number of degrees of freedom, especially in 3D. The presets below are
iterative alternatives, benchmarked in
`#1272 <https://github.com/festim-dev/FESTIM/issues/1272>`_. Which one fits depends on
the dimension, on whether the problem is transient, and on its physics: see the
user guide section on choosing a linear solver.

Usage::

    import festim as F

    my_model = F.HydrogenTransportProblem(petsc_options=F.solvers.ILU)

    # a preset can be extended or overridden
    my_model = F.HydrogenTransportProblem(
        petsc_options={**F.solvers.ILU, "ksp_rtol": 1e-8}
    )

The presets are read-only, so passing one to a problem never changes it for others.

Keep the default direct solver for problems with enclosures (:class:`festim.Enclosure`):
the enclosure pressure couples to every surface degree of freedom, which defeats the
ILU and AMG preconditioners used here.
"""

from types import MappingProxyType

#: GMRES with a block Jacobi / ILU(0) preconditioner.
#:
#: The general-purpose iterative choice for large 2D and 3D problems: transient or
#: steady state, with or without traps, single or multiple materials, and with
#: advection or drift. It was the one option that never failed in the benchmarks of
#: #1272. In 3D it was 95 times faster than LU on a transient problem with 907k
#: degrees of freedom and 3 traps, and about 10 times faster on steady problems with
#: traps. Do not use it in 1D, where LU (the default) is faster: a 1D matrix is
#: tridiagonal, so the direct solver has no fill-in.
ILU = MappingProxyType(
    {
        "ksp_type": "gmres",
        "pc_type": "bjacobi",
        "sub_pc_type": "ilu",
    }
)

#: GMRES with a BoomerAMG (hypre) preconditioner tuned for 3D.
#:
#: Only for large steady-state 3D problems on a single material, with mobile species
#: only and no advection or drift. There, its iteration count does not grow with the
#: mesh size and it was the fastest option. Outside that case it is slower than
#: :data:`ILU` or fails:
#:
#: * trapped species have no diffusion operator, so it slows down with traps and
#:   fails when trapping dominates;
#: * it fails on steady problems with advection from a mesh Péclet number of 10;
#: * it is slower than :data:`ILU` on steady multi-material problems;
#: * its parameters are specific to 3D (5 times slower than hypre's defaults in 1D).
#:   For steady 2D problems use hypre's defaults instead:
#:   ``{"ksp_type": "gmres", "pc_type": "hypre"}``.
AMG_3D = MappingProxyType(
    {
        "ksp_type": "gmres",
        "pc_type": "hypre",
        "pc_hypre_type": "boomeramg",
        "pc_hypre_boomeramg_strong_threshold": 0.7,
        "pc_hypre_boomeramg_coarsen_type": "HMIS",
        "pc_hypre_boomeramg_interp_type": "ext+i",
    }
)
