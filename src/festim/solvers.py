"""Ready-made PETSc linear solver settings for the ``petsc_options`` argument.

FESTIM's default linear solver is a direct LU factorisation (MUMPS when available).
It is robust and the fastest choice for small problems, but its time and memory grow
quickly with the number of degrees of freedom, especially in 3D. The presets below are
iterative alternatives benchmarked in
`#1272 <https://github.com/festim-dev/FESTIM/issues/1272>`_.

Usage::

    import festim as F

    my_model = F.HydrogenTransportProblem(petsc_options=F.solvers.TRANSIENT_3D)

    # a preset can be extended or overridden
    my_model = F.HydrogenTransportProblem(
        petsc_options={**F.solvers.TRANSIENT_3D, "ksp_rtol": 1e-8}
    )

The presets are read-only, so passing one to a problem never changes it for others.

Keep the default direct solver for problems with enclosures (:class:`festim.Enclosure`):
the enclosure pressure couples to every surface degree of freedom, which defeats the
ILU and AMG preconditioners used here.
"""

from types import MappingProxyType

#: GMRES with a block Jacobi / ILU(0) preconditioner.
#:
#: For transient problems, in any dimension and with any number of species. The
#: matrix is dominated by the mass term divided by the time step, which makes it well
#: conditioned: ILU(0) needs only a few iterations per solve. On a 3D problem with
#: 907k degrees of freedom (mobile species and 3 traps, 8 MPI ranks) it was 95 times
#: faster than LU and used 12 times less memory.
TRANSIENT_3D = MappingProxyType(
    {
        "ksp_type": "gmres",
        "pc_type": "bjacobi",
        "sub_pc_type": "ilu",
    }
)

#: GMRES with a BoomerAMG (hypre) preconditioner tuned for 3D.
#:
#: For steady-state problems, or transient ones with large time steps, where
#: diffusion dominates, in 3D and with mobile species only. BoomerAMG's default
#: parameters are tuned for 2D and can be slower than plain Jacobi in 3D; these three
#: parameters made it 3 times faster. Algebraic multigrid does not suit trapped
#: (immobile) species, which have no diffusion operator: with traps, use
#: :data:`TRANSIENT_3D` or the default direct solver.
STEADY_3D = MappingProxyType(
    {
        "ksp_type": "gmres",
        "pc_type": "hypre",
        "pc_hypre_type": "boomeramg",
        "pc_hypre_boomeramg_strong_threshold": 0.7,
        "pc_hypre_boomeramg_coarsen_type": "HMIS",
        "pc_hypre_boomeramg_interp_type": "ext+i",
    }
)
