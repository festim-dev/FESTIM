.. _settings_ug:

========
Settings
========

.. testsetup:: settings

    import festim as F

The settings of a FESTIM simulation are defined with a :class:`festim.Settings` object.

.. testcode:: settings

    import festim as F

    my_settings = F.Settings(
        atol=1e10,
        rtol=1e-10,
        transient=False,
    )

Here you define with:

* ``atol``: the absolute tolerance of the Newton solver
* ``rtol``: the relative tolerance of the Newton solver
* ``max_iterations``: the maximum number of iterations of the Newton solver (default: 30)
* ``transient``: whether the simulation is transient or steady-state (default: ``True``)
* ``final_time``: the final time of a transient simulation
* ``stepsize``: the stepsize of a transient simulation, as a :class:`festim.Stepsize` or a number (see :ref:`Stepsize <stepsize_guide>`)
* ``element_degree``: the degree of the finite elements used for the concentrations (default: 1)

For a transient simulation, ``final_time`` and ``stepsize`` are required:

.. testcode:: settings

    my_settings = F.Settings(
        atol=1e10,
        rtol=1e-10,
        final_time=100,
        stepsize=F.Stepsize(initial_value=1),
    )

The settings are then passed to the ``settings`` attribute of the problem:

.. testcode:: settings

    my_model = F.HydrogenTransportProblem()
    my_model.settings = my_settings

See :class:`festim.Settings` for more details.

----------
Tolerances
----------

The Newton solver stops when the residual of the equations is below ``atol`` or when it has decreased by a factor ``rtol`` compared to its initial value.
Since concentrations in FESTIM are expressed in :math:`\mathrm{m}^{-3}`, the residual can be very large in absolute terms, and ``atol`` should be chosen accordingly (see :ref:`Troubleshooting`).

-----------------------
Advanced: PETSc options
-----------------------

The non-linear solver is a `PETSc SNES <https://petsc.org/release/manual/snes/>`_ solver.
By default, FESTIM uses a Newton method without line search and a direct LU solver (MUMPS when available) for the linear systems.
These defaults can be overridden by passing a dictionary of `PETSc options <https://petsc.org/release/manual/snes/#general-options>`_ to the ``petsc_options`` argument of the problem (:class:`festim.HydrogenTransportProblem`, :class:`festim.HydrogenTransportProblemDiscontinuous` or :class:`festim.HeatTransferProblem`).
The options given are merged with the defaults and take precedence over them:

.. testcode:: settings

    my_model = F.HydrogenTransportProblem(
        petsc_options={
            "snes_linesearch_type": "bt",
            "ksp_type": "gmres",
            "pc_type": "bjacobi",
            "sub_pc_type": "ilu",
        }
    )

.. note::

    The options ``snes_atol``, ``snes_rtol`` and ``snes_max_it`` are always taken from the :class:`festim.Settings` object (``atol``, ``rtol`` and ``max_iterations``) and cannot be set through ``petsc_options``.

Choosing a linear solver
^^^^^^^^^^^^^^^^^^^^^^^^

The default direct solver (LU) is robust and is the right choice for:

* **1D problems, at any size.** A 1D matrix is tridiagonal (block-tridiagonal with traps), so LU has no fill-in: it is as fast as any iterative solver, and faster with traps.
* **Small 2D and 3D problems,** roughly below 50 000 degrees of freedom.
* **Any problem with an enclosure** (:class:`festim.Enclosure`). The enclosure pressure is coupled to every degree of freedom on its surfaces, which defeats the iterative solvers below.

For larger 2D and 3D problems, the time and memory of LU grow quickly, and an iterative solver can be 4 to 95 times faster. The module :mod:`festim.solvers` provides two benchmarked presets:

.. list-table::
    :header-rows: 1
    :widths: 30 70

    * - Preset
      - Use it for
    * - :data:`festim.solvers.ILU`
      - Large 2D and 3D problems: transient or steady state, with or without traps, one or several materials, with or without advection and drift. Start here.
    * - :data:`festim.solvers.AMG_3D`
      - Large **steady-state 3D** problems on a **single material**, with **mobile species only** and **no advection or drift**

.. testcode:: settings

    my_model = F.HydrogenTransportProblem(petsc_options=F.solvers.ILU)

    # a preset can be extended or overridden
    my_model = F.HydrogenTransportProblem(
        petsc_options={**F.solvers.ILU, "ksp_rtol": 1e-8}
    )

A few rules of thumb:

* **Algebraic multigrid (AMG) needs diffusion to dominate.** It is the fastest option for steady diffusion problems, but trapped species have no diffusion operator and advection is not diffusion: AMG slows down with traps, fails when trapping dominates, and fails on steady problems with advection. Use :data:`~festim.solvers.ILU` for all of these, and for steady multi-material problems, where it was also faster.
* **hypre's tuning depends on the dimension.** BoomerAMG's defaults are tuned for 2D. :data:`~festim.solvers.AMG_3D` sets the parameters that make it 3 times faster in 3D, but they make it 5 times slower in 1D. For steady 2D problems that suit AMG, use the defaults: ``{"ksp_type": "gmres", "pc_type": "hypre"}``.
* **Conjugate gradients (``ksp_type: cg``) need a symmetric problem**: diffusion only, or heat transfer. Traps, advection, drift (Soret, electromigration) and Robin-type boundary conditions break the symmetry, so the presets use GMRES. A transient run with advection can appear to work with CG, because the time derivative hides the asymmetry, and then fail when the same model is run to steady state.
* **If an iterative solver fails on a problem with advection, check the mesh Péclet number** :math:`|v| h / D` before changing the solver. FESTIM's advection term is not stabilised, so above a mesh Péclet number of about 2 the solution oscillates, and above about 100 it can become negative. The direct solver still returns that wrong solution without complaint, so a failing iterative solver is the more useful warning: refine the mesh.
* **Small serial 1D runs** can use PETSc's own LU instead of MUMPS with ``{"pc_factor_mat_solver_type": "petsc"}``. For a 1D thermo-desorption case with 2 000 degrees of freedom, this made each factorisation about 10 times faster and the whole run about twice as fast. It only works on one process: it fails when run with MPI.

Number of threads
^^^^^^^^^^^^^^^^^

The direct solver calls a multithreaded linear algebra library (OpenBLAS or MKL), which by default starts one thread per core it can see. This can slow FESTIM down considerably:

* For small problems (most 1D cases), each factorisation is so small that coordinating the threads costs more than the computation. A 1D case with 2 000 degrees of freedom ran 1.6 times faster on one thread than on two.
* In containers (Docker, Binder), on clusters, and when running with MPI, the process often sees more cores than it is allowed to use, or several processes each start one thread per core. The threads then compete for the same cores, which made runs 10 to 30 times slower in our tests.

Setting the number of threads to one avoids both problems. It must be done before Python starts, or at the very top of the script, before importing FESTIM, DOLFINx or NumPy:

.. code-block:: bash

    export OMP_NUM_THREADS=1  # Linux, macOS, WSL; on Windows PowerShell: $env:OMP_NUM_THREADS = "1"

.. code-block:: python

    import os

    os.environ["OMP_NUM_THREADS"] = "1"  # before any other import

    import festim as F

For large 3D problems solved with the direct solver on a machine whose cores are all available, threads do help (1.4 to 1.5 times faster on two cores for 20 000 to 60 000 degrees of freedom), so it is worth timing both.
The block Jacobi / ILU preconditioner of :data:`~festim.solvers.ILU` does not use threads.

------------
Progress bar
------------

A progress bar is displayed during transient simulations. It can be turned off with:

.. testcode:: settings

    my_model.show_progress_bar = False
