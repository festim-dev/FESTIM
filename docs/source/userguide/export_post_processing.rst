===============
Post-processing
===============

Exporting fields
----------------

Field exports write a whole field -- a species concentration, the temperature, a custom
expression -- to a file at each timestep. The class says *what* to export and the
``format`` argument says *how* to write it:

.. code-block:: python

    import festim as F

    my_model.exports = [
        F.SpeciesExport("results.bp", field=[H], subdomain=my_volume),
        F.TemperatureExport("temperature.bp"),
    ]

Available formats
-----------------

.. list-table::
   :header-rows: 1
   :widths: 15 12 20 53

   * - ``format``
     - Extension
     - Opens in ParaView
     - Notes
   * - ``"vtx"``
     - ``.bp``
     - yes
     - The default. Written by DOLFINx as an ADIOS2 directory of files.
   * - ``"vtkhdf"``
     - ``.vtkhdf``
     - yes
     - A single HDF5 file rather than a directory. Several exports may share one
       filename, becoming separate blocks of the same file.
   * - ``"xdmf"``
     - ``.xdmf``
     - yes
     - Writes an ``.xdmf`` file next to an ``.h5`` file holding the data.
   * - ``"checkpoint"``
     - ``.bp`` / ``.h5``
     - no
     - For restarting a simulation, not for viewing. See below.

The visualisation formats interpolate the field onto the mesh nodes. ``"checkpoint"``
stores it in its own function space instead, so it can be read back exactly.

One file for a multi-material model
-----------------------------------

In a :class:`festim.HydrogenTransportProblemDiscontinuous`, each subdomain has its own
mesh, so each export normally produces its own file. The ``"vtkhdf"`` format lets them
share one, with each subdomain stored as a named block:

.. code-block:: python

    my_model.exports = [
        F.SpeciesExport("results.vtkhdf", field=[H], subdomain=vol1, format="vtkhdf"),
        F.SpeciesExport("results.vtkhdf", field=[H], subdomain=vol2, format="vtkhdf"),
    ]

.. note::

    Writing ``.vtkhdf`` files relies on ``h5py``. To write them from more than one MPI
    process, ``h5py`` must be built with MPI support::

        conda install -c conda-forge "h5py=*=mpi_*"

    FESTIM raises an error explaining this if it is missing.

Checkpoints
-----------

A checkpoint stores the field in its own function space, so it can be read back exactly
-- and on a different number of processes than it was written on:

.. code-block:: python

    my_model.exports = [
        F.SpeciesExport("state.bp", field=[H], subdomain=vol, format="checkpoint"),
    ]

Read it back into another simulation with
:func:`festim.read_function_from_file`, as an initial condition:

.. code-block:: python

    my_other_model.initial_conditions = [
        F.InitialConcentration(
            value=F.read_function_from_file(
                filename="state.bp",
                name="H",
                timestamp=10.0,
                mesh=my_other_model.mesh.mesh,
            ),
            species=H,
            volume=vol,
        )
    ]

The ``mesh`` argument interpolates the field onto the mesh of the new simulation, which
need not be the mesh the checkpoint was written on. See :ref:`Initial conditions
<initial_conditions_guide>` for more details.

Pass ``backend="h5py"`` to write a plain ``.h5`` file instead of the ADIOS2 default.
The same ``backend`` must then be given when reading it back::

    F.read_function_from_file(
        filename="state.h5", name="H", timestamp=10.0, backend="h5py"
    )

Only checkpoints can be read back this way. The visualisation formats store values
interpolated onto the mesh nodes rather than the degrees of freedom, so
:func:`festim.read_function_from_file` cannot restart a simulation from them.

Exporting at chosen times
-------------------------

By default a field is written at every timestep. Pass ``times`` to write only at
specific ones; those times are added to the stepsize milestones so they are hit exactly:

.. code-block:: python

    F.SpeciesExport("results.bp", field=[H], subdomain=vol, times=[1, 10, 100])

The current time counts as one of the requested times when the two differ by at most
``export_time_atol + export_time_rtol * t``, where ``t`` is the current time and the
tolerances are set in :class:`festim.Settings` (defaults ``0`` and ``1e-5``). The
relative part grows with the current time. At :math:`t = 10^{8}` s the default window
is :math:`10^{3}` s wide, so an export can fire several steps before the time it was
asked for. For long simulations, use an absolute tolerance instead:

.. code-block:: python

    my_model.settings = F.Settings(
        atol=1e10,
        rtol=1e-10,
        final_time=1e8,
        stepsize=F.Stepsize(1e5),
        export_time_atol=1e-6,
        export_time_rtol=0,
    )

With an adaptive stepsize, tighten the ``milestone_tolerance`` of
:class:`festim.Stepsize` as well, so that the solver actually lands on the requested
times.

Surface fluxes
--------------

:class:`festim.SurfaceFlux` computes the flux of a species through a surface, positive
when it leaves the domain. It is stored in ``data`` at every timestep, and written to
``filename`` if one is given. Two methods are available.

``method="gradient"`` (the default) integrates :math:`-D \nabla c \cdot \mathbf{n}`, plus
the drift part if any, over the surface. With linear elements the gradient is constant
in each cell, so this is the average flux over the layer of cells along the surface
rather than the flux through it: particles that accumulate, are produced or are trapped
in that layer are counted as if they had crossed the surface. The error is first order
in the mesh size, but it scales with the storage and the sources next to the surface,
not with the flux itself. A small flux -- permeation to a coolant, the first instants
of a desorption -- can be wrong by orders of magnitude, and the fluxes of all surfaces
do not add up to the change of the inventory.

``method="consistent"`` computes the flux that the discrete equations balance at the
nodes of the surface:

* on a surface with a :class:`festim.FixedConcentrationBC` (strongly imposed), the rate
  at which the boundary condition removes particles to hold the nodes at their value,
  or supplies them if it is negative;
* on a surface with a :class:`festim.ParticleFluxBC` or a
  :class:`festim.SurfaceReactionBC`, the imposed flux;
* on a surface with a weakly imposed :class:`festim.FixedConcentrationBC`
  (``enforce_weakly=True``), the numerical flux of the boundary condition;
* on a surface without a boundary condition, zero.

The consistent fluxes of all surfaces add up to the volume sources minus the change of
the inventory (mobile and trapped) over the timestep, divided by the stepsize, to
solver tolerance. They converge faster than the gradient flux as the mesh is refined,
and they cost one scalar assembly per export and timestep, without an extra solve:

.. code-block:: python

    my_model.exports = [
        F.SurfaceFlux(field=H, surface=inlet, method="consistent"),
        F.SurfaceFlux(field=H, surface=outlet, method="consistent"),
    ]

The consistent method is available for the exterior surfaces of
:class:`festim.HydrogenTransportProblem`,
:class:`festim.HydrogenTransportProblemDiscontinuous` and
:class:`festim.HydrogenTransportProblemDiscontinuousChangeVar`, in Cartesian coordinates,
for mobile species without drift terms. Other cases raise an error; use the gradient
method there.

Deprecated export classes
-------------------------

Before formats were selectable, each format had its own class. These still work but
emit a :class:`DeprecationWarning` and will be removed in a future release:

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Deprecated
     - Use instead
   * - ``F.VTXSpeciesExport(...)``
     - ``F.SpeciesExport(..., format="vtx")``
   * - ``F.VTXTemperatureExport(...)``
     - ``F.TemperatureExport(..., format="vtx")``
   * - ``F.XDMFExport(...)``
     - ``F.SpeciesExport(..., format="xdmf")``
   * - ``F.CustomFieldExport(..., checkpoint=True)``
     - ``F.CustomFieldExport(..., format="checkpoint")``
