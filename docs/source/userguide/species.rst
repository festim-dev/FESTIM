.. _species_user_guide:

======================
Species & Reactions
======================

.. testsetup:: species

    import festim as F

    my_mat = F.Material(D_0=1, E_D=0.1)
    my_vol = F.VolumeSubdomain(id=1, material=my_mat)

In FESTIM 2, every concentration field solved for is a *species*.
A hydrogen transport problem has at least one mobile species (for instance mobile hydrogen), and can have as many additional species as needed: trapped hydrogen, several isotopes, helium, vacancies...
Species interact through *reactions*, which is how trapping and detrapping, radioactive decay or hydride formation are modelled.

Species are passed to the problem as a list in its ``species`` attribute, and reactions in its ``reactions`` attribute.

.. testcode:: species

    my_model = F.HydrogenTransportProblem()

    mobile_H = F.Species(name="H")
    trapped_H = F.Species(name="trapped_H", mobile=False)

    my_model.species = [mobile_H, trapped_H]

--------
Species
--------

Species are defined with the :class:`festim.Species` class.

.. testcode:: species

    from festim import Species

    H = Species(name="H")

The ``name`` is used to identify the species in exports and error messages.
By default, a species is mobile: it diffuses with the diffusivity of the material it is in (see :doc:`Subdomains & Materials <subdomains>`).
A species that is not mobile (typically a trapped concentration) is defined with ``mobile=False``:

.. testcode:: species

    from festim import Species

    trapped_H = Species(name="trapped_H", mobile=False)

Immobile species do not diffuse and only evolve through reactions and sources.

In multi-material problems using :class:`festim.HydrogenTransportProblemDiscontinuous`, a species can be restricted to some of the volume subdomains with the ``subdomains`` argument:

.. testcode:: species

    from festim import Species

    H = Species(name="H", subdomains=[my_vol])

.. _implicit_species:

Implicit species
----------------

Some concentrations are not solved for but are computed from other species.
The most common example is the concentration of *empty* trap sites :math:`n - c_\mathrm{t}` where :math:`n` is the trap density and :math:`c_\mathrm{t}` the concentration of trapped hydrogen.
These are defined with the :class:`festim.ImplicitSpecies` class: its concentration is ``n`` minus the concentrations of the species listed in ``others``.

.. testcode:: species

    from festim import Species, ImplicitSpecies

    trapped_H = Species(name="trapped_H", mobile=False)

    empty_traps = ImplicitSpecies(n=1e25, others=[trapped_H], name="empty_traps")

The density ``n`` can be a function of space and time:

.. testcode:: species

    from festim import Species, ImplicitSpecies

    trapped_H = Species(name="trapped_H", mobile=False)

    empty_traps = ImplicitSpecies(
        n=lambda x, t: 1e25 * x[0] + 1e20 * t,
        others=[trapped_H],
        name="empty_traps",
    )

Implicit species have no governing equation: they are not passed to ``my_model.species`` but are used as reactants in reactions.

.. _reactions_guide:

----------
Reactions
----------

A reaction couples species together. It does not enter the formulation directly: it is expanded into volumetric :class:`festim.ParticleSource` objects, each reactant getting a sink and each product a source (see :ref:`Sources <sources_guide>`).

Reactions are defined by their reactants, their products and their rate. FESTIM provides several reaction classes.

Arrhenius reactions
-------------------

:class:`festim.ArrheniusReaction` is a reaction whose forward and backward rate coefficients follow Arrhenius laws:

.. math::

    R = k_0 \exp \left(-\frac{E_k}{k_B T}\right) \prod_i c_i - p_0 \exp \left(-\frac{E_p}{k_B T}\right) \prod_j c_j

where :math:`c_i` and :math:`c_j` are the concentrations of the reactants and of the products, respectively.
This is typically used to model trapping and detrapping:

.. testcode:: species

    from festim import Species, ImplicitSpecies, ArrheniusReaction

    mobile_H = Species(name="H")
    trapped_H = Species(name="trapped_H", mobile=False)
    empty_traps = ImplicitSpecies(n=1e25, others=[trapped_H], name="empty_traps")

    trapping = ArrheniusReaction(
        reactant=[mobile_H, empty_traps],
        product=trapped_H,
        k_0=1e-16,
        E_k=0.2,
        p_0=1e13,
        E_p=1.0,
        volume=my_vol,
    )

    my_model.species = [mobile_H, trapped_H]
    my_model.reactions = [trapping]

Here, mobile hydrogen reacts with an empty trap site to give trapped hydrogen, which is the McNabb & Foster model (see :doc:`theory guide </theory>`).

A reaction is irreversible when no product is given. ``p_0`` and ``E_p`` must then be omitted.

Reactions can be restricted to some volume subdomains: when a reaction should take place in several subdomains, define one reaction per subdomain.

.. note::

    A species listed twice as a reactant appears squared in the rate and is consumed twice as fast. For example, the reaction :math:`2 \mathrm{H} \rightarrow \mathrm{H}_2` is written with ``reactant=[H, H]``.

Generic reactions
-----------------

:class:`festim.GenericReaction` follows the same mass-action law but takes arbitrary rate coefficients instead of Arrhenius parameters.
The forward and backward rates can be constants, or functions of the temperature ``T``, of the time ``t`` and of the space coordinates ``x``:

.. testcode:: species

    from festim import Species, GenericReaction

    A = Species(name="A")
    B = Species(name="B")
    C = Species(name="C")

    my_reaction = GenericReaction(
        reactant=[A, B],
        product=C,
        forward_rate=lambda T: 1e-3 * T,
        backward_rate=2.0,
        volume=my_vol,
    )

The rates can also depend on the concentration of other species, through the ``arg_to_species`` argument which maps the argument names of the callable to :class:`festim.Species` objects:

.. testcode:: species

    from festim import Species, GenericReaction

    A = Species(name="A")
    B = Species(name="B")

    my_reaction = GenericReaction(
        reactant=A,
        product=B,
        forward_rate=lambda c_B: 1e-3 * (1 + c_B),
        backward_rate=None,
        volume=my_vol,
        arg_to_species={"c_B": B},
    )

Arbitrary rates
---------------

When the rate does not follow a mass-action law at all, use :class:`festim.ReactionBase` and give the net rate :math:`R` directly.
Each reactant is consumed at rate :math:`R` and each product is produced at rate :math:`R`:

.. testcode:: species

    from festim import Species, ReactionBase

    A = Species(name="A")
    B = Species(name="B")

    my_reaction = ReactionBase(
        reaction_rate=lambda c_A, c_B: 2.0 * (c_A - c_B),
        reactant=A,
        product=B,
        volume=my_vol,
        arg_to_species={"c_A": A, "c_B": B},
    )

Radioactive decay
-----------------

Radioactive decay is a first-order reaction defined with :class:`festim.DecayReaction`.
The decay constant :math:`\lambda = \ln(2) / t_{1/2}` is built from the ``half_life`` (in seconds).
The decay product can be tracked by giving it as ``product``:

.. testcode:: species

    from festim import Species, DecayReaction

    T = Species(name="T")  # tritium
    He = Species(name="He")  # helium-3

    decay = DecayReaction(
        reactant=T,
        half_life=3.888e8,  # ~12.3 years
        volume=my_vol,
        product=He,
    )

For a trapped species to decay as well, define one :class:`festim.DecayReaction` per species.

Hydride precipitation and dissolution
-------------------------------------

The three mechanisms of the Hydride Nucleation-Growth-Dissolution (HNGD) model :cite:`passelaigue_hngd_2021` are available as reactions between a mobile *solute* species (hydrogen in solid solution) and an immobile *hydride* species (precipitated hydrogen):

.. list-table::
    :header-rows: 1

    * - Class
      - Direction
      - Net rate
    * - :class:`festim.HydrideDissolution`
      - hydride → solute
      - :math:`K_D \max(\min(\text{TSS}_D - c_s, c_h), 0)`
    * - :class:`festim.HydrideNucleation`
      - solute → hydride
      - :math:`K_N (c_s - \text{TSS}_P)` when :math:`c_s > \text{TSS}_P`
    * - :class:`festim.HydrideGrowth`
      - solute → hydride
      - JMAK growth of existing hydrides when :math:`c_s > \text{TSS}_D`

The terminal solid solubility (:math:`\text{TSS}_D` or :math:`\text{TSS}_P`) follows an Arrhenius law given by ``K_S_0`` and ``E_K_S``, as the solubility of a :class:`festim.Material` does.
The ``rate_constant`` can be a constant or a function of ``T``, ``t``, ``x`` and, through ``arg_to_species``, of species concentrations.
This is how the composition factors of the full HNGD model (:math:`f_\alpha` and the lever rule :math:`v_0`) are passed in.

As everywhere in FESTIM, concentrations are in m\ :sup:`-3` (see :doc:`units`).
For hydrogen in zirconium, 1 wt.ppm is about :math:`3.92 \times 10^{24}` m\ :sup:`-3`:

.. testcode:: species

    import ufl
    from festim import Species, HydrideDissolution, HydrideNucleation, HydrideGrowth, k_B

    wt_ppm = 3.92e24  # hydrogen atoms per m3 for 1 wt.ppm in zirconium

    solute = Species(name="C_SS")
    hydride = Species(name="C_prec", mobile=False)

    dissolution = HydrideDissolution(
        solute=solute,
        hydride=hydride,
        volume=my_vol,
        K_S_0=1.02e5 * wt_ppm,
        E_K_S=0.37,
        rate_constant=lambda T: 1.11e3 * ufl.exp(-0.46 / (k_B * T)),
    )
    nucleation = HydrideNucleation(
        solute=solute,
        hydride=hydride,
        volume=my_vol,
        K_S_0=3.08e4 * wt_ppm,
        E_K_S=0.26,
        # a rate constant depending on the concentrations
        rate_constant=lambda c_s, c_h: 1.7e-2 * c_s / (c_s + c_h),
        arg_to_species={"c_s": solute, "c_h": hydride},
    )
    growth = HydrideGrowth(
        solute=solute,
        hydride=hydride,
        volume=my_vol,
        K_S_0=1.02e5 * wt_ppm,
        E_K_S=0.37,
        rate_constant=1.7e-4,
        hydride_threshold=1e-8 * wt_ppm,
    )

Growth only acts on existing hydrides, so it needs either a nucleation reaction or a small positive initial hydride concentration (a seed).
It is active where the hydride concentration exceeds ``hydride_threshold`` (in m\ :sup:`-3`): after a complete dissolution the hydride concentration decays towards zero without reaching it, and this residue must not act as a seed.
The precipitation advancement in the growth rate is evaluated at the previous time step, which keeps Newton from overshooting at the start of growth.

.. warning::

    Hydride precipitation is stiff and switches on and off sharply. The following limitations apply for now:

    - **Oscillations at sharp fronts.** With the default quadrature, the time derivative and the reaction terms couple neighbouring nodes. At a sharp precipitation front, such as in a thermal gradient, the hydride concentration then oscillates and can become strongly negative, and refining the mesh does not help. Lumping the mass matrix removes the oscillations, but FESTIM has no option for it yet. With :class:`festim.HydrogenTransportProblem` and P1 elements, it can be done by putting every volume integral on the vertex quadrature rule:

      .. code-block:: python

          import ufl
          import festim as F

          class LumpedProblem(F.HydrogenTransportProblem):
              def define_meshtags_and_measures(self):
                  super().define_meshtags_and_measures()
                  self.dx = ufl.Measure(
                      "dx",
                      domain=self.mesh.mesh,
                      subdomain_data=self.volume_meshtags,
                      metadata={"quadrature_rule": "vertex", "quadrature_degree": 1},
                  )

    - **Newton stopping too early.** The default ``snes_stol`` stops Newton after the first update when the solution changes little relative to its size, so slow reactions may not evolve. Set ``my_model.petsc_options = {"snes_stol": 0.0}``. The absolute tolerance ``atol`` is a residual norm, so it depends on the concentration units and the cell size: check that it is well below the residual of a time step, or rely on ``rtol``.

    - **Failed time steps abort the run.** A Newton solve that does not converge stops the simulation, even with an adaptive :class:`festim.Stepsize`, whose ``cutback_factor`` only applies after converged steps. Keep the maximum step small enough (e.g. with ``max_stepsize``) that each solve converges.

------
Traps
------

Defining a trap requires a trapped species, an implicit species for the empty sites and an Arrhenius reaction.
For the common case of one mobile species and one trapping level, the :class:`festim.Trap` convenience class does all of this.
Traps are passed to the ``traps`` attribute of the problem, and the trapped species and the reaction are created automatically when the model is initialised:

.. testcode:: species

    from festim import Species, Trap

    mobile_H = Species(name="H")

    my_trap = Trap(
        name="trapped_H",
        mobile_species=mobile_H,
        k_0=1e-16,
        E_k=0.2,
        p_0=1e13,
        E_p=1.0,
        n=1e25,
        volume=my_vol,
    )

    my_model.species = [mobile_H]
    my_model.traps = [my_trap]

This is strictly equivalent to the explicit definition of the trapped species, empty sites and :class:`festim.ArrheniusReaction` shown above.
A trap in several materials needs one :class:`festim.Trap` per volume subdomain.
The trap density ``n`` can be a function of space and time, exactly like the ``n`` of an :ref:`implicit species <implicit_species>`.

.. note::

    In FESTIM 1.x, ``Trap`` objects took a ``density`` and a list of ``materials``, and extrinsic traps had their own class.
    In FESTIM 2, a time-dependent trap density is given as a function of ``t`` and a trap whose density is itself solved for is written as an immobile :class:`festim.Species` with its own reactions and sources.
