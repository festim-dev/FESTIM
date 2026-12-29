import numpy as np
import pytest

import festim as F


def test_sim_reaction_not_in_every_volume():
    """Tests that a steady simulation can be run if a reaction is not defined in every
    volume."""
    my_model = F.HydrogenTransportProblem()
    my_model.mesh = F.Mesh1D(np.linspace(0, 2e-04, num=1001))

    my_mat = F.Material(D_0=4.1e-07, E_D=0.37, name="my_mat")
    vol_1 = F.VolumeSubdomain1D(id=1, borders=[0, 1e-04], material=my_mat)
    vol_2 = F.VolumeSubdomain1D(id=2, borders=[1e-04, 2e-04], material=my_mat)
    left = F.SurfaceSubdomain1D(id=1, x=0)
    my_model.subdomains = [vol_1, vol_2, left]

    cm, ct = F.Species("cm"), F.Species("ct", mobile=False)
    my_model.species = [cm, ct]
    trap = F.ImplicitSpecies(n=8.19e25, others=[ct])
    my_model.reactions = [
        F.ArrheniusReaction(
            reactant=[cm, trap],
            product=ct,
            k_0=8.9e-17,
            E_k=0.39,
            p_0=1e13,
            E_p=0.87,
            volume=vol_1,
        ),
    ]

    my_model.temperature = 600

    my_model.settings = F.Settings(atol=1e10, rtol=1e-10, transient=False)

    my_model.initialise()
    my_model.run()


@pytest.mark.parametrize(
    "problem_class",
    [F.HydrogenTransportProblem, F.HydrogenTransportProblemDiscontinuousChangeVar],
)
def test_sim_different_trap_in_each_volume(problem_class):
    """Tests that a steady simulation can be run if each volume has its own trap, and
    that a trap is empty outside of its volume (issue #910)."""
    my_model = problem_class()
    my_model.mesh = F.Mesh1D(np.linspace(0, 1, num=101))

    my_mat = F.Material(D_0=1, E_D=0, K_S_0=1, E_K_S=0)
    vol_1 = F.VolumeSubdomain1D(id=1, borders=[0, 0.5], material=my_mat)
    vol_2 = F.VolumeSubdomain1D(id=2, borders=[0.5, 1], material=my_mat)
    left = F.SurfaceSubdomain1D(id=1, x=0)
    right = F.SurfaceSubdomain1D(id=2, x=1)
    my_model.subdomains = [vol_1, vol_2, left, right]

    cm = F.Species("cm")
    ct1 = F.Species("ct1", mobile=False)
    ct2 = F.Species("ct2", mobile=False)
    my_model.species = [cm, ct1, ct2]
    my_model.reactions = [
        F.Reaction(
            reactant=[cm, F.ImplicitSpecies(n=2, others=[trapped])],
            product=trapped,
            k_0=1,
            E_k=0,
            p_0=1,
            E_p=0,
            volume=volume,
        )
        for trapped, volume in [(ct1, vol_1), (ct2, vol_2)]
    ]
    my_model.boundary_conditions = [
        F.FixedConcentrationBC(subdomain=surface, value=1, species=cm)
        for surface in [left, right]
    ]
    my_model.temperature = 600
    my_model.settings = F.Settings(atol=1e-10, rtol=1e-10, transient=False)

    my_model.initialise()
    my_model.run()

    # the trap concentration is continuous in space, so only check away from the
    # interface at x=0.5 where the jump makes it oscillate
    for trapped, volume, other in [(ct1, vol_1, vol_2), (ct2, vol_2, vol_1)]:
        solution = my_model.u.sub(my_model.species.index(trapped)).collapse()
        x = solution.function_space.tabulate_dof_coordinates()[:, 0]
        away = np.abs(x - 0.5) > 0.25
        inside = away & (x > volume.borders[0]) & (x < volume.borders[1])
        outside = away & (x > other.borders[0]) & (x < other.borders[1])
        # k c_m (n - c_t) = p c_t with k = p = 1, c_m = 1 and n = 2 gives c_t = 1
        np.testing.assert_allclose(solution.x.array[inside], 1, rtol=1e-3)
        np.testing.assert_allclose(solution.x.array[outside], 0, atol=1e-3)


@pytest.mark.parametrize(
    "problem_class",
    [F.HydrogenTransportProblem, F.HydrogenTransportProblemDiscontinuousChangeVar],
)
def test_sim_immobile_species_only_a_reactant(problem_class):
    """Tests that no c = 0 constraint is added in a volume where an immobile species is
    only consumed by a reaction."""
    my_model = problem_class()
    my_model.mesh = F.Mesh1D(np.linspace(0, 1, num=11))

    my_mat = F.Material(D_0=1, E_D=0, K_S_0=1, E_K_S=0)
    vol = F.VolumeSubdomain1D(id=1, borders=[0, 1], material=my_mat)
    left = F.SurfaceSubdomain1D(id=1, x=0)
    my_model.subdomains = [vol, left]

    cm, ct = F.Species("cm"), F.Species("ct", mobile=False)
    my_model.species = [cm, ct]
    my_model.reactions = [F.DecayReaction(reactant=ct, half_life=np.log(2), volume=vol)]
    my_model.sources = [F.ParticleSource(value=3, volume=vol, species=ct)]
    my_model.boundary_conditions = [
        F.FixedConcentrationBC(subdomain=left, value=1, species=cm)
    ]
    my_model.temperature = 600
    my_model.settings = F.Settings(atol=1e-10, rtol=1e-10, transient=False)

    my_model.initialise()
    my_model.run()

    # source = decay constant * ct with a decay constant of 1
    solution = my_model.u.sub(my_model.species.index(ct)).collapse()
    np.testing.assert_allclose(solution.x.array, 3, rtol=1e-8)
