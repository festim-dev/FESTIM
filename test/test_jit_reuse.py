"""Changing the value of a physical parameter must not trigger a new compilation.

The name of a module in the JIT cache is a hash of the signature of its form (or
expression). The signature contains the plain numbers of the form but not the values of
its ``fem.Constant`` objects, so two values of a parameter share their compiled code if
and only if the signatures are the same.
"""

import ffcx.naming
import numpy as np
import pytest

import festim as F

PARAMETERS = {
    "k_0": 1.0,
    "E_k": 0.1,
    "p_0": 2.0,
    "E_p": 0.2,
    "k_r0": 0.5,
    "E_kr": 0.05,
    "k_d0": 0.7,
    "E_kd": 0.06,
    "S_0": 1.5,
    "E_S": 0.03,
    "H_0": 1.2,
    "E_H": 0.04,
    "pressure": 3.0,
}


def signature(obj) -> str:
    """The signature dolfinx uses to look a form or an expression up in the cache"""
    return ffcx.naming.compute_signature([obj], "")


def initialised_model(problem_class, make_left_bc, **parameters):
    """A model with trapping, a surface reaction on the right and the boundary condition
    returned by ``make_left_bc`` on the left"""
    p = PARAMETERS | parameters
    discontinuous = issubclass(problem_class, F.HydrogenTransportProblemDiscontinuous)

    my_model = problem_class()
    my_model.mesh = F.Mesh1D(np.linspace(0, 1, 5))
    material = F.Material(D_0=1.0, E_D=0.1, K_S_0=1.0, E_K_S=0.0)
    vol = F.VolumeSubdomain1D(id=1, borders=[0, 1], material=material)
    left = F.SurfaceSubdomain1D(id=1, x=0)
    right = F.SurfaceSubdomain1D(id=2, x=1)
    my_model.subdomains = [vol, left, right]

    H = F.Species("H", subdomains=[vol])
    trapped_H = F.Species("trapped_H", mobile=False, subdomains=[vol])
    empty_trap = F.ImplicitSpecies(n=2.0, others=[trapped_H])
    my_model.species = [H, trapped_H]
    my_model.reactions = [
        F.ArrheniusReaction(
            reactant=[H, empty_trap],
            product=trapped_H,
            k_0=p["k_0"],
            E_k=p["E_k"],
            p_0=p["p_0"],
            E_p=p["E_p"],
            volume=vol,
        )
    ]
    left_bc = make_left_bc(left, H, p)
    my_model.boundary_conditions = [
        left_bc,
        F.SurfaceReactionBC(
            reactant=[H, H],
            gas_pressure=p["pressure"],
            k_r0=p["k_r0"],
            E_kr=p["E_kr"],
            k_d0=p["k_d0"],
            E_kd=p["E_kd"],
            subdomain=right,
        ),
    ]
    my_model.temperature = 500.0
    my_model.settings = F.Settings(atol=1e-10, rtol=1e-10, transient=False)
    my_model.initialise()

    formulation = vol.F if discontinuous else my_model.formulation
    return left_bc, formulation


def sieverts(surface, species, p, **kwargs):
    return F.SievertsBC(surface, p["S_0"], p["E_S"], p["pressure"], species, **kwargs)


def henrys(surface, species, p, **kwargs):
    return F.HenrysBC(surface, p["H_0"], p["E_H"], p["pressure"], species, **kwargs)


@pytest.mark.parametrize("value", [0.0, 0.35])
@pytest.mark.parametrize(
    "parameter",
    ["k_0", "E_k", "p_0", "E_p", "k_r0", "E_kr", "k_d0", "E_kd", "pressure"],
)
@pytest.mark.parametrize(
    "problem_class",
    [F.HydrogenTransportProblem, F.HydrogenTransportProblemDiscontinuous],
)
def test_formulation_does_not_depend_on_parameter_value(
    problem_class, parameter, value
):
    """Tests that a trapping reaction and a surface reaction are compiled only once"""
    _, reference = initialised_model(problem_class, sieverts)
    _, modified = initialised_model(problem_class, sieverts, **{parameter: value})

    assert signature(modified) == signature(reference)


@pytest.mark.parametrize("value", [0.0, 0.35])
@pytest.mark.parametrize(
    "make_bc, parameter",
    [
        (sieverts, "S_0"),
        (sieverts, "E_S"),
        (sieverts, "pressure"),
        (henrys, "H_0"),
        (henrys, "E_H"),
        (henrys, "pressure"),
    ],
)
def test_gas_law_bc_does_not_depend_on_parameter_value(make_bc, parameter, value):
    """Tests that the interpolated value of SievertsBC and HenrysBC is compiled once"""

    def expression_signature(**parameters):
        bc, _ = initialised_model(F.HydrogenTransportProblem, make_bc, **parameters)
        return signature((bc.bc_expr.ufl_expression, np.zeros((1, 1))))

    assert expression_signature(**{parameter: value}) == expression_signature()
