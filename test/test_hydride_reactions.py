import numpy as np
import pytest
import ufl

import festim as F

volume = F.VolumeSubdomain1D(id=1, borders=[0, 1], material=None)
HYDRIDE_CLASSES = [F.HydrideDissolution, F.HydrideNucleation, F.HydrideGrowth]


def make(cls, K_S_0=100.0, E_K_S=0.0, rate_constant=2.0, **kwargs):
    """A hydride reaction between fresh solute and hydride species. The default
    E_K_S = 0 makes the solubility K_S_0 at any temperature. A float rate constant
    is passed as a ufl constant, which festim.Value converts without a mesh."""

    def as_input(value):
        return ufl.as_ufl(value) if isinstance(value, float | int) else value

    solute = F.Species("C_SS")
    hydride = F.Species("C_prec", mobile=False)
    return cls(
        solute=solute,
        hydride=hydride,
        volume=volume,
        K_S_0=K_S_0,
        E_K_S=E_K_S,
        rate_constant=as_input(rate_constant),
        **kwargs,
    )


def convert(reaction, T=500.0):
    """Convert the reaction's parameters as the problem does, at temperature T."""
    for value in reaction.rate_coefficients:
        value.convert_input_value(temperature=ufl.as_ufl(T), up_to_ufl_expr=True)


def evaluate(reaction, c_s, c_h, T=500.0):
    """The reaction term, as a float, for uniform concentrations c_s and c_h."""
    reaction.solute.solution = ufl.as_ufl(c_s)
    reaction.hydride.solution = ufl.as_ufl(c_h)
    convert(reaction, T)
    return float(reaction.reaction_term())


def growth_rate(c_s, c_h, c_s_n=None, c_h_n=None, **kwargs):
    """HydrideGrowth's reaction term as a float, with the previous-step
    concentrations defaulting to the current ones."""
    reaction = make(F.HydrideGrowth, **kwargs)
    reaction.solute.prev_solution = ufl.as_ufl(c_s if c_s_n is None else c_s_n)
    reaction.hydride.prev_solution = ufl.as_ufl(c_h if c_h_n is None else c_h_n)
    return evaluate(reaction, c_s, c_h)


# ---------------------------------------------------------------- structure


@pytest.mark.parametrize(
    "cls, expected",
    [
        (F.HydrideDissolution, "C_prec --> C_SS"),
        (F.HydrideNucleation, "C_SS --> C_prec"),
        (F.HydrideGrowth, "C_SS --> C_prec"),
    ],
)
def test_direction(cls, expected):
    """Test that dissolution moves hydrogen from the hydride to the solute and
    nucleation/growth the other way."""
    assert str(make(cls)) == expected


@pytest.mark.parametrize("cls", HYDRIDE_CLASSES)
def test_arg_to_species_defaults_to_empty(cls):
    """Test that the parameters depend on no species unless a mapping is given."""
    assert make(cls).arg_to_species == {}


@pytest.mark.parametrize("cls", HYDRIDE_CLASSES)
def test_rate_coefficients_end_with_rate_constant(cls):
    """Test that the problem converts the rate constant (after the solubility)."""
    reaction = make(cls)
    assert reaction.rate_coefficients[1:] == [reaction.rate_constant]


@pytest.mark.parametrize("cls", HYDRIDE_CLASSES)
def test_repr_names_class_and_parameters(cls):
    """Test that repr shows the class, the direction and both parameters."""
    reaction = make(cls, K_S_0=1.5, E_K_S=0.3, rate_constant=3.0)
    assert repr(reaction) == (
        f"{cls.__name__}({reaction}, K_S_0=1.5, E_K_S=0.3, rate_constant=3.0)"
    )


@pytest.mark.parametrize("cls", HYDRIDE_CLASSES)
def test_is_a_reaction_base(cls):
    """Test that the hydride reactions can be used wherever a ReactionBase can."""
    assert isinstance(make(cls), F.ReactionBase)


# ---------------------------------------------------------------- validation


@pytest.mark.parametrize("cls", HYDRIDE_CLASSES)
@pytest.mark.parametrize("attribute", ["solute", "hydride"])
def test_species_must_be_species(cls, attribute):
    """Test that solute and hydride reject non-Species values."""
    reaction = make(cls)
    with pytest.raises(TypeError, match=f"{attribute} must be a festim.Species"):
        setattr(reaction, attribute, "C_SS")


@pytest.mark.parametrize(
    "value",
    [2.5, 1, ufl.as_ufl(2.0), lambda T: 1.0, lambda x, t: 1.0],
)
def test_rate_constant_stored_as_value(value):
    """Test that any festim.Value input is accepted and wrapped in a Value."""
    reaction = make(F.HydrideNucleation)
    reaction.rate_constant = value
    assert reaction.rate_constant.input_value is value


def test_rate_constant_keeps_given_value():
    """Test that a festim.Value is stored as is, not wrapped again."""
    value = F.Value(1.0)
    reaction = make(F.HydrideNucleation)
    reaction.rate_constant = value
    assert reaction.rate_constant is value


def test_rate_constant_string_type_error():
    """Test that an unsupported type is rejected (by festim.Value)."""
    reaction = make(F.HydrideNucleation)
    with pytest.raises(TypeError, match="Value must be a float"):
        reaction.rate_constant = "1.0"


def test_unmapped_species_argument_raises():
    """Test that a rate constant depending on a species missing from
    arg_to_species is rejected at construction."""
    with pytest.raises(ValueError, match=r"depend on \['c_s'\]"):
        make(F.HydrideNucleation, rate_constant=lambda c_s: 1.0)


@pytest.mark.parametrize("cls", HYDRIDE_CLASSES)
def test_arg_to_species_applied_to_rate_constant(cls):
    """Test that the mapping is passed on to the rate constant Value."""
    solute = F.Species("C_SS")
    reaction = cls(
        solute=solute,
        hydride=F.Species("C_prec", mobile=False),
        volume=volume,
        K_S_0=1.0,
        E_K_S=0.0,
        rate_constant=lambda c_s: c_s,
        arg_to_species={"c_s": solute},
    )
    assert reaction.rate_constant.species_dependent_value == {"c_s": solute}


@pytest.mark.parametrize("attribute", ["K_S_0", "E_K_S"])
@pytest.mark.parametrize("value", ["1.0", True, None, lambda T: 1.0])
def test_solubility_parameter_type_error(attribute, value):
    """Test that K_S_0 and E_K_S reject non-numeric values."""
    with pytest.raises(TypeError, match=f"{attribute} must be a float or int"):
        make(F.HydrideNucleation, **{attribute: value})


@pytest.mark.parametrize("value", [0, -1.0])
def test_K_S_0_must_be_positive(value):
    """Test that K_S_0 rejects non-positive values."""
    with pytest.raises(ValueError, match="K_S_0 must be positive"):
        make(F.HydrideNucleation, K_S_0=value)


@pytest.mark.parametrize("attribute, value", [("K_S_0", 3), ("E_K_S", -0.2)])
def test_solubility_parameter_accepted(attribute, value):
    """Test that ints and negative activation energies are accepted."""
    reaction = make(F.HydrideNucleation, **{attribute: value})
    assert getattr(reaction, attribute) == value


@pytest.mark.parametrize("value", ["2.5", True, None])
def test_avrami_exponent_type_error(value):
    """Test that avrami_exponent rejects non-numeric values."""
    with pytest.raises(TypeError, match="avrami_exponent must be a float or int"):
        make(F.HydrideGrowth, avrami_exponent=value)


@pytest.mark.parametrize("value", [0, -2.5])
def test_avrami_exponent_must_be_positive(value):
    """Test that avrami_exponent rejects non-positive values."""
    with pytest.raises(ValueError, match="avrami_exponent must be positive"):
        make(F.HydrideGrowth, avrami_exponent=value)


def test_base_rate_not_implemented():
    """Test that HydrideReaction.rate must be implemented by subclasses."""
    reaction = F.HydrideReaction(
        solute=F.Species("A"),
        hydride=F.Species("B", mobile=False),
        volume=volume,
        K_S_0=1.0,
        E_K_S=0.0,
        rate_constant=1.0,
        dissolves=True,
    )
    with pytest.raises(NotImplementedError):
        reaction.rate(ufl.as_ufl(1.0), ufl.as_ufl(1.0))


# ---------------------------------------------------------------- reaction term


def test_reaction_term_reads_discontinuous_solutions():
    """Test that in the discontinuous case the concentrations are the species'
    solutions on the reaction volume."""
    reaction = make(F.HydrideDissolution)
    reaction.solute.subdomain_to_solution = {volume: ufl.as_ufl(40.0)}
    reaction.hydride.subdomain_to_solution = {volume: ufl.as_ufl(250.0)}
    convert(reaction)
    assert np.isclose(float(reaction.reaction_term()), 2.0 * (100.0 - 40.0))


@pytest.mark.parametrize("cls", HYDRIDE_CLASSES)
def test_reaction_term_evaluates_callables_of_T(cls):
    """Test that a callable parameter of T is evaluated at the temperature: the
    rate scales with a rate constant proportional to T."""
    rates = []
    for T in (400.0, 800.0):
        reaction = make(cls, K_S_0=144.0, rate_constant=lambda T: 1e-3 * T)
        reaction.solute.prev_solution = ufl.as_ufl(200.0)
        reaction.hydride.prev_solution = ufl.as_ufl(88.0)
        c_s = 40.0 if cls is F.HydrideDissolution else 200.0
        rates.append(evaluate(reaction, c_s, 88.0, T=T))
    assert np.isclose(rates[1], 2 * rates[0])


@pytest.mark.parametrize(
    "cls, c_s, c_h, expected",
    [
        (F.HydrideDissolution, 40.0, 250.0, (40.0 / 290.0) * (100.0 - 40.0)),
        (F.HydrideNucleation, 540.0, 10.0, (540.0 / 550.0) * (540.0 - 100.0)),
    ],
)
def test_concentration_dependent_rate_constant(cls, c_s, c_h, expected):
    """Test that a rate constant of the solute and hydride concentrations, mapped
    through arg_to_species, is evaluated at the current concentrations."""
    solute = F.Species("C_SS")
    hydride = F.Species("C_prec", mobile=False)
    reaction = cls(
        solute=solute,
        hydride=hydride,
        volume=volume,
        K_S_0=100.0,
        E_K_S=0.0,
        rate_constant=lambda c_s, c_h: c_s / (c_s + c_h),
        arg_to_species={"c_s": solute, "c_h": hydride},
    )
    assert np.isclose(evaluate(reaction, c_s, c_h), expected)


@pytest.mark.parametrize("cls", HYDRIDE_CLASSES)
@pytest.mark.parametrize("T", [450.0, 650.0])
def test_solubility_follows_arrhenius(cls, T):
    """Test that the solubility is K_S_0 exp(-E_K_S / k_B T): with the solute at
    exactly that value, every mechanism is at its threshold and the rate is 0."""
    K_S_0, E_K_S = 1.02e5, 0.37
    TSS = K_S_0 * np.exp(-E_K_S / (F.k_B * T))
    reaction = make(cls, K_S_0=K_S_0, E_K_S=E_K_S)
    reaction.solute.prev_solution = ufl.as_ufl(TSS)
    reaction.hydride.prev_solution = ufl.as_ufl(10.0)
    assert np.isclose(evaluate(reaction, TSS, 10.0, T=T), 0.0, atol=1e-6)


@pytest.mark.parametrize("T", [450.0, 650.0])
def test_nucleation_rate_with_arrhenius_solubility(T):
    """Test R = K_N (c_s - TSS_P(T)) with TSS_P from K_S_0 and E_K_S."""
    K_S_0, E_K_S = 3.08e4, 0.26
    TSS = K_S_0 * np.exp(-E_K_S / (F.k_B * T))
    reaction = make(F.HydrideNucleation, K_S_0=K_S_0, E_K_S=E_K_S)
    assert np.isclose(evaluate(reaction, TSS + 50.0, 0.0, T=T), 2.0 * 50.0)


# ---------------------------------------------------------------- dissolution


@pytest.mark.parametrize(
    "c_s, c_h, expected",
    [
        (40.0, 250.0, 2.0 * (100.0 - 40.0)),  # undersaturated, plenty of hydride
        (95.0, 3.0, 2.0 * 3.0),  # capped by the hydride left
        (100.0, 250.0, 0.0),  # at the solubility
        (150.0, 250.0, 0.0),  # supersaturated
        (40.0, 0.0, 0.0),  # no hydride
        (40.0, -1.0, 0.0),  # negative hydride (Newton overshoot)
    ],
)
def test_dissolution_rate(c_s, c_h, expected):
    """Test R = K_D max(min(TSS_D - c_s, c_h), 0)."""
    assert np.isclose(evaluate(make(F.HydrideDissolution), c_s, c_h), expected)


# ---------------------------------------------------------------- nucleation


@pytest.mark.parametrize(
    "c_s, expected",
    [(540.0, 2.0 * (540.0 - 100.0)), (100.0, 0.0), (60.0, 0.0)],
)
def test_nucleation_rate(c_s, expected):
    """Test R = K_N (c_s - TSS_P) above TSS_P and 0 below."""
    assert np.isclose(evaluate(make(F.HydrideNucleation), c_s, 0.0), expected)


# ---------------------------------------------------------------- growth


def jmak(c_s, c_h, TSS, K, p):
    """Reference JMAK growth rate (Passelaigue et al. 2021, Eq. 3)."""
    excess = c_s + c_h - TSS
    x = c_h / excess
    return K * excess * p * (1 - x) * (-np.log(1 - x)) ** (1 - 1 / p)


@pytest.mark.parametrize(
    "c_s, c_h, p",
    [(288.0, 1e-6, 2.5), (200.0, 88.0, 2.5), (150.0, 138.0, 2.5), (200.0, 88.0, 1.5)],
)
def test_growth_rate_matches_jmak(c_s, c_h, p):
    """Test that the growth rate is the JMAK rate of Eq. 3."""
    rate = growth_rate(c_s, c_h, avrami_exponent=p, K_S_0=144.0)
    assert np.isclose(rate, jmak(c_s, c_h, 144.0, 2.0, p))


@pytest.mark.parametrize(
    "c_s, c_h_n",
    [(100.0, 50.0), (144.0, 50.0), (200.0, 0.0), (200.0, -1.0)],
)
def test_growth_inactive(c_s, c_h_n):
    """Test that growth is off at or below TSS_D, or without existing hydride."""
    assert growth_rate(c_s, max(c_h_n, 0.0), c_h_n=c_h_n, K_S_0=144.0) == 0


def test_growth_advancement_uses_previous_step():
    """Test that x is taken from the previous-step concentrations, while the
    excess factor (c_tot - TSS_D) uses the current ones."""
    rate = growth_rate(200.0, 88.0, c_s_n=230.0, c_h_n=58.0, K_S_0=144.0)
    x_n = 58.0 / (230.0 + 58.0 - 144.0)
    expected = 2.0 * (288.0 - 144.0) * 2.5 * (1 - x_n) * (-np.log(1 - x_n)) ** 0.6
    assert np.isclose(rate, expected)


def test_growth_rate_finite_at_full_precipitation():
    """Test that the rate stays finite when all excess hydrogen has precipitated
    (x = 1)."""
    assert np.isfinite(growth_rate(144.0 + 1e-9, 144.0, K_S_0=144.0))


@pytest.mark.parametrize("value", ["1e-8", True, None])
def test_hydride_threshold_type_error(value):
    """Test that hydride_threshold rejects non-numeric values."""
    with pytest.raises(TypeError, match="hydride_threshold must be a float or int"):
        make(F.HydrideGrowth, hydride_threshold=value)


def test_hydride_threshold_must_be_non_negative():
    """Test that hydride_threshold rejects negative values."""
    with pytest.raises(ValueError, match="hydride_threshold must be non-negative"):
        make(F.HydrideGrowth, hydride_threshold=-1e-8)


@pytest.mark.parametrize(
    "c_h_n, expected_active", [(6e-13, False), (1e-8, False), (1e-6, True)]
)
def test_hydride_threshold_switches_growth(c_h_n, expected_active):
    """Test that growth is off at or below hydride_threshold (e.g. the residue of
    a complete dissolution) and on above it (e.g. a 1e-6 wt.ppm seed)."""
    rate = growth_rate(288.0, c_h_n, K_S_0=144.0, hydride_threshold=1e-8)
    assert (rate > 0) == expected_active
