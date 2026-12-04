import numpy as np
import pytest
import ufl

import festim as F

HYDRIDE_CLASSES = [F.HydrideDissolution, F.HydrideNucleation, F.HydrideGrowth]


@pytest.fixture
def solute():
    """The mobile species, hydrogen in solid solution."""
    return F.Species("C_SS")


@pytest.fixture
def hydride():
    """The immobile species, precipitated hydrogen."""
    return F.Species("C_prec", mobile=False)


@pytest.fixture
def make_reaction(solute, hydride, dummy_volume):
    """A factory of hydride reactions between the solute and hydride fixtures.

    The default E_K_S = 0 makes the solubility K_S_0 at any temperature. A float
    rate constant is passed as a ufl constant, which festim.Value converts without
    a mesh.
    """

    def make(cls, K_S_0=100.0, E_K_S=0.0, rate_constant=2.0, **kwargs):
        if isinstance(rate_constant, float | int):
            rate_constant = ufl.as_ufl(rate_constant)
        return cls(
            solute=solute,
            hydride=hydride,
            volume=dummy_volume,
            K_S_0=K_S_0,
            E_K_S=E_K_S,
            rate_constant=rate_constant,
            **kwargs,
        )

    return make


@pytest.fixture
def growth_rate(make_reaction):
    """HydrideGrowth's reaction term as a float, with the previous-step
    concentrations defaulting to the current ones."""

    def rate(c_s, c_h, c_s_n=None, c_h_n=None, **kwargs):
        reaction = make_reaction(F.HydrideGrowth, **kwargs)
        set_previous(
            reaction, c_s if c_s_n is None else c_s_n, c_h if c_h_n is None else c_h_n
        )
        return evaluate(reaction, c_s, c_h)

    return rate


def convert(reaction, T=500.0):
    """Convert the reaction's parameters as the problem does, at temperature T."""
    for value in reaction.rate_coefficients:
        value.convert_input_value(temperature=ufl.as_ufl(T), up_to_ufl_expr=True)


def set_previous(reaction, c_s_n, c_h_n):
    """Set uniform previous-step concentrations (read by HydrideGrowth)."""
    reaction.solute.prev_solution = ufl.as_ufl(c_s_n)
    reaction.hydride.prev_solution = ufl.as_ufl(c_h_n)


def evaluate(reaction, c_s, c_h, T=500.0):
    """The reaction term, as a float, for uniform concentrations c_s and c_h."""
    reaction.solute.solution = ufl.as_ufl(c_s)
    reaction.hydride.solution = ufl.as_ufl(c_h)
    convert(reaction, T)
    return float(reaction.reaction_term())


# ---------------------------------------------------------------- structure


@pytest.mark.parametrize(
    "cls, expected",
    [
        (F.HydrideDissolution, "C_prec --> C_SS"),
        (F.HydrideNucleation, "C_SS --> C_prec"),
        (F.HydrideGrowth, "C_SS --> C_prec"),
    ],
)
def test_direction(make_reaction, cls, expected):
    """Test that dissolution moves hydrogen from the hydride to the solute and
    nucleation/growth the other way."""
    # BUILD
    reaction = make_reaction(cls)

    # TEST
    assert str(reaction) == expected


@pytest.mark.parametrize("cls", HYDRIDE_CLASSES)
def test_arg_to_species_defaults_to_empty(make_reaction, cls):
    """Test that the parameters depend on no species unless a mapping is given."""
    # BUILD
    reaction = make_reaction(cls)

    # TEST
    assert reaction.arg_to_species == {}


@pytest.mark.parametrize("cls", HYDRIDE_CLASSES)
def test_rate_coefficients_end_with_rate_constant(make_reaction, cls):
    """Test that the problem converts the rate constant (after the solubility)."""
    # BUILD
    reaction = make_reaction(cls)

    # TEST
    assert reaction.rate_coefficients[1:] == [reaction.rate_constant]


@pytest.mark.parametrize("cls", HYDRIDE_CLASSES)
def test_repr_names_class_and_parameters(make_reaction, cls):
    """Test that repr shows the class, the direction and both parameters."""
    # BUILD
    reaction = make_reaction(cls, K_S_0=1.5, E_K_S=0.3, rate_constant=3.0)

    # TEST
    assert repr(reaction) == (
        f"{cls.__name__}({reaction}, K_S_0=1.5, E_K_S=0.3, rate_constant=3.0)"
    )


@pytest.mark.parametrize("cls", HYDRIDE_CLASSES)
def test_is_a_reaction_base(make_reaction, cls):
    """Test that the hydride reactions can be used wherever a ReactionBase can."""
    # BUILD
    reaction = make_reaction(cls)

    # TEST
    assert isinstance(reaction, F.ReactionBase)


# ---------------------------------------------------------------- validation


@pytest.mark.parametrize("cls", HYDRIDE_CLASSES)
@pytest.mark.parametrize("attribute", ["solute", "hydride"])
def test_species_must_be_species(make_reaction, cls, attribute):
    """Test that solute and hydride reject non-Species values."""
    # BUILD
    reaction = make_reaction(cls)

    # TEST
    with pytest.raises(TypeError, match=f"{attribute} must be a festim.Species"):
        setattr(reaction, attribute, "C_SS")


@pytest.mark.parametrize(
    "value",
    [2.5, 1, ufl.as_ufl(2.0), lambda T: 1.0, lambda x, t: 1.0],
)
def test_rate_constant_stored_as_value(make_reaction, value):
    """Test that any festim.Value input is accepted and wrapped in a Value."""
    # BUILD
    reaction = make_reaction(F.HydrideNucleation)

    # RUN
    reaction.rate_constant = value

    # TEST
    assert reaction.rate_constant.input_value is value


def test_rate_constant_keeps_given_value(make_reaction):
    """Test that a festim.Value is stored as is, not wrapped again."""
    # BUILD
    value = F.Value(1.0)
    reaction = make_reaction(F.HydrideNucleation)

    # RUN
    reaction.rate_constant = value

    # TEST
    assert reaction.rate_constant is value


def test_rate_constant_string_type_error(make_reaction):
    """Test that an unsupported type is rejected (by festim.Value)."""
    # BUILD
    reaction = make_reaction(F.HydrideNucleation)

    # TEST
    with pytest.raises(TypeError, match="Value must be a float"):
        reaction.rate_constant = "1.0"


def test_unmapped_species_argument_raises(make_reaction):
    """Test that a rate constant depending on a species missing from
    arg_to_species is rejected at construction."""
    # TEST
    with pytest.raises(ValueError, match=r"depend on \['c_s'\]"):
        make_reaction(F.HydrideNucleation, rate_constant=lambda c_s: 1.0)


@pytest.mark.parametrize("cls", HYDRIDE_CLASSES)
def test_arg_to_species_applied_to_rate_constant(make_reaction, solute, cls):
    """Test that the mapping is passed on to the rate constant Value."""
    # BUILD
    reaction = make_reaction(
        cls, rate_constant=lambda c_s: c_s, arg_to_species={"c_s": solute}
    )

    # TEST
    assert reaction.rate_constant.species_dependent_value == {"c_s": solute}


@pytest.mark.parametrize("attribute", ["K_S_0", "E_K_S"])
@pytest.mark.parametrize("value", ["1.0", True, None, lambda T: 1.0])
def test_solubility_parameter_type_error(make_reaction, attribute, value):
    """Test that K_S_0 and E_K_S reject non-numeric values."""
    # TEST
    with pytest.raises(TypeError, match=f"{attribute} must be a float or int"):
        make_reaction(F.HydrideNucleation, **{attribute: value})


@pytest.mark.parametrize("value", [0, -1.0])
def test_K_S_0_must_be_positive(make_reaction, value):
    """Test that K_S_0 rejects non-positive values."""
    # TEST
    with pytest.raises(ValueError, match="K_S_0 must be positive"):
        make_reaction(F.HydrideNucleation, K_S_0=value)


@pytest.mark.parametrize("attribute, value", [("K_S_0", 3), ("E_K_S", -0.2)])
def test_solubility_parameter_accepted(make_reaction, attribute, value):
    """Test that ints and negative activation energies are accepted."""
    # BUILD
    reaction = make_reaction(F.HydrideNucleation, **{attribute: value})

    # TEST
    assert getattr(reaction, attribute) == value


@pytest.mark.parametrize("value", ["2.5", True, None])
def test_avrami_exponent_type_error(make_reaction, value):
    """Test that avrami_exponent rejects non-numeric values."""
    # TEST
    with pytest.raises(TypeError, match="avrami_exponent must be a float or int"):
        make_reaction(F.HydrideGrowth, avrami_exponent=value)


@pytest.mark.parametrize("value", [0, -2.5])
def test_avrami_exponent_must_be_positive(make_reaction, value):
    """Test that avrami_exponent rejects non-positive values."""
    # TEST
    with pytest.raises(ValueError, match="avrami_exponent must be positive"):
        make_reaction(F.HydrideGrowth, avrami_exponent=value)


def test_base_rate_not_implemented(make_reaction):
    """Test that HydrideReaction.rate must be implemented by subclasses."""
    # BUILD
    reaction = make_reaction(F.HydrideReaction, dissolves=True)

    # TEST
    with pytest.raises(NotImplementedError):
        reaction.rate(ufl.as_ufl(1.0), ufl.as_ufl(1.0))


# ---------------------------------------------------------------- reaction term


def test_reaction_term_reads_discontinuous_solutions(make_reaction, dummy_volume):
    """Test that in the discontinuous case the concentrations are the species'
    solutions on the reaction volume."""
    # BUILD
    reaction = make_reaction(F.HydrideDissolution)
    reaction.solute.subdomain_to_solution = {dummy_volume: ufl.as_ufl(40.0)}
    reaction.hydride.subdomain_to_solution = {dummy_volume: ufl.as_ufl(250.0)}

    # RUN
    convert(reaction)
    rate = float(reaction.reaction_term())

    # TEST
    assert np.isclose(rate, 2.0 * (100.0 - 40.0))


@pytest.mark.parametrize("cls", HYDRIDE_CLASSES)
def test_reaction_term_evaluates_callables_of_T(make_reaction, cls):
    """Test that a callable parameter of T is evaluated at the temperature: the
    rate scales with a rate constant proportional to T."""
    # BUILD
    reaction = make_reaction(cls, K_S_0=144.0, rate_constant=lambda T: 1e-3 * T)
    set_previous(reaction, 200.0, 88.0)
    c_s = 40.0 if cls is F.HydrideDissolution else 200.0

    # RUN
    rate_400 = evaluate(reaction, c_s, 88.0, T=400.0)
    rate_800 = evaluate(reaction, c_s, 88.0, T=800.0)

    # TEST
    assert np.isclose(rate_800, 2 * rate_400)


@pytest.mark.parametrize(
    "cls, c_s, c_h, expected",
    [
        (F.HydrideDissolution, 40.0, 250.0, (40.0 / 290.0) * (100.0 - 40.0)),
        (F.HydrideNucleation, 540.0, 10.0, (540.0 / 550.0) * (540.0 - 100.0)),
    ],
)
def test_concentration_dependent_rate_constant(
    make_reaction, solute, hydride, cls, c_s, c_h, expected
):
    """Test that a rate constant of the solute and hydride concentrations, mapped
    through arg_to_species, is evaluated at the current concentrations."""
    # BUILD
    reaction = make_reaction(
        cls,
        rate_constant=lambda c_s, c_h: c_s / (c_s + c_h),
        arg_to_species={"c_s": solute, "c_h": hydride},
    )

    # RUN
    rate = evaluate(reaction, c_s, c_h)

    # TEST
    assert np.isclose(rate, expected)


@pytest.mark.parametrize("cls", HYDRIDE_CLASSES)
@pytest.mark.parametrize("T", [450.0, 650.0])
def test_solubility_follows_arrhenius(make_reaction, cls, T):
    """Test that the solubility is K_S_0 exp(-E_K_S / k_B T): with the solute at
    exactly that value, every mechanism is at its threshold and the rate is 0."""
    # BUILD
    K_S_0, E_K_S = 1.02e5, 0.37
    TSS = K_S_0 * np.exp(-E_K_S / (F.k_B * T))
    reaction = make_reaction(cls, K_S_0=K_S_0, E_K_S=E_K_S)
    set_previous(reaction, TSS, 10.0)

    # RUN
    rate = evaluate(reaction, TSS, 10.0, T=T)

    # TEST
    assert np.isclose(rate, 0.0, atol=1e-6)


@pytest.mark.parametrize("T", [450.0, 650.0])
def test_nucleation_rate_with_arrhenius_solubility(make_reaction, T):
    """Test R = K_N (c_s - TSS_P(T)) with TSS_P from K_S_0 and E_K_S."""
    # BUILD
    K_S_0, E_K_S = 3.08e4, 0.26
    TSS = K_S_0 * np.exp(-E_K_S / (F.k_B * T))
    reaction = make_reaction(F.HydrideNucleation, K_S_0=K_S_0, E_K_S=E_K_S)

    # RUN
    rate = evaluate(reaction, TSS + 50.0, 0.0, T=T)

    # TEST
    assert np.isclose(rate, 2.0 * 50.0)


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
def test_dissolution_rate(make_reaction, c_s, c_h, expected):
    """Test R = K_D max(min(TSS_D - c_s, c_h), 0)."""
    # BUILD
    reaction = make_reaction(F.HydrideDissolution)

    # RUN
    rate = evaluate(reaction, c_s, c_h)

    # TEST
    assert np.isclose(rate, expected)


# ---------------------------------------------------------------- nucleation


@pytest.mark.parametrize(
    "c_s, expected",
    [(540.0, 2.0 * (540.0 - 100.0)), (100.0, 0.0), (60.0, 0.0)],
)
def test_nucleation_rate(make_reaction, c_s, expected):
    """Test R = K_N (c_s - TSS_P) above TSS_P and 0 below."""
    # BUILD
    reaction = make_reaction(F.HydrideNucleation)

    # RUN
    rate = evaluate(reaction, c_s, 0.0)

    # TEST
    assert np.isclose(rate, expected)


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
def test_growth_rate_matches_jmak(growth_rate, c_s, c_h, p):
    """Test that the growth rate is the JMAK rate of Eq. 3."""
    # RUN
    rate = growth_rate(c_s, c_h, avrami_exponent=p, K_S_0=144.0)

    # TEST
    assert np.isclose(rate, jmak(c_s, c_h, 144.0, 2.0, p))


@pytest.mark.parametrize(
    "c_s, c_h_n",
    [(100.0, 50.0), (144.0, 50.0), (200.0, 0.0), (200.0, -1.0)],
)
def test_growth_inactive(growth_rate, c_s, c_h_n):
    """Test that growth is off at or below TSS_D, or without existing hydride."""
    # RUN
    rate = growth_rate(c_s, max(c_h_n, 0.0), c_h_n=c_h_n, K_S_0=144.0)

    # TEST
    assert rate == 0


def test_growth_advancement_uses_previous_step(growth_rate):
    """Test that x is taken from the previous-step concentrations, while the
    excess factor (c_tot - TSS_D) uses the current ones."""
    # BUILD
    x_n = 58.0 / (230.0 + 58.0 - 144.0)
    expected = 2.0 * (288.0 - 144.0) * 2.5 * (1 - x_n) * (-np.log(1 - x_n)) ** 0.6

    # RUN
    rate = growth_rate(200.0, 88.0, c_s_n=230.0, c_h_n=58.0, K_S_0=144.0)

    # TEST
    assert np.isclose(rate, expected)


def test_growth_rate_finite_at_full_precipitation(growth_rate):
    """Test that the rate stays finite when all excess hydrogen has precipitated
    (x = 1)."""
    # RUN
    rate = growth_rate(144.0 + 1e-9, 144.0, K_S_0=144.0)

    # TEST
    assert np.isfinite(rate)


@pytest.mark.parametrize("value", ["1e-8", True, None])
def test_hydride_threshold_type_error(make_reaction, value):
    """Test that hydride_threshold rejects non-numeric values."""
    # TEST
    with pytest.raises(TypeError, match="hydride_threshold must be a float or int"):
        make_reaction(F.HydrideGrowth, hydride_threshold=value)


def test_hydride_threshold_must_be_non_negative(make_reaction):
    """Test that hydride_threshold rejects negative values."""
    # TEST
    with pytest.raises(ValueError, match="hydride_threshold must be non-negative"):
        make_reaction(F.HydrideGrowth, hydride_threshold=-1e-8)


@pytest.mark.parametrize(
    "c_h_n, expected_active", [(6e-13, False), (1e-8, False), (1e-6, True)]
)
def test_hydride_threshold_switches_growth(growth_rate, c_h_n, expected_active):
    """Test that growth is off at or below hydride_threshold (e.g. the residue of
    a complete dissolution) and on above it (e.g. a seed)."""
    # RUN
    rate = growth_rate(288.0, c_h_n, K_S_0=144.0, hydride_threshold=1e-8)

    # TEST
    assert (rate > 0) == expected_active
