"""Hydride precipitation and dissolution reactions.

The three mechanisms of the Hydride Nucleation-Growth-Dissolution (HNGD) model
(Passelaigue et al., J. Nucl. Mater. 544 (2021) 152683), each written as a
:class:`~festim.reactions.reaction.ReactionBase` between a mobile solute species
(hydrogen in solid solution) and an immobile hydride species (precipitated
hydrogen).
"""

from collections.abc import Callable

import ufl
from dolfinx import fem

from festim import k_B
from festim.helpers import Value, solution_on
from festim.reactions.reaction import ReactionBase
from festim.species import Species
from festim.subdomain.volume_subdomain import VolumeSubdomain


class HydrideReaction(ReactionBase):
    """Base class for reactions exchanging hydrogen between a solute species and a
    hydride species.

    The terminal solid solubility the reaction drives the solute towards follows
    an Arrhenius law, :math:`K_S = K_{S,0} \\exp(-E_{K_S} / k_B T)`, as the
    solubility of a festim.Material does. ``rate_constant`` is a festim.Value,
    converted by the problem like the rates of any other reaction: a float, a ufl
    expression, or a callable of the temperature ``T``, the spatial coordinate
    ``x``, the time ``t`` and/or species concentrations, referenced by name through
    ``arg_to_species``. Subclasses implement :meth:`rate`, the net rate built from
    the converted solubility and rate constant and the solute and hydride
    concentrations.

    Arguments:
        solute: The mobile species holding the hydrogen in solid solution.
        hydride: The immobile species holding the precipitated hydrogen.
        volume: The volume subdomain where the reaction takes place.
        K_S_0: The pre-exponential factor of the terminal solid solubility, in the
            units of the concentrations (m-3).
        E_K_S: The activation energy of the terminal solid solubility, in eV.
        rate_constant: The kinetic rate constant of the reaction.
        dissolves: True if the reaction moves hydrogen from the hydride into solid
            solution, False if it moves it from solid solution into the hydride.
        arg_to_species: A dictionary mapping argument names in a callable
            ``rate_constant`` to festim.Species objects, allowing it to depend on
            species concentrations, e.g. ``{"c_s": solute, "c_h": hydride}``.
            Defaults to None.

    Attributes:
        solute: The mobile species holding the hydrogen in solid solution.
        hydride: The immobile species holding the precipitated hydrogen.
        K_S_0: The pre-exponential factor of the terminal solid solubility.
        E_K_S: The activation energy of the terminal solid solubility, in eV.
        rate_constant: The kinetic rate constant of the reaction, as a festim.Value.
    """

    solute: Species
    hydride: Species
    K_S_0: float
    E_K_S: float
    rate_constant: Value

    def __init__(
        self,
        solute: Species,
        hydride: Species,
        volume: VolumeSubdomain,
        K_S_0: float,
        E_K_S: float,
        rate_constant: float
        | int
        | Callable
        | fem.Constant
        | ufl.core.expr.Expr
        | Value,
        dissolves: bool,
        arg_to_species: dict[str, Species] | None = None,
    ) -> None:
        self.solute = solute
        self.hydride = hydride
        self.K_S_0 = K_S_0
        self.E_K_S = E_K_S
        # converted by the problem with the temperature of the reaction volume; the
        # lambda reads K_S_0 and E_K_S through self, so later changes are picked up
        self._solubility = Value(
            lambda T: self.K_S_0 * ufl.exp(-self.E_K_S / (k_B * T))
        )
        # set before the base __init__, whose arg_to_species validation inspects it
        self.rate_constant = rate_constant

        super().__init__(
            reaction_rate=None,
            volume=volume,
            reactant=hydride if dissolves else solute,
            product=solute if dissolves else hydride,
            arg_to_species=arg_to_species,
        )

    @property
    def solute(self) -> Species:
        return self._solute

    @solute.setter
    def solute(self, value: Species) -> None:
        if not isinstance(value, Species):
            raise TypeError(
                f"solute must be a festim.Species, not {type(value).__name__}"
            )
        self._solute = value

    @property
    def hydride(self) -> Species:
        return self._hydride

    @hydride.setter
    def hydride(self, value: Species) -> None:
        if not isinstance(value, Species):
            raise TypeError(
                f"hydride must be a festim.Species, not {type(value).__name__}"
            )
        self._hydride = value

    @property
    def K_S_0(self) -> float:
        return self._K_S_0

    @K_S_0.setter
    def K_S_0(self, value: float) -> None:
        if not isinstance(value, float | int) or isinstance(value, bool):
            raise TypeError(f"K_S_0 must be a float or int, not {type(value).__name__}")
        if value <= 0:
            raise ValueError(f"K_S_0 must be positive, not {value}")
        self._K_S_0 = value

    @property
    def E_K_S(self) -> float:
        return self._E_K_S

    @E_K_S.setter
    def E_K_S(self, value: float) -> None:
        if not isinstance(value, float | int) or isinstance(value, bool):
            raise TypeError(f"E_K_S must be a float or int, not {type(value).__name__}")
        self._E_K_S = value

    @property
    def rate_constant(self) -> Value:
        return self._rate_constant

    @rate_constant.setter
    def rate_constant(
        self, value: float | int | Callable | fem.Constant | ufl.core.expr.Expr | Value
    ) -> None:
        if isinstance(value, Value):
            self._rate_constant = value
        else:
            self._rate_constant = Value(value)

    @property
    def rate_coefficients(self) -> list[Value]:
        return [self._solubility, self.rate_constant]

    def reaction_term(self) -> ufl.core.expr.Expr:
        """The net reaction rate ``R`` as a ufl expression.

        The solubility and ``rate_constant`` must already be converted to fenics
        objects (done by
        ``HydrogenTransportProblem.convert_reaction_rates_to_fenics_objects``).

        Returns:
            The net reaction rate to be unpacked into particle sources.
        """
        return self.rate(
            self._concentration(self.solute), self._concentration(self.hydride)
        )

    def rate(
        self, c_s: ufl.core.expr.Expr, c_h: ufl.core.expr.Expr
    ) -> ufl.core.expr.Expr:
        """The net reaction rate, from the converted solubility and
        ``rate_constant`` and the given concentrations.

        Args:
            c_s: The solute concentration.
            c_h: The hydride concentration.

        Returns:
            The net rate, always non-negative, at which hydrogen moves from the
            reactant to the product.
        """
        raise NotImplementedError

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}({self}, K_S_0={self.K_S_0}, E_K_S={self.E_K_S}, "
            f"rate_constant={self.rate_constant})"
        )

    def _concentration(self, species: Species) -> ufl.core.expr.Expr:
        """The concentration of a species in the reaction volume, resolved as
        festim.Value resolves species arguments."""
        if species.concentration is not None:
            return species.concentration
        # discontinuous case: one solution per subdomain
        return solution_on(species, self.volume)

    def _previous(self, species: Species) -> ufl.core.expr.Expr:
        """The concentration of a species at the previous time step."""
        if species.prev_solution is not None:
            return species.prev_solution
        # discontinuous case: one previous solution per subdomain
        return species.subdomain_to_prev_solution[self.volume]


class HydrideDissolution(HydrideReaction):
    """Dissolution of hydrides into solid solution.

    When the solute concentration is below the dissolution solubility
    :math:`\\text{TSS}_D` and hydrides are present, hydrogen moves from the hydride
    into solid solution at the rate

    .. math::

        R = K_D \\max\\left(\\min\\left(\\text{TSS}_D - c_s, c_h\\right), 0\\right)

    The driving force is capped by the hydride concentration, as in the reference
    HNGD implementation (github.com/FloPasselaigue/HNGD), so a hydride cannot
    release more hydrogen than it holds: the rate falls continuously to zero as
    the last hydride dissolves, instead of switching off at :math:`c_h = 0`.

    Arguments:
        solute: The mobile species holding the hydrogen in solid solution.
        hydride: The immobile species holding the precipitated hydrogen.
        volume: The volume subdomain where the reaction takes place.
        K_S_0: The pre-exponential factor of the dissolution terminal solid
            solubility :math:`\\text{TSS}_D`, in the units of the
            concentrations (m-3).
        E_K_S: The activation energy of :math:`\\text{TSS}_D`, in eV.
        rate_constant: The dissolution rate constant :math:`K_D`.
        arg_to_species: A dictionary mapping argument names in a callable
            ``rate_constant`` to festim.Species objects.
            Defaults to None.

    Examples:

        .. testcode:: HydrideDissolution

            import festim as F
            import ufl

            material = F.Material(D_0=1, E_D=0)
            volume = F.VolumeSubdomain(id=1, material=material)

            solute = F.Species("C_SS")
            hydride = F.Species("C_prec", mobile=False)

            reaction = F.HydrideDissolution(
                solute=solute,
                hydride=hydride,
                volume=volume,
                K_S_0=4.0e29,  # 1.02e5 wt.ppm of H in Zr
                E_K_S=0.37,
                rate_constant=lambda T: 1.11e3 * ufl.exp(-0.46 / (F.k_B * T)),
            )
            print(reaction)

        .. testoutput:: HydrideDissolution

            C_prec --> C_SS
    """

    def __init__(
        self,
        solute: Species,
        hydride: Species,
        volume: VolumeSubdomain,
        K_S_0: float,
        E_K_S: float,
        rate_constant: float
        | int
        | Callable
        | fem.Constant
        | ufl.core.expr.Expr
        | Value,
        arg_to_species: dict[str, Species] | None = None,
    ) -> None:
        super().__init__(
            solute,
            hydride,
            volume,
            K_S_0,
            E_K_S,
            rate_constant,
            dissolves=True,
            arg_to_species=arg_to_species,
        )

    def rate(
        self, c_s: ufl.core.expr.Expr, c_h: ufl.core.expr.Expr
    ) -> ufl.core.expr.Expr:
        TSS_D = self._solubility.fenics_object
        K_D = self.rate_constant.fenics_object
        return K_D * ufl.max_value(ufl.min_value(TSS_D - c_s, c_h), 0)


class HydrideNucleation(HydrideReaction):
    """Nucleation of new hydrides from a supersaturated solid solution.

    When the solute concentration exceeds the precipitation solubility
    :math:`\\text{TSS}_P`, hydrogen moves from solid solution into the hydride at
    the rate

    .. math::

        R = K_N \\left(c_s - \\text{TSS}_P\\right)

    Arguments:
        solute: The mobile species holding the hydrogen in solid solution.
        hydride: The immobile species holding the precipitated hydrogen.
        volume: The volume subdomain where the reaction takes place.
        K_S_0: The pre-exponential factor of the precipitation terminal solid
            solubility :math:`\\text{TSS}_P`, in the units of the
            concentrations (m-3).
        E_K_S: The activation energy of :math:`\\text{TSS}_P`, in eV.
        rate_constant: The nucleation rate constant :math:`K_N`.
        arg_to_species: A dictionary mapping argument names in a callable
            ``rate_constant`` to festim.Species objects.
            Defaults to None.

    Examples:

        .. testcode:: HydrideNucleation

            import festim as F

            material = F.Material(D_0=1, E_D=0)
            volume = F.VolumeSubdomain(id=1, material=material)

            solute = F.Species("C_SS")
            hydride = F.Species("C_prec", mobile=False)

            reaction = F.HydrideNucleation(
                solute=solute,
                hydride=hydride,
                volume=volume,
                K_S_0=1.21e29,  # 3.08e4 wt.ppm of H in Zr
                E_K_S=0.26,
                rate_constant=0.017,
            )
            print(reaction)

            # a rate constant depending on the concentrations, e.g. scaled by the
            # fraction of hydrogen still in solid solution
            reaction = F.HydrideNucleation(
                solute=solute,
                hydride=hydride,
                volume=volume,
                K_S_0=1.21e29,  # 3.08e4 wt.ppm of H in Zr
                E_K_S=0.26,
                rate_constant=lambda c_s, c_h: 0.017 * c_s / (c_s + c_h),
                arg_to_species={"c_s": solute, "c_h": hydride},
            )
            print(reaction)

        .. testoutput:: HydrideNucleation

            C_SS --> C_prec
            C_SS --> C_prec
    """

    def __init__(
        self,
        solute: Species,
        hydride: Species,
        volume: VolumeSubdomain,
        K_S_0: float,
        E_K_S: float,
        rate_constant: float
        | int
        | Callable
        | fem.Constant
        | ufl.core.expr.Expr
        | Value,
        arg_to_species: dict[str, Species] | None = None,
    ) -> None:
        super().__init__(
            solute,
            hydride,
            volume,
            K_S_0,
            E_K_S,
            rate_constant,
            dissolves=False,
            arg_to_species=arg_to_species,
        )

    def rate(
        self, c_s: ufl.core.expr.Expr, c_h: ufl.core.expr.Expr
    ) -> ufl.core.expr.Expr:
        TSS_P = self._solubility.fenics_object
        K_N = self.rate_constant.fenics_object
        return ufl.conditional(ufl.gt(c_s, TSS_P), K_N * (c_s - TSS_P), 0)


class HydrideGrowth(HydrideReaction):
    """Growth of existing hydrides, following the Johnson-Mehl-Avrami-Kolmogorov
    (JMAK) kinetics.

    When the solute concentration exceeds the dissolution solubility
    :math:`\\text{TSS}_D` and hydrides are present, hydrogen moves from solid
    solution into the hydride at the rate

    .. math::

        R = K_G \\left(c_\\text{tot} - \\text{TSS}_D\\right)
            p \\left(1 - x\\right) \\left(-\\ln(1 - x)\\right)^{1 - 1/p}

    where :math:`c_\\text{tot} = c_s + c_h` is the total hydrogen concentration,
    :math:`x = c_h / (c_\\text{tot} - \\text{TSS}_D)` the precipitation
    advancement and :math:`p` the Avrami exponent. Growth needs existing hydrides,
    so the hydride concentration must be seeded with a small positive value if no
    nucleation reaction is present to create them. Growth is only active where the
    hydride concentration exceeds ``hydride_threshold``: after a complete
    dissolution the hydride concentration decays towards zero without reaching it,
    and the residue must not act as a growth seed.

    The advancement :math:`x` (and the check that hydrides exist) is evaluated
    with the concentrations of the previous time step, the rest of the rate being
    implicit. Near :math:`x = 0` the JMAK factor behaves as :math:`x^{1 - 1/p}`,
    whose infinite slope makes a fully implicit Newton step overshoot to a
    negative hydride concentration, switching growth off so that it never starts.

    Arguments:
        solute: The mobile species holding the hydrogen in solid solution.
        hydride: The immobile species holding the precipitated hydrogen.
        volume: The volume subdomain where the reaction takes place.
        K_S_0: The pre-exponential factor of the dissolution terminal solid
            solubility :math:`\\text{TSS}_D`, in the units of the
            concentrations (m-3).
        E_K_S: The activation energy of :math:`\\text{TSS}_D`, in eV.
        rate_constant: The growth rate constant :math:`K_G`.
        avrami_exponent: The Avrami exponent :math:`p`. Defaults to 2.5 (platelet
            hydrides).
        hydride_threshold: The hydride concentration above which hydrides are
            considered present and growth is active, in the units of the
            concentrations (m-3). Defaults to 0. Set it well below any intended seed
            but above the residue left by dissolution, e.g. 4e16 m-3 (1e-8 wt.ppm
            of hydrogen in zirconium).
        arg_to_species: A dictionary mapping argument names in a callable
            ``rate_constant`` to festim.Species objects.
            Defaults to None.

    Attributes:
        avrami_exponent: The Avrami exponent.
        hydride_threshold: The hydride concentration above which growth is active.

    Examples:

        .. testcode:: HydrideGrowth

            import festim as F

            material = F.Material(D_0=1, E_D=0)
            volume = F.VolumeSubdomain(id=1, material=material)

            solute = F.Species("C_SS")
            hydride = F.Species("C_prec", mobile=False)

            reaction = F.HydrideGrowth(
                solute=solute,
                hydride=hydride,
                volume=volume,
                K_S_0=4.0e29,  # 1.02e5 wt.ppm of H in Zr
                E_K_S=0.37,
                rate_constant=1.71e-4,
            )
            print(reaction)

        .. testoutput:: HydrideGrowth

            C_SS --> C_prec
    """

    avrami_exponent: float
    hydride_threshold: float

    # floor on 1 - x, keeping ln(1 - x) finite at full precipitation
    _ONE_MINUS_X_MIN = 1e-14

    def __init__(
        self,
        solute: Species,
        hydride: Species,
        volume: VolumeSubdomain,
        K_S_0: float,
        E_K_S: float,
        rate_constant: float
        | int
        | Callable
        | fem.Constant
        | ufl.core.expr.Expr
        | Value,
        avrami_exponent: float = 2.5,
        hydride_threshold: float = 0.0,
        arg_to_species: dict[str, Species] | None = None,
    ) -> None:
        self.avrami_exponent = avrami_exponent
        self.hydride_threshold = hydride_threshold
        super().__init__(
            solute,
            hydride,
            volume,
            K_S_0,
            E_K_S,
            rate_constant,
            dissolves=False,
            arg_to_species=arg_to_species,
        )

    @property
    def avrami_exponent(self) -> float:
        return self._avrami_exponent

    @avrami_exponent.setter
    def avrami_exponent(self, value: float) -> None:
        if not isinstance(value, float | int) or isinstance(value, bool):
            raise TypeError(
                f"avrami_exponent must be a float or int, not {type(value).__name__}"
            )
        if value <= 0:
            raise ValueError(f"avrami_exponent must be positive, not {value}")
        self._avrami_exponent = value

    @property
    def hydride_threshold(self) -> float:
        return self._hydride_threshold

    @hydride_threshold.setter
    def hydride_threshold(self, value: float) -> None:
        if not isinstance(value, float | int) or isinstance(value, bool):
            raise TypeError(
                f"hydride_threshold must be a float or int, not {type(value).__name__}"
            )
        if value < 0:
            raise ValueError(f"hydride_threshold must be non-negative, not {value}")
        self._hydride_threshold = value

    def rate(
        self, c_s: ufl.core.expr.Expr, c_h: ufl.core.expr.Expr
    ) -> ufl.core.expr.Expr:
        TSS_D = self._solubility.fenics_object
        K_G = self.rate_constant.fenics_object
        p = self.avrami_exponent

        excess = c_s + c_h - TSS_D  # hydrogen above TSS_D, precipitated or not

        # the advancement x is lagged to the previous time step (see docstring)
        c_s_n = self._previous(self.solute)
        c_h_n = self._previous(self.hydride)
        excess_n = c_s_n + c_h_n - TSS_D
        one_minus_x = ufl.max_value(self._ONE_MINUS_X_MIN, 1 - c_h_n / excess_n)
        jmak = p * one_minus_x * (-ufl.ln(one_minus_x)) ** (1 - 1 / p)

        present = ufl.gt(c_h_n, self.hydride_threshold)
        active = ufl.And(ufl.gt(c_s, TSS_D), present)
        return ufl.conditional(active, K_G * excess * jmak, 0)
