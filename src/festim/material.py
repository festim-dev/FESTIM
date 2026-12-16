from enum import Enum

import numpy as np
import ufl
from dolfinx import fem

from festim import k_B
from festim.helpers import as_fenics_constant


class SolubilityLaw(Enum):
    SIEVERT = 10
    HENRY = 20
    NONE = 30

    @classmethod
    def from_string(cls, s: str):
        """Can be removed with Python 3.11+."""
        s = s.lower()
        if s == "sievert":
            return cls.SIEVERT
        elif s == "henry":
            return cls.HENRY
        elif s == "none":
            return cls.NONE
        else:
            raise ValueError(
                "solubility_law must be one of 'sievert', 'henry', or 'none'"
            )


class Material:
    """Material class.

    Args:
        D_0: diffusion pre-exponential factor (m2/s), as a scalar or a square
            array-like tensor in mesh coordinates. Tensor shape must match the
            mesh geometric dimension. For species-dependent properties, use a
            dictionary keyed by species objects or names, with scalar or tensor
            values. Cannot be supplied together with D.
        E_D: scalar activation energy of diffusion (eV), or a species dictionary
            with the same keys and insertion order as D_0. For a tensor D_0,
            the same Arrhenius factor scales every component.
        K_S_0: the pre-exponential factor of the
            solubility coefficient (H/m3/Pa0.5)
        E_K_S: the activation energy of the solubility
            coeficient (eV)
        name: the name of the material
        thermal_conductivity: the thermal conductivity of the material (W/m/K)
        density: the density of the material (kg/m3)
        heat_capacity: the heat capacity of the material (J/kg/K)
        solubility_law: the solubility law of the material (SIEVERT, HENRY or NONE).
            For single material problems one can use NONE. This does not work for
            multi-material problems

        D: complete diffusion coefficient (m2/s), as a fem.Function,
            fem.Constant or numeric square array-like tensor. Numeric arrays
            are converted to constants. Direct UFL expressions, arrays with
            symbolic entries and species dictionaries are not supported. No
            Arrhenius factor is applied; update the supplied coefficient yourself
            if its values change. A plain scalar constant should use D_0=value
            and E_D=0 instead. In HydrogenTransportProblem, this option supports
            only one volume subdomain.

    Attributes:
        D_0: scalar or tensor diffusion pre-exponential factor (m2/s), or a
            species dictionary of these values
        E_D: scalar diffusion activation energy (eV), or a species dictionary
        D: complete scalar or tensor diffusivity, used directly when supplied
        K_S_0: the pre-exponential factor of the
            solubility coefficient (H/m3/Pa0.5)
        E_K_S: the activation energy of the solubility
            coeficient (eV)
        name: the name of the material
        thermal_conductivity: the thermal conductivity of the material (W/m/K)
        density: the density of the material (kg/m3)
        heat_capacity: the heat capacity of the material (J/kg/K)
        solubility_law: the solubility law of the material (SIEVERT, HENRY or NONE).
            For single material problems one can use NONE. This does not work for
            multi-material problems

    Examples:
        .. testsetup:: Material

            from festim import Material

        .. testcode:: Material

            # if only one species:
            Material(D_0=1.9e-7, E_D=0.2, name="my_mat")

            # if several species:
            Material(
                D_0={"Species_1": 1.9e-7, "Species_2": 2.0e-7},
                E_D={"Species_1": 0.2, "Species_2": 0.3},
                name="my_mat"
            )

            # Anisotropic diffusion in 2D: one activation energy for both axes.
            Material(D_0=[[5e-7, 0.0], [0.0, 5e-8]], E_D=0.2)

            # A complete, temperature-independent tensor.
            Material(D=[[5e-7, 1e-8], [1e-8, 5e-8]])

    See :ref:`anisotropic_diffusion` for tensor inputs and rotation examples.
    """

    def __init__(
        self,
        D_0: float | int | np.ndarray | list | tuple | dict | None = None,
        E_D: float | int | dict | None = None,
        K_S_0: float | int | dict[float, int] | None = None,
        E_K_S: float | int | dict[float, int] | None = None,
        thermal_conductivity: float | None = None,
        density: float | None = None,
        heat_capacity: float | None = None,
        name: str | None = None,
        solubility_law: SolubilityLaw | str = SolubilityLaw.NONE,
        D: fem.Function | fem.Constant | np.ndarray | list | tuple | None = None,
    ) -> None:
        self.D_0 = D_0
        self.E_D = E_D
        self.K_S_0 = K_S_0
        self.E_K_S = E_K_S

        self.thermal_conductivity = thermal_conductivity
        self.density = density
        self.heat_capacity = heat_capacity
        self.name = name
        self.solubility_law = solubility_law
        self.D = D

        if self.D_0 is not None and self.D is not None:
            raise ValueError(
                "D_0 and D cannot be set at the same time. Please set only one of them."
            )

        # raise error if D_0 and D are both None
        if self.D_0 is None and self.D is None:
            raise ValueError("D_0 and D cannot both be None. Please set one of them.")

    @property
    def solubility_law(self):
        return self._solubility_law

    @solubility_law.setter
    def solubility_law(self, value):
        if isinstance(value, SolubilityLaw):
            self._solubility_law = value
        elif isinstance(value, str):
            self._solubility_law = SolubilityLaw.from_string(value)
        else:
            raise ValueError(f"Could not set solubility law {value=}")

    @property
    def D(self):
        return self._D

    @D.setter
    def D(self, value):
        if value is None:
            self._D = None
        elif isinstance(value, fem.Function | fem.Constant) or self._is_square_matrix(
            value
        ):
            # array-like values are held as given and turned into a tensor constant
            # in get_diffusion_coefficient, which is the first point a mesh is known
            self._D = value
        else:
            raise TypeError(
                "D must be a fem.Function, fem.Constant or a numeric "
                f"square array-like (for an anisotropic tensor), not {type(value)}"
            )

    @staticmethod
    def _is_square_matrix(value) -> bool:
        """Whether ``value`` is an array-like that could be a diffusivity tensor.

        Square and two-dimensional: a flat list is a typo, not an anisotropic
        material, and must keep raising the error it always did.
        """
        if not isinstance(value, np.ndarray | list | tuple):
            return False
        array = np.asarray(value)
        return array.ndim == 2 and array.shape[0] == array.shape[1]

    @classmethod
    def _is_tensor(cls, value) -> bool:
        if isinstance(value, np.ndarray | list | tuple):
            return cls._is_square_matrix(value)
        shape = getattr(value, "ufl_shape", None)
        return bool(shape) and len(shape) == 2

    def is_tensor_valued(self, species=None) -> bool:
        """Whether this material's diffusivity is a tensor rather than a scalar.

        Used to select the function spaces for the global diffusion coefficient.
        This checks the representation: a scalar multiple of the identity given
        as a matrix also returns True. It does not validate positive definiteness.

        Args:
            species: species object used to select a dictionary entry in D_0

        Returns:
            True when D or the selected D_0 has rank two.
        """
        if self.D is not None:
            return self._is_tensor(self.D)
        try:
            return self._is_tensor(self.get_D_0(species=species))
        except (ValueError, TypeError):
            return False

    def get_D_0(self, species=None):
        """Returns the pre-exponential factor of the diffusion coefficient.

        Args:
            species (festim.Species or str, optional): the species we want the
                pre-exponential factor of the diffusion coefficient of. Only needed if
                D_0 is a dict.

        Returns:
            Scalar or square array-like tensor: the selected diffusion prefactor.
        """

        if isinstance(self.D_0, float | int) or self._is_square_matrix(self.D_0):
            return self.D_0

        elif isinstance(self.D_0, dict):
            if species is None:
                raise ValueError("species must be provided if D_0 is a dict")

            if species in self.D_0:
                return self.D_0[species]
            elif species.name in self.D_0:
                return self.D_0[species.name]
            else:
                raise ValueError(f"{species} is not in D_0 keys")

        else:
            raise TypeError("D_0 must be either a float, int or a dict")

    def get_E_D(self, species=None):
        """Returns the activation energy of the diffusion coefficient.

        Args:
            species (festim.Species or str, optional): the species we want the
                activation energy of the diffusion coefficient of. Only needed if E_D is
                a dict.

        Returns:
            float: the activation energy of the diffusion coefficient
        """

        if isinstance(self.E_D, float | int):
            return self.E_D

        elif isinstance(self.E_D, dict):
            if species is None:
                raise ValueError("species must be provided if E_D is a dict")

            if species in self.E_D:
                return self.E_D[species]
            elif species.name in self.E_D:
                return self.E_D[species.name]
            else:
                raise ValueError(f"{species} is not in E_D keys")

        else:
            raise TypeError("E_D must be either a float, int or a dict")

    def get_K_S_0(self, species=None) -> float:
        """Returns the pre-exponential factor of the solubility coefficient.

        Args:
            species: the species we want the pre-exponential
                factor of the solubility coefficient of. Only needed if K_S_0 is a dict.

        Returns:
            the pre-exponential factor of the solubility coefficient
        """

        if isinstance(self.K_S_0, float | int):
            return self.K_S_0

        elif isinstance(self.K_S_0, dict):
            if species is None:
                raise ValueError("species must be provided if K_S_0 is a dict")

            if species in self.K_S_0:
                return self.K_S_0[species]
            elif species.name in self.K_S_0:
                return self.K_S_0[species.name]
            else:
                raise ValueError(f"{species} is not in K_S_0 keys")

        else:
            raise TypeError("K_S_0 must be either a float, int or a dict")

    def get_E_K_S(self, species=None) -> float:
        """Returns the activation energy of the solubility coefficient.

        Args:
            species: the species we want the activation
                energy of the solubility coefficient of. Only needed if E_K_S is a dict.

        Returns:
            the activation energy of the solubility coefficient
        """

        if isinstance(self.E_K_S, float | int):
            return self.E_K_S

        elif isinstance(self.E_K_S, dict):
            if species is None:
                raise ValueError("species must be provided if E_K_S is a dict")

            if species in self.E_K_S:
                return self.E_K_S[species]
            elif species.name in self.E_K_S:
                return self.E_K_S[species.name]
            else:
                raise ValueError(f"{species} is not in E_K_S keys")

        else:
            raise TypeError("E_K_S must be either a float, int or a dict")

    def get_diffusion_coefficient(self, mesh=None, temperature=None, species=None):
        """Returns D directly, or computes D_0 * exp(-E_D / (k_B * T)).

        A tensor D_0 is multiplied by one scalar Arrhenius factor;
        direction-dependent activation energies are not part of this model.
        D accepts a fem.Function, fem.Constant or numeric square array-like,
        which is converted to fem.Constant. Direct UFL expressions and symbolic
        array entries are not supported as inputs.

        Args:

            mesh (dolfinx.mesh.Mesh, optional): domain mesh; required for
                Arrhenius coefficients and array-like D
            temperature: temperature in K, as a FEniCS coefficient or UFL
                expression; required when using D_0 and E_D
            species (festim.Species, optional): the species we want the diffusion
                coefficient of. Only needed if D_0 and E_D are dicts.

        Returns:
            Scalar or tensor UFL expression, fem.Constant or fem.Function:
            the diffusion coefficient in m2/s.
        """
        # TODO use get_D_0 and get_E_D to refactore this method, something like:
        # D_0 = self.get_D_0(species=species)
        # E_D = self.get_E_D(species=species)

        # D_0 = as_fenics_constant(D_0, mesh)
        # E_D = as_fenics_constant(E_D, mesh)

        # return D_0 * ufl.exp(-E_D / k_B / temperature)

        if self.D is not None:
            if isinstance(self.D, np.ndarray | list | tuple):
                return as_fenics_constant(self.D, mesh)
            return self.D

        if (
            isinstance(self.D_0, float | int) or self._is_square_matrix(self.D_0)
        ) and isinstance(self.E_D, float | int):
            # an array-like D_0 becomes a tensor constant, so the returned
            # coefficient multiplies grad(u) as a matrix and the material is
            # anisotropic. E_D stays a scalar: one activation energy shared by
            # every direction.
            D_0 = as_fenics_constant(self.D_0, mesh)
            E_D = as_fenics_constant(self.E_D, mesh)

            return D_0 * ufl.exp(-E_D / k_B / temperature)

        elif isinstance(self.D_0, dict) and isinstance(self.E_D, dict):
            # check D_0 and E_D have the same keys
            # this check should go in a setter
            if list(self.D_0.keys()) != list(self.E_D.keys()):
                raise ValueError("D_0 and E_D have different keys")

            if species is None:
                raise ValueError("species must be provided if D_0 and E_D are dicts")

            if species in self.D_0:
                D_0 = as_fenics_constant(self.D_0[species], mesh)
            elif species.name in self.D_0:
                D_0 = as_fenics_constant(self.D_0[species.name], mesh)
            else:
                raise ValueError(f"{species} is not in D_0 keys")

            if species in self.E_D:
                E_D = as_fenics_constant(self.E_D[species], mesh)
            elif species.name in self.E_D:
                E_D = as_fenics_constant(self.E_D[species.name], mesh)

            return D_0 * ufl.exp(-E_D / k_B / temperature)

        else:
            raise ValueError("D_0 and E_D must be either floats or dicts")

    def get_solubility_coefficient(self, mesh, temperature, species=None):
        """Defines the solubility coefficient.

        Args:

            mesh (dolfinx.mesh.Mesh): the domain mesh
            temperature (dolfinx.fem.Constant): the temperature
            species (festim.Species, optional): the species we want the solubility
                coefficient of. Only needed if K_S_0 and E_K_S are dicts.

        Returns:
            ufl.algebra.Product: the solubility coefficient
        """
        # TODO use get_K_S0 and get_E_K_S to refactore this method, something like:
        # K_S_0 = self.get_K_S_0(species=species)
        # E_K_S = self.get_E_K_S(species=species)

        # K_S_0 = as_fenics_constant(K_S_0, mesh)
        # E_K_S = as_fenics_constant(E_K_S, mesh)

        # return K_S_0 * ufl.exp(-E_K_S / k_B / temperature)

        if isinstance(self.K_S_0, float | int) and isinstance(self.E_K_S, float | int):
            K_S_0 = as_fenics_constant(self.K_S_0, mesh)
            E_K_S = as_fenics_constant(self.E_K_S, mesh)

            return K_S_0 * ufl.exp(-E_K_S / k_B / temperature)

        elif isinstance(self.K_S_0, dict) and isinstance(self.E_K_S, dict):
            # check D_0 and E_D have the same keys
            # this check should go in a setter
            if list(self.K_S_0.keys()) != list(self.E_K_S.keys()):
                raise ValueError("K_S_0 and E_K_S have different keys")

            if species is None:
                raise ValueError(
                    "species must be provided if K_S_0 and E_K_S are dicts"
                )

            if species in self.K_S_0:
                K_S_0 = as_fenics_constant(self.K_S_0[species], mesh)
            elif species.name in self.K_S_0:
                K_S_0 = as_fenics_constant(self.K_S_0[species.name], mesh)
            else:
                raise ValueError(f"{species} is not in K_S_0 keys")

            if species in self.E_K_S:
                E_K_S = as_fenics_constant(self.E_K_S[species], mesh)
            elif species.name in self.E_K_S:
                E_K_S = as_fenics_constant(self.E_K_S[species.name], mesh)

            return K_S_0 * ufl.exp(-E_K_S / k_B / temperature)

        else:
            raise ValueError("K_S_0 and E_K_S must be either floats or dicts")


class PorousMaterial(Material):
    """Material with porosity- and tortuosity-corrected diffusivity.

    The transported species is assumed to occupy only the void space
    of the porous material. Porosity reduces the volume available for
    diffusion, while tortuosity accounts for the increased resistance
    due to longer and more complex diffusion paths.

    The effective diffusion coefficient is

        D_eff = (porosity / tortuosity) * D

    where D is the diffusivity of the species in the pore fluid,
    porosity is the void-volume fraction, and tortuosity is the
    dimensionless factor accounting for the diffusion path geometry.

    All other material properties are inherited and unchanged.

    For transient simulations, the accumulation term is also scaled
    by porosity to account for the fraction of the total volume
    occupied by the transported species.

    If advection is included, the supplied velocity must be the
    superficial (Darcy) velocity, not the average pore velocity.
    The superficial velocity is the average pore velocity multiplied
    by porosity. FESTIM does not apply this conversion automatically.

    Args:
        porosity (float): Void-volume fraction, 0 < porosity <= 1.
        tortuosity (float): Tortuosity factor, tortuosity >= 1.
        D_0: Pre-exponential factor of the diffusion coefficient (m2/s).
        E_D: Activation energy of the diffusion coefficient (eV).
        K_S_0: Pre-exponential factor of the solubility coefficient.
        E_K_S: Activation energy of the solubility coefficient (eV).
        name: Name of the material.
        thermal_conductivity: Thermal conductivity (W/m/K).
        density: Density of the material (kg/m3).
        heat_capacity: Specific heat capacity (J/kg/K).
        solubility_law: Solubility law (SIEVERT, HENRY or NONE).
        D: Spatially varying diffusion coefficient (m2/s).

    Attributes:
        porosity (float): Void-volume fraction.
        tortuosity (float): Tortuosity factor.
        D_0: Pre-exponential factor of the diffusion coefficient (m2/s).
        E_D: Activation energy of the diffusion coefficient (eV).
        K_S_0: Pre-exponential factor of the solubility coefficient.
        E_K_S: Activation energy of the solubility coefficient (eV).
        name: Name of the material.
        thermal_conductivity: Thermal conductivity (W/m/K).
        density: Density of the material (kg/m3).
        heat_capacity: Specific heat capacity (J/kg/K).
        solubility_law: Solubility law (SIEVERT, HENRY or NONE).
        D: Spatially varying diffusion coefficient (m2/s).

    Examples:
        .. testsetup:: PorousMaterial

            from festim import PorousMaterial

        .. testcode:: PorousMaterial

            # Single species
            porous_mat = PorousMaterial(
                D_0=1.9e-7,
                E_D=0.2,
                name="my_mat",
                porosity=0.36,
                tortuosity=2.78,
            )

            # Multiple species
            porous_mat = PorousMaterial(
                D_0={"Species_1": 1.9e-7, "Species_2": 2.0e-7},
                E_D={"Species_1": 0.2, "Species_2": 0.3},
                name="my_mat",
                porosity=0.36,
                tortuosity=2.78,
            )
    """

    def __init__(self, porosity: int | float, tortuosity: int | float, **kwargs):
        super().__init__(**kwargs)
        self.porosity = porosity
        self.tortuosity = tortuosity

    @property
    def porosity(self):
        return self._porosity

    @porosity.setter
    def porosity(self, value):
        if not isinstance(value, int | float):
            raise TypeError("porosity must be an int or float")
        if not 0 < value <= 1:
            raise ValueError("porosity must satisfy 0 < porosity <= 1")
        self._porosity = value

    @property
    def tortuosity(self):
        return self._tortuosity

    @tortuosity.setter
    def tortuosity(self, value):
        if not isinstance(value, int | float):
            raise TypeError("tortuosity must be an int or float")
        if not value >= 1:
            raise ValueError("tortuosity must be greater than or equal to 1")
        self._tortuosity = value

    def get_D_0(self, species=None):
        """Return the effective pre-exponential diffusion factor corrected for porosity
        and tortuosity."""
        value = super().get_D_0(species=species)
        if isinstance(value, (list, tuple)):
            value = np.asarray(value, dtype=float)
        return value * self.porosity / self.tortuosity

    def get_diffusion_coefficient(self, mesh=None, temperature=None, species=None):
        """Return the effective diffusion coefficient corrected for porosity
        and tortuosity."""
        D = super().get_diffusion_coefficient(
            mesh=mesh, temperature=temperature, species=species
        )
        return D * self.porosity / self.tortuosity
