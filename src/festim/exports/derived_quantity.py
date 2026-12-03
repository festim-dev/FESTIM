import csv
from abc import ABC, abstractmethod
from collections.abc import Callable

import ufl
from dolfinx import fem


def _dependency_key(dependency):
    """Key comparing a form dependency by identity, except values (measures, ints,
    strings, None), which are compared by equality, and lists or tuples, compared
    element by element."""
    if isinstance(dependency, list | tuple):
        return tuple(_dependency_key(d) for d in dependency)
    if dependency is None or isinstance(dependency, ufl.Measure | int | float | str):
        return dependency
    return id(dependency)


class DerivedQuantity(ABC):
    """Base class for all derived quantities.

    Attributes:
        filename: name of the file to which the quantity is exported
        t: list of time values
        data: list of values of the quantity
    """

    filename: str | None
    t: list[float]
    data: list[float]

    def __init__(self, filename: str | None = None) -> None:
        self.filename = filename
        self.t = []
        self.data = []
        self._first_time_export = True

    @property
    @abstractmethod
    def title(self):
        pass

    @abstractmethod
    def compute(self, *args, **kwargs):
        pass

    def compiled_form(
        self, name: str, build: Callable[[], fem.Form], *dependencies
    ) -> fem.Form:
        """The compiled form ``name``, built with ``build`` only when it is first
        needed or when one of its ``dependencies`` changed.

        Compiling a form costs far more than assembling it, and a derived quantity is
        computed at every exported time step with the same objects (the solution,
        the measure, the diffusion coefficient...), whose values are updated in
        place, like the coefficients of the variational formulation. Dependencies
        are compared by identity, except measures, numbers and strings, compared by
        value. They are kept alive with the form, so that their identities cannot
        be reused by other objects.

        Args:
            name: name of the form, for quantities that assemble several forms
            build: function returning the compiled form
            dependencies: every object the form is built from

        Returns:
            the compiled form
        """
        if not hasattr(self, "_compiled_forms"):
            self._compiled_forms = {}
        key = _dependency_key(dependencies)
        cached = self._compiled_forms.get(name)
        if cached is None or cached[0] != key:
            self._compiled_forms[name] = (key, dependencies, build())
        return self._compiled_forms[name][2]

    @property
    def filename(self):
        return self._filename

    @filename.setter
    def filename(self, value):
        if value is None:
            self._filename = None
        elif not isinstance(value, str):
            raise TypeError("filename must be of type str")
        elif not value.endswith(".csv") and not value.endswith(".txt"):
            raise ValueError("filename must end with .csv or .txt")
        self._filename = value

    def write(self, t):
        """If the filename doesnt exist yet, create it and write the header, then append
        the time and value to the file."""

        if self.filename is not None:
            if self._first_time_export:
                header = ["t(s)", f"{self.title}"]
                with open(self.filename, mode="w+", newline="") as file:
                    writer = csv.writer(file)
                    writer.writerow(header)
                self._first_time_export = False
            with open(self.filename, mode="a", newline="") as file:
                writer = csv.writer(file)
                writer.writerow([t, self.value])
