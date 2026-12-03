import csv
from abc import ABC, abstractmethod

import ufl
from dolfinx import fem
from scifem import assemble_scalar

# how many compiled forms a derived quantity keeps (one or two are used per step)
_MAX_COMPILED_FORMS = 8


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
        self._compiled_forms = {}

    @property
    @abstractmethod
    def title(self):
        pass

    @abstractmethod
    def compute(self, *args, **kwargs):
        pass

    def assemble(self, ufl_form: ufl.Form, entity_maps=None) -> float:
        """Assembles ``ufl_form``, compiling it only the first time it is seen.

        A derived quantity builds the same UFL form at every time step, from the same
        solution, measure and coefficients, whose values are updated in place.
        Compiling it (``fem.form``) costs far more than building and assembling it, so
        compiled forms are kept. They are found by the UFL form itself: two UFL forms
        are equal when they are made of the same functions, constants and measures,
        so a form is compiled again as soon as one of these is replaced.

        Args:
            ufl_form: the form to assemble
            entity_maps: entity maps relating parent mesh and submesh

        Returns:
            the assembled value
        """
        key = (ufl_form, tuple(id(entity_map) for entity_map in entity_maps or []))
        if key not in self._compiled_forms:
            if len(self._compiled_forms) == _MAX_COMPILED_FORMS:
                # forget the oldest one, in case a form changes at every step
                del self._compiled_forms[next(iter(self._compiled_forms))]
            compiled = fem.form(ufl_form, entity_maps=entity_maps)
            # entity_maps is kept so that the ids in the key are not reused
            self._compiled_forms[key] = (compiled, entity_maps)
        return assemble_scalar(self._compiled_forms[key][0])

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
