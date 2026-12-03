import ufl
from dolfinx import fem
from scifem import assemble_scalar

from festim.exports.surface_quantity import SurfaceQuantity
from festim.helpers import restrict


class AverageSurface(SurfaceQuantity):
    """Computes the average value of a field on a given surface.

    Args:
        field (festim.Species): species for which the average surface is computed
        surface (festim.SurfaceSubdomain): surface subdomain
        filename (str, optional): name of the file to which the average surface is
            exported

    Attributes:
        see `festim.SurfaceQuantity`
    """

    @property
    def title(self):
        return f"Average {self.field.name} surface {self.surface.id}"

    def compute(
        self,
        u: fem.Function | ufl.indexed.Indexed,
        ds: ufl.Measure,
        entity_maps=None,
        restriction: str | None = None,
        subdomain_id: int | None = None,
    ):
        """Computes the average value of the field on the defined surface subdomain, and
        appends it to the data list.

        Args:
            u: field for which the average value is computed
            ds: surface measure of the model
            entity_maps: entity maps relating parent mesh and submesh
            restriction: which side of an interior facet to read the field on, when
                ``ds`` is an interior facet measure
            subdomain_id: the id to index ``ds`` with, when it is not the surface's own.
                One side of a manifold adjacent to more than two volume subdomains is
                integrated under an id of its own
        """
        if subdomain_id is None:
            subdomain_id = self.surface.id

        dependencies = (
            ds,
            entity_maps,
            restriction,
            subdomain_id,
            self.coordinate_system,
        )

        def build(integrand):
            def _build():
                weight = self.coordinate_system.integration_weight(ds.ufl_domain())
                return fem.form(
                    restrict(integrand(weight), restriction) * ds(subdomain_id),
                    entity_maps=entity_maps,
                )

            return _build

        total = self.compiled_form(
            "total", build(lambda weight: weight * u), u, *dependencies
        )
        area = self.compiled_form("area", build(lambda weight: weight), *dependencies)
        self.value = assemble_scalar(total) / assemble_scalar(area)
        self.data.append(self.value)
