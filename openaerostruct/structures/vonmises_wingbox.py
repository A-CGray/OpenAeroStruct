import numpy as np

import openmdao.api as om

from openaerostruct.structures.wingbox_strains import (
    SECTION_INPUT_NAMES,
    compute_critical_point_strains,
    declare_wingbox_stress_partials,
    set_wingbox_stress_partials,
)


class VonMisesWingbox(om.ExplicitComponent):
    """Compute the von Mises stresses for each element.
    See Chauhan et al. (https://doi.org/10.1007/978-3-319-97773-7_38) for more.

    Parameters
    ----------
    nodes[ny, 3] : numpy array
        Flattened array with coordinates for each FEM node.
    disp[ny, 6] : numpy array
        Displacements of each FEM node.
    Qz[ny-1] : numpy array
        First moment of area above the neutral axis parallel to the local
        z-axis (for each wingbox segment).
    J[ny-1] : numpy array
        Torsion constants for each wingbox segment.
    A_enc[ny-1] : numpy array
        Cross-sectional enclosed area (measured using the material midlines) of
        each wingbox segment.
    spar_thickness[ny-1] : numpy array
        Material thicknesses of the front and rear spars for each wingbox segment.
    htop[ny-1] : numpy array
        Distance to the point on the top skin that is the farthest away from
        the local-z neutral axis (for each wingbox segment).
    hbottom[ny-1] : numpy array
        Distance to the point on the bottom skin that is the farthest away from
        the local-z neutral axis (for each wingbox segment).
    hfront[ny-1] : numpy array
        Distance to the point on the front spar that is the farthest away from
        the local-y neutral axis (for each wingbox segment).
    hrear[ny-1] : numpy array
        Distance to the point on the rear spar that is the farthest away
        from the local-y neutral axis (for each wingbox segment).

    Returns
    -------
    vonmises[ny-1, 4] : numpy array
        von Mises stresses for 4 stress combinations for each FEM element.

    """

    def initialize(self):
        self.options.declare("surface", types=dict)

    def setup(self):
        self.surface = surface = self.options["surface"]

        self.ny = surface["mesh"].shape[1]

        self.add_input("nodes", val=np.zeros((self.ny, 3)), units="m")
        self.add_input("disp", val=np.zeros((self.ny, 6)), units="m")
        self.add_input("Qz", val=np.zeros((self.ny - 1)), units="m**3")
        self.add_input("J", val=np.zeros((self.ny - 1)), units="m**4")
        self.add_input("A_enc", val=np.zeros((self.ny - 1)), units="m**2")
        self.add_input("spar_thickness", val=np.zeros((self.ny - 1)), units="m")
        self.add_input("htop", val=np.zeros((self.ny - 1)), units="m")
        self.add_input("hbottom", val=np.zeros((self.ny - 1)), units="m")
        self.add_input("hfront", val=np.zeros((self.ny - 1)), units="m")
        self.add_input("hrear", val=np.zeros((self.ny - 1)), units="m")

        self.add_output("vonmises", val=np.zeros((self.ny - 1, 4)), units="N/m**2")

        self.E = surface["E"]
        self.G = surface["G"]

        # The von Mises stresses at the critical points on the upper skin and rear spar (0 and 3) are divided by the
        # strength factor for the upper skin
        tssf = surface["strength_factor_for_upper_skin"]
        self.strength_factors = np.array([tssf, 1.0, 1.0, tssf])

        declare_wingbox_stress_partials(self, "vonmises", self.ny - 1, outputs_per_point=1)

    def _compute_stresses(self, inputs, do_partials):
        """
        Compute the axial and shear stresses at the 4 critical points of each element, shape (ny - 1, 4) each.
        """
        section = {name: inputs[name] for name in SECTION_INPUT_NAMES}
        strains, dstrains_dgeom, dstrains_dsection = compute_critical_point_strains(
            inputs["nodes"], inputs["disp"], section, self.E, self.G, do_partials
        )
        axial_stress = self.E * strains[:, :, 0]
        shear_stress = self.G * strains[:, :, 1]
        return axial_stress, shear_stress, dstrains_dgeom, dstrains_dsection

    def compute(self, inputs, outputs):
        axial_stress, shear_stress, _, _ = self._compute_stresses(inputs, do_partials=False)
        outputs["vonmises"] = np.sqrt(axial_stress**2 + 3 * shear_stress**2) / self.strength_factors

    def compute_partials(self, inputs, partials):
        axial_stress, shear_stress, dstrains_dgeom, dstrains_dsection = self._compute_stresses(inputs, do_partials=True)
        vonmises = np.sqrt(axial_stress**2 + 3 * shear_stress**2)

        # d(sqrt(s^2 + 3 t^2) / f) = (s ds + 3 t dt) / (f sqrt(s^2 + 3 t^2)), which is not differentiable at zero stress,
        # where a zero derivative is used
        denom = self.strength_factors * vonmises
        is_nonzero = denom != 0.0
        safe_denom = np.where(is_nonzero, denom, 1.0)
        doutputs_dstrains = np.empty(vonmises.shape + (1, 2))
        doutputs_dstrains[:, :, 0, 0] = np.where(is_nonzero, self.E * axial_stress / safe_denom, 0.0)
        doutputs_dstrains[:, :, 0, 1] = np.where(is_nonzero, 3 * self.G * shear_stress / safe_denom, 0.0)

        set_wingbox_stress_partials(partials, "vonmises", doutputs_dstrains, dstrains_dgeom, dstrains_dsection)
