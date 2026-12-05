import numpy as np

import openmdao.api as om

from openaerostruct.structures.utils import compute_lamina_transformation_matrix
from openaerostruct.structures.wingbox_strains import (
    SECTION_INPUT_NAMES,
    compute_critical_point_strains,
    declare_wingbox_stress_partials,
    set_wingbox_stress_partials,
)


class TsaiWuWingbox(om.ExplicitComponent):
    """Compute the Tsai-Wu failure criteria for each element, and return an array of the Strength Ratios (SR) for each ply at each element (4).
    The Tsai-Wu failure criterion is a quadratic expression that is used to predict the failure of composite materials.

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
    tsaiwu_sr[ny-1, 16] : numpy array
        Tsai-Wu Strength Ratios for each FEM element (4 critical elements * number of plies).

    """

    def initialize(self):
        self.options.declare("surface", types=dict)

    def setup(self):
        self.surface = surface = self.options["surface"]
        self.ply_angles = surface["ply_angles"]
        self.num_plies = len(self.ply_angles)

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
        self.add_output("tsaiwu_sr", val=np.zeros((self.ny - 1, self.num_plies * 4)))

        self.E = surface["E"]
        self.G = surface["G"]

        self.E1 = surface["E1"]
        self.E2 = surface["E2"]
        self.G12 = surface["G12"]
        self.nu12 = surface["nu12"]
        self.nu21 = self.nu12 * self.E2 / self.E1

        self.sigma_c1 = surface["sigma_c1"]
        self.sigma_t1 = surface["sigma_t1"]
        self.sigma_c2 = surface["sigma_c2"]
        self.sigma_t2 = surface["sigma_t2"]
        self.sigma_12max = surface["sigma_12max"]

        # sanity check: all strength values should be positive
        if self.sigma_c1 <= 0:
            raise ValueError("Composite material strength: sigma_c1 must be positive")
        if self.sigma_c2 <= 0:
            raise ValueError("Composite material strength: sigma_c2 must be positive")
        if self.sigma_12max <= 0:
            raise ValueError("Composite material strength: sigma_12max must be positive")

        # Define ply stiffness matrix, used to compute ply stress from strain
        Q = np.zeros((3, 3))
        Q[0, 0] = self.E1 / (1 - self.nu12 * self.nu21)
        Q[0, 1] = self.nu12 * self.E2 / (1 - self.nu12 * self.nu21)
        Q[1, 0] = Q[0, 1]
        Q[1, 1] = self.E2 / (1 - self.nu12 * self.nu21)
        Q[2, 2] = self.G12

        # Linear map from the laminate strains [epsilon_x, epsilon_y, gamma_xy] to the stresses in each ply's frame. We
        # need to use the inverse transpose of the transformation matrix to convert strains because we are using the
        # engineering shear strain (gamma_xy = 2*epsilon_xy). The laminate strain epsilon_y is always zero, so only the
        # columns for epsilon_x and gamma_xy are kept, giving shape (num_plies, 3, 2).
        strain_to_ply_stress = np.array(
            [Q @ np.linalg.inv(compute_lamina_transformation_matrix(-angle)).T for angle in self.ply_angles]
        )
        self.strain_to_ply_stress = strain_to_ply_stress[:, :, [0, 2]]

        # Coefficients of the Tsai-Wu criterion
        self.F1 = 1 / self.sigma_t1 - 1 / self.sigma_c1
        self.F11 = 1 / (self.sigma_t1 * self.sigma_c1)
        self.F2 = 1 / self.sigma_t2 - 1 / self.sigma_c2
        self.F22 = 1 / (self.sigma_t2 * self.sigma_c2)
        self.F66 = 1 / (self.sigma_12max**2)

        declare_wingbox_stress_partials(self, "tsaiwu_sr", self.ny - 1, outputs_per_point=self.num_plies)

    def _compute_ply_stresses(self, inputs, do_partials):
        """
        Compute the stresses in each ply's frame at the 4 critical points of each element, shape
        (ny - 1, 4, num_plies, 3).
        """
        section = {name: inputs[name] for name in SECTION_INPUT_NAMES}
        strains, dstrains_dgeom, dstrains_dsection = compute_critical_point_strains(
            inputs["nodes"], inputs["disp"], section, self.E, self.G, do_partials
        )
        ply_stresses = np.einsum("pij,nkj->nkpi", self.strain_to_ply_stress, strains)
        return ply_stresses, dstrains_dgeom, dstrains_dsection

    def _compute_tsaiwu_terms(self, ply_stresses):
        """
        Compute the linear and quadratic terms of the Tsai-Wu criterion, a and b, so that the strength ratio is the
        positive root of b * SR^2 + a * SR = 1, which is SR = 0.5 * (a + sqrt(a^2 + 4 b)) in its reciprocal form.
        """
        sigma_1 = ply_stresses[..., 0]
        sigma_2 = ply_stresses[..., 1]
        sigma_12 = ply_stresses[..., 2]
        a = self.F1 * sigma_1 + self.F2 * sigma_2
        b = self.F11 * sigma_1**2 + self.F22 * sigma_2**2 + self.F66 * sigma_12**2
        return a, b

    def compute(self, inputs, outputs):
        ply_stresses, _, _ = self._compute_ply_stresses(inputs, do_partials=False)
        a, b = self._compute_tsaiwu_terms(ply_stresses)
        strength_ratios = 0.5 * (a + np.sqrt(a**2 + 4 * b))
        outputs["tsaiwu_sr"] = strength_ratios.reshape(self.ny - 1, 4 * self.num_plies)

    def compute_partials(self, inputs, partials):
        ply_stresses, dstrains_dgeom, dstrains_dsection = self._compute_ply_stresses(inputs, do_partials=True)
        a, b = self._compute_tsaiwu_terms(ply_stresses)
        root = np.sqrt(a**2 + 4 * b)

        # dSR = 0.5 * (da + (a da + 2 db) / root). The root is only zero when all of the ply stresses are zero, where
        # the strength ratio is not differentiable and the second term is dropped.
        sigma_1 = ply_stresses[..., 0]
        sigma_2 = ply_stresses[..., 1]
        sigma_12 = ply_stresses[..., 2]
        da_dstress = np.stack([self.F1 * np.ones_like(a), self.F2 * np.ones_like(a), np.zeros_like(a)], axis=-1)
        db_dstress = np.stack([2 * self.F11 * sigma_1, 2 * self.F22 * sigma_2, 2 * self.F66 * sigma_12], axis=-1)
        is_nonzero = root != 0.0
        inv_root = np.where(is_nonzero, 1.0 / np.where(is_nonzero, root, 1.0), 0.0)[..., np.newaxis]
        dsr_dstress = 0.5 * (da_dstress + (a[..., np.newaxis] * da_dstress + 2 * db_dstress) * inv_root)

        doutputs_dstrains = np.einsum("nkpi,pic->nkpc", dsr_dstress, self.strain_to_ply_stress)
        set_wingbox_stress_partials(partials, "tsaiwu_sr", doutputs_dstrains, dstrains_dgeom, dstrains_dsection)
