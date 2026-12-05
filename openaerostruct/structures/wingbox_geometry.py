import numpy as np

import openmdao.api as om


class WingboxGeometry(om.ExplicitComponent):
    """
    Compute effective chord lengths and twists normal to the wingbox elements.

    Parameters
    ----------
    mesh[nx, ny, 3] : numpy array
        VLM mesh

    Returns
    -------
    streamwise_chords[ny-1] : numpy array
        Average streamwise chord lengths for each streamwise VLM panel.
    fem_chords[ny-1] : numpy array
        Effective chord lengths normal to the FEM elements.
    fem_twists[ny-1] : numpy array
        Twist angles in planes normal to the FEM elements.
    """

    def initialize(self):
        self.options.declare("surface", types=dict)

    def setup(self):
        self.surface = self.options["surface"]
        mesh = self.surface["mesh"]
        nx, ny = mesh.shape[0], mesh.shape[1]

        self.add_input("mesh", val=np.zeros((nx, ny, 3)), units="m")

        self.add_output("streamwise_chords", val=np.ones((ny - 1)), units="m")
        self.add_output("fem_chords", val=np.ones((ny - 1)), units="m")
        self.add_output("fem_twists", val=np.ones((ny - 1)), units="deg")

        # Gets the shear center by looking at the four corners.
        # Assumes same spar thickness for front and rear spar.
        surface = self.surface
        self.shear_center_chord_fraction = np.real(
            (
                surface["data_x_upper"][0] * (surface["data_y_upper"][0] - surface["data_y_lower"][0])
                + surface["data_x_upper"][-1] * (surface["data_y_upper"][-1] - surface["data_y_lower"][-1])
            )
            / (
                (surface["data_y_upper"][0] - surface["data_y_lower"][0])
                + (surface["data_y_upper"][-1] - surface["data_y_lower"][-1])
            )
        )

        # Each element's outputs only depend on the leading and trailing edge points of its two spanwise stations.
        # The columns of each row are ordered as [LE_i, LE_i+1, TE_i, TE_i+1], each with xyz components.
        mesh_indices = np.arange(nx * ny * 3).reshape((nx, ny, 3))
        cols = np.stack(
            [mesh_indices[0, :-1], mesh_indices[0, 1:], mesh_indices[-1, :-1], mesh_indices[-1, 1:]], axis=1
        ).flatten()
        rows = np.repeat(np.arange(ny - 1), 12)
        for of_name in ["streamwise_chords", "fem_chords", "fem_twists"]:
            self.declare_partials(of_name, "mesh", rows=rows, cols=cols)

    def _compute_geometry(self, mesh):
        """
        Compute the intermediate geometric quantities used for both the outputs and their derivatives.
        """
        w = self.shear_center_chord_fraction
        chord_vectors = mesh[-1, :, :] - mesh[0, :, :]
        chords = np.sqrt(np.sum(chord_vectors**2, axis=1))

        # The FEM nodes are at the shear center, so this is the vector along each element
        nodes = (1 - w) * mesh[0, :, :] + w * mesh[-1, :, :]
        elem_vectors = nodes[1:] - nodes[:-1]
        elem_lengths = np.sqrt(np.sum(elem_vectors**2, axis=1))
        # Length of the element vectors without their x component
        elem_yz_lengths = np.sqrt(elem_vectors[:, 1] ** 2 + elem_vectors[:, 2] ** 2)

        # Twist angle of each chord vector about the y axis, which is arccos(h / |v|) = arctan(|v_z| / h) where h is
        # the length of the chord vector projected onto the xy plane. The arctan form is better conditioned for small
        # angles. sqrt(v_z^2) is used instead of abs(v_z) so the computation is complex-step safe.
        horizontal_chords = np.sqrt(chord_vectors[:, 0] ** 2 + chord_vectors[:, 1] ** 2)
        twists = np.arctan(np.sqrt(chord_vectors[:, 2] ** 2) / horizontal_chords)

        return {
            "chord_vectors": chord_vectors,
            "chords": chords,
            "elem_vectors": elem_vectors,
            "elem_lengths": elem_lengths,
            "elem_yz_lengths": elem_yz_lengths,
            "horizontal_chords": horizontal_chords,
            "twists": twists,
        }

    def compute(self, inputs, outputs):
        geom = self._compute_geometry(inputs["mesh"])

        # Chord lengths for the panel strips at the panel midpoint
        chords = geom["chords"]
        streamwise_chords = 0.5 * chords[:-1] + 0.5 * chords[1:]
        outputs["streamwise_chords"] = streamwise_chords

        # This is used to get chord length normal to FEM element. To be clear, this is the 3D sweep angle measure:
        # the projection to the wing orthogonal to the FEM direction.
        cos_sweep = geom["elem_yz_lengths"] / geom["elem_lengths"]
        outputs["fem_chords"] = streamwise_chords * cos_sweep

        # Approximate twist angle for the section normal to the FEM element (streamwise_chords / fem_chords is
        # 1 / cos_sweep)
        twists = geom["twists"]
        outputs["fem_twists"] = 0.5 * (twists[:-1] + twists[1:]) / cos_sweep

    def compute_partials(self, inputs, partials):
        w = self.shear_center_chord_fraction
        geom = self._compute_geometry(inputs["mesh"])
        chord_vectors = geom["chord_vectors"]
        chords = geom["chords"]
        elem_vectors = geom["elem_vectors"]
        elem_lengths = geom["elem_lengths"][:, np.newaxis]
        elem_yz_lengths = geom["elem_yz_lengths"][:, np.newaxis]
        horizontal_chords = geom["horizontal_chords"]
        twists = geom["twists"]

        streamwise_chords = (0.5 * chords[:-1] + 0.5 * chords[1:])[:, np.newaxis]
        cos_sweep = elem_yz_lengths / elem_lengths
        mean_twists = (0.5 * (twists[:-1] + twists[1:]))[:, np.newaxis]

        # The chord vector at station j is TE_j - LE_j, and the element vector is
        # (1 - w) * (LE_i+1 - LE_i) + w * (TE_i+1 - TE_i). These map derivatives with respect to the chord vectors
        # (at stations i and i+1) and the element vectors onto the [LE_i, LE_i+1, TE_i, TE_i+1] columns.
        def map_chord_derivs(d_dvec_0, d_dvec_1):
            return np.stack([-d_dvec_0, -d_dvec_1, d_dvec_0, d_dvec_1], axis=1)

        def map_elem_derivs(d_delem):
            return np.stack([-(1 - w) * d_delem, (1 - w) * d_delem, -w * d_delem, w * d_delem], axis=1)

        # Streamwise chords
        dchord_dvec = chord_vectors / chords[:, np.newaxis]
        dstreamwise_dmesh = map_chord_derivs(0.5 * dchord_dvec[:-1], 0.5 * dchord_dvec[1:])
        partials["streamwise_chords", "mesh"] = dstreamwise_dmesh.flatten()

        # cos_sweep = |e_yz| / |e|
        elem_yz_vectors = elem_vectors.copy()
        elem_yz_vectors[:, 0] = 0.0
        dcos_sweep_delem = elem_yz_vectors / (elem_yz_lengths * elem_lengths) - (
            elem_yz_lengths * elem_vectors / elem_lengths**3
        )
        dcos_sweep_dmesh = map_elem_derivs(dcos_sweep_delem)

        # fem_chords = streamwise_chords * cos_sweep
        dfem_chords_dmesh = cos_sweep[:, :, np.newaxis] * dstreamwise_dmesh
        dfem_chords_dmesh += streamwise_chords[:, :, np.newaxis] * dcos_sweep_dmesh
        partials["fem_chords", "mesh"] = dfem_chords_dmesh.flatten()

        # twist = |phi| with phi = atan2(v_z, h), so dtwist = sign(v_z) * dphi. At exactly zero twist the function
        # has a kink, and sign(0) = 0 gives the symmetric subgradient.
        vz = chord_vectors[:, 2]
        denom = horizontal_chords**2 + vz**2
        dtwist_dvec = np.zeros_like(chord_vectors)
        dtwist_dvec[:, :2] = (
            -np.abs(vz)[:, np.newaxis] * chord_vectors[:, :2] / (horizontal_chords * denom)[:, np.newaxis]
        )
        dtwist_dvec[:, 2] = np.sign(vz) * horizontal_chords / denom
        dmean_twists_dmesh = map_chord_derivs(0.5 * dtwist_dvec[:-1], 0.5 * dtwist_dvec[1:])

        # fem_twists = mean_twists / cos_sweep
        dfem_twists_dmesh = dmean_twists_dmesh / cos_sweep[:, :, np.newaxis]
        dfem_twists_dmesh -= (mean_twists / cos_sweep**2)[:, :, np.newaxis] * dcos_sweep_dmesh
        partials["fem_twists", "mesh"] = dfem_twists_dmesh.flatten()
