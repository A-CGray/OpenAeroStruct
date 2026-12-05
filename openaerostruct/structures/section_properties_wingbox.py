import numpy as np

import openmdao.api as om

INPUT_NAMES = ["streamwise_chords", "fem_chords", "fem_twists", "spar_thickness", "skin_thickness", "t_over_c"]
OUTPUT_NAMES = ["A", "A_enc", "A_int", "Iy", "Qz", "Iz", "J", "htop", "hbottom", "hfront", "hrear"]

# Output/input pairs that are structurally independent: the areas and torsion constant are computed before the wingbox
# is rotated, so they do not depend on the twist, and the horizontal centroid that hfront and hrear are measured from
# only depends on the spars.
INDEPENDENT_PAIRS = {
    ("A_enc", "fem_twists"),
    ("A_int", "fem_twists"),
    ("J", "fem_twists"),
    ("hfront", "skin_thickness"),
    ("hrear", "skin_thickness"),
}

# Indices of the parameters that the derivatives are computed with respect to internally, see
# SectionPropertiesWingbox._compute_section_properties
CHORD = 0
Y_SCALE = 1
THETA = 2
SPAR_THICKNESS = 3
SKIN_THICKNESS = 4
NUM_PARAMS = 5

# Aggregation parameter of the KS function used for the distances to the extreme fibres, see Martins and Poon 2005
KS_RHO = 500.0


class SectionPropertiesWingbox(om.ExplicitComponent):
    """
    Compute geometric cross-section properties for the wingbox elements.
    See Chauhan et al. (https://doi.org/10.1007/978-3-319-97773-7_38) for more.

    Parameters
    ----------
    streamwise_chords[ny-1] : numpy array
        Average streamwise chord lengths for each streamwise VLM panel.
    fem_chords[ny-1] : numpy array
        Effective chord lengths normal to the FEM elements.
    fem_twists[ny-1] : numpy array
        Twist angles in planes normal to the FEM elements.
    spar_thickness[ny-1] : numpy array
        Material thicknesses of the front and rear spars for each wingbox segment.
    skin_thickness[ny-1] : numpy array
        Material thicknesses of the top and bottom skins for each wingbox segment.
    t_over_c[ny-1] : numpy array
        Streamwise thickness-to-chord ratios for each wingbox segment.


    Returns
    -------
    A[ny-1] : numpy array
        Cross-sectional area of each wingbox segment.
    A_enc[ny-1] : numpy array
        Cross-sectional enclosed area (measured using the material midlines) of
        each wingbox segment.
    A_int[ny-1] : numpy array
        Cross-sectional internal area of each wingbox segment (used for fuel
        volume).
    Iy[ny-1] : numpy array
        Second moment of area about the neutral axis parallel to the local
        y-axis (for each wingbox segment).
    Qz[ny-1] : numpy array
        First moment of area above the neutral axis parallel to the local
        z-axis (for each wingbox segment).
    Iz[ny-1] : numpy array
        Second moment of area about the neutral axis parallel to the local
        z-axis (for each wingbox segment).
    J[ny-1] : numpy array
        Torsion constants for each wingbox segment.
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
    """

    def initialize(self):
        self.options.declare("surface", types=dict)

    def setup(self):
        self.surface = surface = self.options["surface"]

        self.mesh = surface["mesh"]
        self.ny = self.mesh.shape[1]

        # original thickness-to-chord ratio of the airfoil provided by the user
        self.orig_wb_af_t_over_c = surface["original_wingbox_airfoil_t_over_c"]

        # airfoil coordinates provided by the user
        self.data_x_upper = np.real(surface["data_x_upper"])
        self.data_x_lower = np.real(surface["data_x_lower"])
        self.data_y_upper = np.real(surface["data_y_upper"])
        self.data_y_lower = np.real(surface["data_y_lower"])

        self.add_input("streamwise_chords", val=np.ones((self.ny - 1)), units="m")
        self.add_input("fem_chords", val=np.ones((self.ny - 1)), units="m")
        self.add_input("fem_twists", val=np.ones((self.ny - 1)), units="deg")

        self.add_input("spar_thickness", val=np.ones((self.ny - 1)), units="m")
        self.add_input("skin_thickness", val=np.ones((self.ny - 1)), units="m")
        self.add_input("t_over_c", val=np.ones((self.ny - 1)))

        self.add_output("A", val=np.ones((self.ny - 1)), units="m**2")
        self.add_output("A_enc", val=np.ones((self.ny - 1)), units="m**2")
        self.add_output("A_int", val=np.ones((self.ny - 1)), units="m**2")
        self.add_output("Iy", val=np.ones((self.ny - 1)), units="m**4")
        self.add_output("Qz", val=np.ones((self.ny - 1)), units="m**3")
        self.add_output("Iz", val=np.ones((self.ny - 1)), units="m**4")
        self.add_output("J", val=np.ones((self.ny - 1)), units="m**4")
        self.add_output("htop", val=np.ones((self.ny - 1)), units="m")
        self.add_output("hbottom", val=np.ones((self.ny - 1)), units="m")
        self.add_output("hfront", val=np.ones((self.ny - 1)), units="m")
        self.add_output("hrear", val=np.ones((self.ny - 1)), units="m")

        # Every output of an element only depends on that element's inputs, so all partials are diagonal.
        arange = np.arange(self.ny - 1)
        for of_name in OUTPUT_NAMES:
            for wrt_name in INPUT_NAMES:
                if (of_name, wrt_name) not in INDEPENDENT_PAIRS:
                    self.declare_partials(of_name, wrt_name, rows=arange, cols=arange)

    def compute(self, inputs, outputs):
        values, _ = self._compute_section_properties(inputs, do_partials=False)
        for name in OUTPUT_NAMES:
            outputs[name] = values[name]

    def compute_partials(self, inputs, partials):
        _, derivs = self._compute_section_properties(inputs, do_partials=True)

        # The derivatives are with respect to the parameters [chord, y_scale, theta, spar_thickness, skin_thickness],
        # where y_scale = t_over_c / t_over_c_original * streamwise_chord is the factor applied to the airfoil y
        # coordinates.
        dy_scale_dt_over_c = inputs["streamwise_chords"] / self.orig_wb_af_t_over_c
        dy_scale_dstreamwise_chord = inputs["t_over_c"] / self.orig_wb_af_t_over_c
        for of_name in OUTPUT_NAMES:
            d = derivs[of_name]
            input_derivs = {
                "fem_chords": d[CHORD],
                "streamwise_chords": d[Y_SCALE] * dy_scale_dstreamwise_chord,
                "t_over_c": d[Y_SCALE] * dy_scale_dt_over_c,
                "fem_twists": d[THETA],
                "spar_thickness": d[SPAR_THICKNESS],
                "skin_thickness": d[SKIN_THICKNESS],
            }
            for wrt_name, value in input_derivs.items():
                if (of_name, wrt_name) not in INDEPENDENT_PAIRS:
                    partials[of_name, wrt_name] = value

    def _compute_section_properties(self, inputs, do_partials):
        """
        Compute the section properties and, optionally, their derivatives.

        The derivatives are computed in forward mode with respect to the NUM_PARAMS parameters [chord, y_scale, theta,
        spar_thickness, skin_thickness], where y_scale is the factor applied to the airfoil y coordinates. Every
        intermediate quantity q has a derivative array dq of shape (NUM_PARAMS,) + q.shape, and the derivative code
        mirrors the value code line by line. When do_partials is False the derivative arrays are None.

        Returns
        -------
        values : dict
            The value of each output, keyed by output name.
        derivs : dict or None
            The derivatives of each output with respect to the parameters, shape (NUM_PARAMS, ny - 1).
        """
        # NOTE: In the code below, the x- and y-axes correspond to the element local z- and y-axes, respectively.
        chord = inputs["fem_chords"]
        spar_thickness = inputs["spar_thickness"]
        skin_thickness = inputs["skin_thickness"]
        t_over_c_original = self.orig_wb_af_t_over_c
        t_over_c = inputs["t_over_c"]
        streamwise_chord = inputs["streamwise_chords"]
        theta = inputs["fem_twists"]
        num_elems = self.ny - 1
        values = {}

        # Scale data points with chord, and scale y-coordinates by the t/c design variable, which is the streamwise t/c
        y_scale = t_over_c / t_over_c_original * streamwise_chord
        data_x_upper = np.outer(self.data_x_upper, chord)
        data_y_upper = np.outer(self.data_y_upper, y_scale)
        data_x_lower = np.outer(self.data_x_lower, chord)
        data_y_lower = np.outer(self.data_y_lower, y_scale)

        if do_partials:
            # Derivatives of the parameters with respect to themselves
            dskin = np.zeros((NUM_PARAMS, num_elems))
            dskin[SKIN_THICKNESS] = 1.0
            dspar = np.zeros((NUM_PARAMS, num_elems))
            dspar[SPAR_THICKNESS] = 1.0
            dtheta = np.zeros((NUM_PARAMS, num_elems))
            dtheta[THETA] = 1.0

            ddata_x_upper = np.zeros((NUM_PARAMS,) + data_x_upper.shape)
            ddata_x_upper[CHORD] = self.data_x_upper[:, np.newaxis]
            ddata_y_upper = np.zeros((NUM_PARAMS,) + data_y_upper.shape)
            ddata_y_upper[Y_SCALE] = self.data_y_upper[:, np.newaxis]
            ddata_x_lower = np.zeros((NUM_PARAMS,) + data_x_lower.shape)
            ddata_x_lower[CHORD] = self.data_x_lower[:, np.newaxis]
            ddata_y_lower = np.zeros((NUM_PARAMS,) + data_y_lower.shape)
            ddata_y_lower[Y_SCALE] = self.data_y_lower[:, np.newaxis]

        # Compute enclosed area for torsion constant
        # This currently does not change with twist
        # Also compute internal area for internal volume calculation for fuel
        x_up_diff = data_x_upper[1:] - data_x_upper[:-1]
        x_low_diff = data_x_lower[1:] - data_x_lower[:-1]
        y_up_diff = data_y_upper[1:] - data_y_upper[:-1]
        y_low_diff = data_y_lower[1:] - data_y_lower[:-1]
        y_up_add = data_y_upper[1:] + data_y_upper[:-1]
        y_low_add = data_y_lower[1:] + data_y_lower[:-1]
        front_height = data_y_upper[0] - data_y_lower[0]
        rear_height = data_y_upper[-1] - data_y_lower[-1]

        A_enc = (x_up_diff) * (y_up_add - skin_thickness) / 2  # area above 0 line
        A_enc += (x_low_diff) * (-y_low_add - skin_thickness) / 2  # area below 0 line
        A_int = (x_up_diff) * (y_up_add - 2 * skin_thickness) / 2  # area above 0 line
        A_int += (x_low_diff) * (-y_low_add - 2 * skin_thickness) / 2  # area below 0 line
        A_enc = np.sum(A_enc, axis=0)
        A_int = np.sum(A_int, axis=0)
        A_enc -= front_height * spar_thickness / 2  # area of spars
        A_enc -= rear_height * spar_thickness / 2  # area of spars
        A_int -= front_height * spar_thickness  # area of spars
        A_int -= rear_height * spar_thickness  # area of spars
        values["A_enc"] = A_enc
        values["A_int"] = A_int

        # Compute perimeter to thickness ratio for torsion constant
        # This currently does not change with twist
        upper_lengths = (x_up_diff**2 + y_up_diff**2) ** 0.5
        lower_lengths = (x_low_diff**2 + y_low_diff**2) ** 0.5
        p_by_t = np.sum(upper_lengths + lower_lengths, axis=0) / skin_thickness  # length / thickness of caps
        p_by_t += (front_height - skin_thickness) / spar_thickness  # length / thickness of spars
        p_by_t += (rear_height - skin_thickness) / spar_thickness  # length / thickness of spars

        # Torsion constant
        J = 4 * A_enc**2 / p_by_t
        values["J"] = J

        if do_partials:
            dx_up_diff = ddata_x_upper[:, 1:] - ddata_x_upper[:, :-1]
            dx_low_diff = ddata_x_lower[:, 1:] - ddata_x_lower[:, :-1]
            dy_up_diff = ddata_y_upper[:, 1:] - ddata_y_upper[:, :-1]
            dy_low_diff = ddata_y_lower[:, 1:] - ddata_y_lower[:, :-1]
            dy_up_add = ddata_y_upper[:, 1:] + ddata_y_upper[:, :-1]
            dy_low_add = ddata_y_lower[:, 1:] + ddata_y_lower[:, :-1]
            dfront_height = ddata_y_upper[:, 0] - ddata_y_lower[:, 0]
            drear_height = ddata_y_upper[:, -1] - ddata_y_lower[:, -1]
            dskin_pts = dskin[:, np.newaxis, :]

            dA_enc = np.sum(
                dx_up_diff * (y_up_add - skin_thickness) / 2
                + x_up_diff * (dy_up_add - dskin_pts) / 2
                + dx_low_diff * (-y_low_add - skin_thickness) / 2
                + x_low_diff * (-dy_low_add - dskin_pts) / 2,
                axis=1,
            )
            dA_enc -= (dfront_height + drear_height) * spar_thickness / 2 + (front_height + rear_height) * dspar / 2
            dA_int = np.sum(
                dx_up_diff * (y_up_add - 2 * skin_thickness) / 2
                + x_up_diff * (dy_up_add - 2 * dskin_pts) / 2
                + dx_low_diff * (-y_low_add - 2 * skin_thickness) / 2
                + x_low_diff * (-dy_low_add - 2 * dskin_pts) / 2,
                axis=1,
            )
            dA_int -= (dfront_height + drear_height) * spar_thickness + (front_height + rear_height) * dspar

            dupper_lengths = (x_up_diff * dx_up_diff + y_up_diff * dy_up_diff) / upper_lengths
            dlower_lengths = (x_low_diff * dx_low_diff + y_low_diff * dy_low_diff) / lower_lengths
            sum_lengths = np.sum(upper_lengths + lower_lengths, axis=0)
            dp_by_t = np.sum(dupper_lengths + dlower_lengths, axis=1) / skin_thickness
            dp_by_t -= sum_lengths * dskin / skin_thickness**2
            dp_by_t += (dfront_height + drear_height - 2 * dskin) / spar_thickness
            dp_by_t -= (front_height + rear_height - 2 * skin_thickness) * dspar / spar_thickness**2

            dJ = 8 * A_enc * dA_enc / p_by_t - J * dp_by_t / p_by_t

        # Rotate the wingbox
        cos_theta = np.cos(theta)
        sin_theta = np.sin(theta)
        data_x_upper_2 = cos_theta * data_x_upper + sin_theta * data_y_upper
        data_y_upper_2 = -sin_theta * data_x_upper + cos_theta * data_y_upper
        data_x_lower_2 = cos_theta * data_x_lower + sin_theta * data_y_lower
        data_y_lower_2 = -sin_theta * data_x_lower + cos_theta * data_y_lower

        if do_partials:
            dtheta_pts = dtheta[:, np.newaxis, :]
            ddata_x_upper_2 = cos_theta * ddata_x_upper + sin_theta * ddata_y_upper + data_y_upper_2 * dtheta_pts
            ddata_y_upper_2 = -sin_theta * ddata_x_upper + cos_theta * ddata_y_upper - data_x_upper_2 * dtheta_pts
            ddata_x_lower_2 = cos_theta * ddata_x_lower + sin_theta * ddata_y_lower + data_y_lower_2 * dtheta_pts
            ddata_y_lower_2 = -sin_theta * ddata_x_lower + cos_theta * ddata_y_lower - data_x_lower_2 * dtheta_pts
            data_x_upper, data_y_upper = data_x_upper_2, data_y_upper_2
            data_x_lower, data_y_lower = data_x_lower_2, data_y_lower_2
            ddata_x_upper, ddata_y_upper = ddata_x_upper_2, ddata_y_upper_2
            ddata_x_lower, ddata_y_lower = ddata_x_lower_2, ddata_y_lower_2
        else:
            data_x_upper, data_y_upper = data_x_upper_2, data_y_upper_2
            data_x_lower, data_y_lower = data_x_lower_2, data_y_lower_2

        x_up_diff = data_x_upper[1:] - data_x_upper[:-1]
        x_low_diff = data_x_lower[1:] - data_x_lower[:-1]
        y_up_diff = data_y_upper[1:] - data_y_upper[:-1]
        y_low_diff = data_y_lower[1:] - data_y_lower[:-1]
        y_up_add = data_y_upper[1:] + data_y_upper[:-1]
        y_low_add = data_y_lower[1:] + data_y_lower[:-1]

        # Compute area moment of inertia about x axis
        # First compute centroid and area
        first_moment_area_upper = (y_up_add / 2 - (skin_thickness / 2)) * skin_thickness * x_up_diff
        upper_area = skin_thickness * x_up_diff
        first_moment_area_lower = (y_low_add / 2 + (skin_thickness / 2)) * skin_thickness * x_low_diff
        lower_area = skin_thickness * x_low_diff

        # Heights of the spars between the skins, and the heights of their midpoints
        front_spar_height = data_y_upper[0] - data_y_lower[0] - 2 * skin_thickness
        rear_spar_height = data_y_upper[-1] - data_y_lower[-1] - 2 * skin_thickness
        front_spar_mid = (data_y_upper[0] + data_y_lower[0]) / 2
        rear_spar_mid = (data_y_upper[-1] + data_y_lower[-1]) / 2
        first_moment_area_front_spar = front_spar_height * spar_thickness * front_spar_mid
        first_moment_area_rear_spar = rear_spar_height * spar_thickness * rear_spar_mid
        area_spars = (front_spar_height + rear_spar_height) * spar_thickness

        area = np.sum(upper_area, axis=0) + np.sum(lower_area, axis=0) + area_spars
        values["A"] = area

        first_moment = (
            np.sum(first_moment_area_upper, axis=0)
            + np.sum(first_moment_area_lower, axis=0)
            + first_moment_area_front_spar
            + first_moment_area_rear_spar
        )
        centroid = first_moment / area

        if do_partials:
            dx_up_diff = ddata_x_upper[:, 1:] - ddata_x_upper[:, :-1]
            dx_low_diff = ddata_x_lower[:, 1:] - ddata_x_lower[:, :-1]
            dy_up_diff = ddata_y_upper[:, 1:] - ddata_y_upper[:, :-1]
            dy_low_diff = ddata_y_lower[:, 1:] - ddata_y_lower[:, :-1]
            dy_up_add = ddata_y_upper[:, 1:] + ddata_y_upper[:, :-1]
            dy_low_add = ddata_y_lower[:, 1:] + ddata_y_lower[:, :-1]

            dfirst_moment_area_upper = (dy_up_add / 2 - dskin_pts / 2) * skin_thickness * x_up_diff + (
                y_up_add / 2 - skin_thickness / 2
            ) * (dskin_pts * x_up_diff + skin_thickness * dx_up_diff)
            dupper_area = dskin_pts * x_up_diff + skin_thickness * dx_up_diff
            dfirst_moment_area_lower = (dy_low_add / 2 + dskin_pts / 2) * skin_thickness * x_low_diff + (
                y_low_add / 2 + skin_thickness / 2
            ) * (dskin_pts * x_low_diff + skin_thickness * dx_low_diff)
            dlower_area = dskin_pts * x_low_diff + skin_thickness * dx_low_diff

            dfront_spar_height = ddata_y_upper[:, 0] - ddata_y_lower[:, 0] - 2 * dskin
            drear_spar_height = ddata_y_upper[:, -1] - ddata_y_lower[:, -1] - 2 * dskin
            dfront_spar_mid = (ddata_y_upper[:, 0] + ddata_y_lower[:, 0]) / 2
            drear_spar_mid = (ddata_y_upper[:, -1] + ddata_y_lower[:, -1]) / 2
            dfirst_moment_area_front_spar = (
                dfront_spar_height * spar_thickness * front_spar_mid
                + front_spar_height * dspar * front_spar_mid
                + front_spar_height * spar_thickness * dfront_spar_mid
            )
            dfirst_moment_area_rear_spar = (
                drear_spar_height * spar_thickness * rear_spar_mid
                + rear_spar_height * dspar * rear_spar_mid
                + rear_spar_height * spar_thickness * drear_spar_mid
            )
            darea_spars = (dfront_spar_height + drear_spar_height) * spar_thickness + (
                front_spar_height + rear_spar_height
            ) * dspar

            darea = np.sum(dupper_area, axis=1) + np.sum(dlower_area, axis=1) + darea_spars
            dfirst_moment = (
                np.sum(dfirst_moment_area_upper, axis=1)
                + np.sum(dfirst_moment_area_lower, axis=1)
                + dfirst_moment_area_front_spar
                + dfirst_moment_area_rear_spar
            )
            dcentroid = dfirst_moment / area - centroid * darea / area

        # Then compute area moment of inertia for upward bending
        # This is calculated using derived analytical expression assuming linear interpolation between airfoil data points
        a = y_up_diff / x_up_diff
        b = (y_up_diff + skin_thickness) / 2
        x2 = x_up_diff

        I_horiz_1 = 2 * (
            1.0 / 12.0 * a**3 * x2**4
            + 1.0 / 3.0 * a**2 * x2**3 * b
            + 1.0 / 2.0 * a * x2**2 * b**2
            + 1.0 / 3.0 * b**3 * x2
        )
        upper_offsets = y_up_add / 2 - skin_thickness / 2 - centroid
        I_horiz_2 = x2 * skin_thickness * upper_offsets**2

        I_horiz = np.sum(I_horiz_1 + I_horiz_2, axis=0)

        # Compute area moment of inertia about y axis
        a = -y_low_diff / x_low_diff
        b = (-y_low_diff + skin_thickness) / 2
        x2 = x_low_diff

        I_horiz += np.sum(
            2
            * (
                1.0 / 12.0 * a**3 * x2**4
                + 1.0 / 3.0 * a**2 * x2**3 * b
                + 1.0 / 2.0 * a * x2**2 * b**2
                + 1.0 / 3.0 * b**3 * x2
            ),
            axis=0,
        )
        lower_offsets = (-y_low_add) / 2 - skin_thickness / 2 + centroid
        I_horiz += np.sum(x2 * skin_thickness * lower_offsets**2, axis=0)

        # Contribution from the forward and rear spars
        front_spar_offset = front_spar_mid - centroid
        rear_spar_offset = rear_spar_mid - centroid
        I_horiz += (
            1.0 / 12.0 * spar_thickness * front_spar_height**3
            + spar_thickness * front_spar_height * front_spar_offset**2
        )
        I_horiz += (
            1.0 / 12.0 * spar_thickness * rear_spar_height**3 + spar_thickness * rear_spar_height * rear_spar_offset**2
        )
        values["Iz"] = I_horiz

        if do_partials:
            # With a = dy / dx, the skin segment term 2 * (a^3 x^4 / 12 + a^2 x^3 b / 3 + a x^2 b^2 / 2 + b^3 x / 3)
            # simplifies to 2 * x * g(dy, b) where g(dy, b) = dy^3 / 12 + dy^2 b / 3 + dy b^2 / 2 + b^3 / 3.
            def dskin_segment_inertia(x_diff, dx_diff, signed_y_diff, dsigned_y_diff):
                b = (signed_y_diff + skin_thickness) / 2
                db = (dsigned_y_diff + dskin_pts) / 2
                g = signed_y_diff**3 / 12 + signed_y_diff**2 * b / 3 + signed_y_diff * b**2 / 2 + b**3 / 3
                dg_dy = signed_y_diff**2 / 4 + 2 * signed_y_diff * b / 3 + b**2 / 2
                dg_db = signed_y_diff**2 / 3 + signed_y_diff * b + b**2
                return 2 * dx_diff * g + 2 * x_diff * (dg_dy * dsigned_y_diff + dg_db * db)

            dupper_offsets = dy_up_add / 2 - dskin_pts / 2 - dcentroid[:, np.newaxis, :]
            dlower_offsets = -dy_low_add / 2 - dskin_pts / 2 + dcentroid[:, np.newaxis, :]
            dI_horiz = np.sum(
                dskin_segment_inertia(x_up_diff, dx_up_diff, y_up_diff, dy_up_diff)
                + dskin_segment_inertia(x_low_diff, dx_low_diff, -y_low_diff, -dy_low_diff)
                + dx_up_diff * skin_thickness * upper_offsets**2
                + x_up_diff * dskin_pts * upper_offsets**2
                + 2 * x_up_diff * skin_thickness * upper_offsets * dupper_offsets
                + dx_low_diff * skin_thickness * lower_offsets**2
                + x_low_diff * dskin_pts * lower_offsets**2
                + 2 * x_low_diff * skin_thickness * lower_offsets * dlower_offsets,
                axis=1,
            )

            dfront_spar_offset = dfront_spar_mid - dcentroid
            drear_spar_offset = drear_spar_mid - dcentroid
            for height, dheight, offset, doffset in [
                (front_spar_height, dfront_spar_height, front_spar_offset, dfront_spar_offset),
                (rear_spar_height, drear_spar_height, rear_spar_offset, drear_spar_offset),
            ]:
                dI_horiz += dspar * (height**3 / 12 + height * offset**2)
                dI_horiz += spar_thickness * (height**2 / 4 + offset**2) * dheight
                dI_horiz += 2 * spar_thickness * height * offset * doffset

        # Compute the Q required for transverse shear stress due to upward bending
        Q_upper = np.sum(upper_offsets * skin_thickness * x_up_diff, axis=0)
        front_upper_offset = data_y_upper[0] - skin_thickness - centroid
        rear_upper_offset = data_y_upper[-1] - skin_thickness - centroid
        Q_upper += front_upper_offset**2 / 2 * (spar_thickness)
        Q_upper += rear_upper_offset**2 / 2 * (spar_thickness)
        values["Qz"] = Q_upper

        if do_partials:
            dfront_upper_offset = ddata_y_upper[:, 0] - dskin - dcentroid
            drear_upper_offset = ddata_y_upper[:, -1] - dskin - dcentroid
            dQ_upper = np.sum(
                dupper_offsets * skin_thickness * x_up_diff
                + upper_offsets * dskin_pts * x_up_diff
                + upper_offsets * skin_thickness * dx_up_diff,
                axis=1,
            )
            dQ_upper += (front_upper_offset**2 + rear_upper_offset**2) / 2 * dspar
            dQ_upper += (front_upper_offset * dfront_upper_offset + rear_upper_offset * drear_upper_offset) * (
                spar_thickness
            )

        # Compute area moment of inertia for backward bending
        front_height = data_y_upper[0] - data_y_lower[0]
        rear_height = data_y_upper[-1] - data_y_lower[-1]
        front_spar_x = data_x_upper[0] + spar_thickness / 2
        rear_spar_x = data_x_upper[-1] - spar_thickness / 2
        first_moment_area_front = front_height * spar_thickness * front_spar_x
        first_moment_area_rear = rear_height * spar_thickness * rear_spar_x
        spar_area = (front_height + rear_height) * spar_thickness
        centroid_Ivert = (first_moment_area_front + first_moment_area_rear) / spar_area

        front_spar_x_offset = centroid_Ivert - front_spar_x
        rear_spar_x_offset = rear_spar_x - centroid_Ivert
        I_vert = 1.0 / 12.0 * front_height * spar_thickness**3 + front_height * spar_thickness * front_spar_x_offset**2
        I_vert += 1.0 / 12.0 * rear_height * spar_thickness**3 + rear_height * spar_thickness * rear_spar_x_offset**2

        # Add contribution of skins
        skin_width = data_x_upper[-1] - data_x_upper[0] - 2 * spar_thickness
        skin_x_offset = centroid_Ivert - (data_x_upper[-1] + data_x_upper[0]) / 2
        I_vert += 2 * (1.0 / 12.0 * skin_thickness * skin_width**3 + skin_thickness * skin_width * skin_x_offset**2)
        values["Iy"] = I_vert

        if do_partials:
            dfront_height = ddata_y_upper[:, 0] - ddata_y_lower[:, 0]
            drear_height = ddata_y_upper[:, -1] - ddata_y_lower[:, -1]
            dfront_spar_x = ddata_x_upper[:, 0] + dspar / 2
            drear_spar_x = ddata_x_upper[:, -1] - dspar / 2
            dfirst_moment_area_front = (
                dfront_height * spar_thickness * front_spar_x
                + front_height * dspar * front_spar_x
                + front_height * spar_thickness * dfront_spar_x
            )
            dfirst_moment_area_rear = (
                drear_height * spar_thickness * rear_spar_x
                + rear_height * dspar * rear_spar_x
                + rear_height * spar_thickness * drear_spar_x
            )
            dspar_area = (dfront_height + drear_height) * spar_thickness + (front_height + rear_height) * dspar
            dcentroid_Ivert = (
                dfirst_moment_area_front + dfirst_moment_area_rear - centroid_Ivert * dspar_area
            ) / spar_area

            dfront_spar_x_offset = dcentroid_Ivert - dfront_spar_x
            drear_spar_x_offset = drear_spar_x - dcentroid_Ivert
            dI_vert = np.zeros((NUM_PARAMS, num_elems))
            for height, dheight, offset, doffset in [
                (front_height, dfront_height, front_spar_x_offset, dfront_spar_x_offset),
                (rear_height, drear_height, rear_spar_x_offset, drear_spar_x_offset),
            ]:
                dI_vert += dheight * (spar_thickness**3 / 12 + spar_thickness * offset**2)
                dI_vert += height * (spar_thickness**2 / 4 + offset**2) * dspar
                dI_vert += 2 * height * spar_thickness * offset * doffset

            dskin_width = ddata_x_upper[:, -1] - ddata_x_upper[:, 0] - 2 * dspar
            dskin_x_offset = dcentroid_Ivert - (ddata_x_upper[:, -1] + ddata_x_upper[:, 0]) / 2
            dI_vert += 2 * dskin * (skin_width**3 / 12 + skin_width * skin_x_offset**2)
            dI_vert += 2 * skin_thickness * (skin_width**2 / 4 + skin_x_offset**2) * dskin_width
            dI_vert += 4 * skin_thickness * skin_width * skin_x_offset * dskin_x_offset

        # Distances for calculating max bending stresses (KS function used)
        fmax_upper = np.max(data_y_upper, axis=0)
        exp_upper = np.exp(KS_RHO * (data_y_upper - fmax_upper))
        htop = fmax_upper + 1 / KS_RHO * np.log(np.sum(exp_upper, axis=0)) - centroid

        fmax_lower = np.max(-data_y_lower, axis=0)
        exp_lower = np.exp(KS_RHO * (-data_y_lower - fmax_lower))
        hbottom = fmax_lower + 1 / KS_RHO * np.log(np.sum(exp_lower, axis=0)) + centroid

        hfront = centroid_Ivert - data_x_upper[0]
        hrear = data_x_upper[-1] - centroid_Ivert

        values["htop"] = htop
        values["hbottom"] = hbottom
        values["hfront"] = hfront
        values["hrear"] = hrear

        if not do_partials:
            return values, None

        # The derivative of the KS function is the softmax-weighted sum of the derivatives of its arguments (the shift
        # by the maximum does not change its value)
        weights_upper = exp_upper / np.sum(exp_upper, axis=0)
        weights_lower = exp_lower / np.sum(exp_lower, axis=0)
        dhtop = np.sum(weights_upper * ddata_y_upper, axis=1) - dcentroid
        dhbottom = -np.sum(weights_lower * ddata_y_lower, axis=1) + dcentroid
        dhfront = dcentroid_Ivert - ddata_x_upper[:, 0]
        dhrear = ddata_x_upper[:, -1] - dcentroid_Ivert

        derivs = {
            "A": darea,
            "A_enc": dA_enc,
            "A_int": dA_int,
            "Iy": dI_vert,
            "Qz": dQ_upper,
            "Iz": dI_horiz,
            "J": dJ,
            "htop": dhtop,
            "hbottom": dhbottom,
            "hfront": dhfront,
            "hrear": dhrear,
        }
        return values, derivs
