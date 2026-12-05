import unittest
import numpy as np
from hypothesis import given, settings, strategies as st

import openmdao.api as om
from openmdao.utils.assert_utils import assert_near_equal
from openaerostruct.structures.tsaiwu_wingbox import TsaiWuWingbox
from openaerostruct.structures.utils import compute_composite_stiffness, compute_lamina_transformation_matrix
from openaerostruct.utils.testing import check_partials_at_inputs, get_random_wingbox_stress_inputs


def get_surface(num_y):
    surface = {
        "mesh": np.zeros((2, num_y, 3)),
        "E1": 117.7e9,
        "E2": 9.7e9,
        "G12": 4.8e9,
        "nu12": 0.35,
        "ply_angles": [0.0, 45.0, -45.0, 90.0],
        "ply_fractions": [0.4375, 0.25, 0.25, 0.0625],
        "sigma_t1": 1.648e9,
        "sigma_c1": 1.034e9,
        "sigma_t2": 64e6,
        "sigma_c2": 228e6,
        "sigma_12max": 71e6,
    }
    compute_composite_stiffness(surface)
    return surface


def compute_tsaiwu_reference(surface, inputs):
    """The original element-by-element formulation of the Tsai-Wu strength ratios."""
    E = surface["E"]
    G = surface["G"]
    nu21 = surface["nu12"] * surface["E2"] / surface["E1"]
    Q = np.zeros((3, 3))
    Q[0, 0] = surface["E1"] / (1 - surface["nu12"] * nu21)
    Q[0, 1] = surface["nu12"] * surface["E2"] / (1 - surface["nu12"] * nu21)
    Q[1, 0] = Q[0, 1]
    Q[1, 1] = surface["E2"] / (1 - surface["nu12"] * nu21)
    Q[2, 2] = surface["G12"]
    F1 = 1 / surface["sigma_t1"] - 1 / surface["sigma_c1"]
    F11 = 1 / (surface["sigma_t1"] * surface["sigma_c1"])
    F2 = 1 / surface["sigma_t2"] - 1 / surface["sigma_c2"]
    F22 = 1 / (surface["sigma_t2"] * surface["sigma_c2"])
    F66 = 1 / (surface["sigma_12max"] ** 2)

    ply_angles = surface["ply_angles"]
    num_plies = len(ply_angles)
    nodes = inputs["nodes"]
    disp = inputs["disp"]
    num_elems = nodes.shape[0] - 1
    tsaiwu_sr = np.zeros((num_elems, 4 * num_plies))
    for ielem in range(num_elems):
        P0 = nodes[ielem]
        P1 = nodes[ielem + 1]
        L = np.linalg.norm(P1 - P0)
        x_loc = (P1 - P0) / L
        y_loc = np.cross(x_loc, [1.0, 0.0, 0.0])
        y_loc /= np.linalg.norm(y_loc)
        z_loc = np.cross(x_loc, y_loc)
        z_loc /= np.linalg.norm(z_loc)
        T = np.array([x_loc, y_loc, z_loc])
        u0x, u0y, u0z = T @ disp[ielem, :3]
        r0x, r0y, r0z = T @ disp[ielem, 3:]
        u1x, u1y, u1z = T @ disp[ielem + 1, :3]
        r1x, r1y, r1z = T @ disp[ielem + 1, 3:]

        du_dx = (u1x - u0x) / L
        dthetax_dx = (r1x - r0x) / L
        d2v_dx2 = (6 * u0y + 2 * r0z * L - 6 * u1y + 4 * r1z * L) / L**2
        d2w_dx2 = (6 * u0z - 2 * r0y * L - 6 * u1z - 4 * r1y * L) / L**2
        d3v_dx3 = (12 * u0y + 6 * r0z * L - 12 * u1y + 6 * r1z * L) / L**3

        spar_t = inputs["spar_thickness"][ielem]
        torsion = inputs["J"][ielem] * dthetax_dx / (2 * spar_t * inputs["A_enc"][ielem])
        top = d2v_dx2 * inputs["htop"][ielem]
        bottom = -d2v_dx2 * inputs["hbottom"][ielem]
        front = d2w_dx2 * inputs["hfront"][ielem]
        rear = -d2w_dx2 * inputs["hrear"][ielem]
        vertical_shear = -E / G * d3v_dx3 * inputs["Qz"][ielem] / (2 * spar_t)

        epsilon = np.array(
            [
                [top + rear + du_dx, 0.0, torsion],
                [bottom + front + du_dx, 0.0, torsion],
                [front + du_dx, 0.0, torsion - vertical_shear],
                [rear + du_dx, 0.0, torsion + vertical_shear],
            ]
        )
        for point in range(4):
            for ply in range(num_plies):
                transform = compute_lamina_transformation_matrix(-ply_angles[ply])
                sigma = Q @ (np.linalg.inv(transform).T @ epsilon[point])
                a = F1 * sigma[0] + F2 * sigma[1]
                b = F11 * sigma[0] ** 2 + F22 * sigma[1] ** 2 + F66 * sigma[2] ** 2
                tsaiwu_sr[ielem, point * num_plies + ply] = 0.5 * (a + np.sqrt(a**2 + 4 * b))
    return tsaiwu_sr


class Test(unittest.TestCase):
    def test_vertical_shear(self):
        # Cantilever with a vertical force at its tip, where the shear stress in the spars is F * Q / (2 * Iz * t).
        ny = 4
        span = 6.0
        F = 1e4
        Iz = 3e-4
        Q = 2e-3
        t = 5e-3

        mesh = np.zeros((2, ny, 3))
        mesh[:, :, 1] = np.linspace(0.0, span, ny)
        mesh[1, :, 0] = 1.0
        nodes = mesh[0]

        surface = {
            "mesh": mesh,
            "E1": 117.7e9,
            "E2": 9.7e9,
            "G12": 4.8e9,
            "nu12": 0.35,
            "ply_angles": [0.0, 45.0, -45.0, 90.0],
            "ply_fractions": [0.4375, 0.25, 0.25, 0.0625],
            "sigma_t1": 1.648e9,
            "sigma_c1": 1.034e9,
            "sigma_t2": 64e6,
            "sigma_c2": 228e6,
            "sigma_12max": 71e6,
        }
        compute_composite_stiffness(surface)
        E = surface["E"]
        G = surface["G"]

        y = nodes[:, 1]
        disp = np.zeros((ny, 6))
        disp[:, 2] = F * y**2 * (3 * span - y) / (6 * E * Iz)
        disp[:, 3] = F * y * (2 * span - y) / (2 * E * Iz)

        prob = om.Problem()
        prob.model.add_subsystem("tsaiwu", TsaiWuWingbox(surface=surface), promotes=["*"])
        prob.setup()
        prob.set_val("nodes", nodes)
        prob.set_val("disp", disp)
        prob.set_val("Qz", Q)
        prob.set_val("J", 5e-4)
        prob.set_val("A_enc", 0.1)
        prob.set_val("spar_thickness", t)
        for name in ["htop", "hbottom", "hfront", "hrear"]:
            prob.set_val(name, 0.1)
        prob.run_model()

        # The spars (last two critical points) only have shear, so the strength ratio of the 0 and 90 deg plies
        # is their shear stress divided by the shear strength.
        tau = F * Q / (2 * Iz * t)
        expected = surface["G12"] * (tau / G) / surface["sigma_12max"]
        strength_ratio = prob.get_val("tsaiwu_sr").reshape((ny - 1, 4, 4))
        for ply in [0, 3]:
            assert_near_equal(strength_ratio[:, 2:, ply], expected * np.ones((ny - 1, 2)), 1e-6)

    @settings(max_examples=20, deadline=None)
    @given(seed=st.integers(min_value=0, max_value=2**32 - 1), num_y=st.integers(min_value=2, max_value=8))
    def test_partials_match_cs(self, seed, num_y):
        """
        Given random swept and dihedraled nodes, random displacements and random cross-section properties, with a
        realistic composite layup,
        when the partials of TsaiWuWingbox are checked against complex-step,
        then the analytic partials with respect to all inputs match.
        """
        rng = np.random.default_rng(seed)
        surface = get_surface(num_y)
        # Keep the strains, and so the strength ratios, in a realistic range
        input_values = get_random_wingbox_stress_inputs(num_y, rng, disp_scale=0.01)
        check_partials_at_inputs(TsaiWuWingbox(surface=surface), input_values, atol=1e-8, rtol=1e-8)

    def test_strength_ratios_match_original_formula(self):
        """
        Assert that the vectorized strength ratios match the original element-by-element formulation for random
        nodes, displacements and cross-section properties.
        """
        num_y = 9
        rng = np.random.default_rng(0)
        surface = get_surface(num_y)
        input_values = get_random_wingbox_stress_inputs(num_y, rng, disp_scale=0.01)

        prob = om.Problem(reports=False)
        prob.model.add_subsystem("comp", TsaiWuWingbox(surface=surface))
        prob.setup()
        for name, value in input_values.items():
            prob.set_val(f"comp.{name}", value)
        prob.run_model()

        expected = compute_tsaiwu_reference(surface, input_values)
        np.testing.assert_allclose(prob.get_val("comp.tsaiwu_sr"), expected, rtol=1e-11)


if __name__ == "__main__":
    unittest.main()
