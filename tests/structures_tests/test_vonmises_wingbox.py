import unittest
import numpy as np
from hypothesis import given, settings, strategies as st

import openmdao.api as om
from openaerostruct.structures.vonmises_wingbox import VonMisesWingbox
from openaerostruct.utils.testing import (
    check_partials_at_inputs,
    get_random_wingbox_stress_inputs,
    run_test,
    get_default_surfaces,
)


def compute_vonmises_reference(surface, inputs):
    """The original element-by-element formulation of the wingbox von Mises stresses."""
    E = surface["E"]
    G = surface["G"]
    tssf = surface["strength_factor_for_upper_skin"]
    nodes = inputs["nodes"]
    disp = inputs["disp"]
    num_elems = nodes.shape[0] - 1
    vonmises = np.zeros((num_elems, 4))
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

        axial = E * du_dx
        torsion = G * inputs["J"][ielem] * dthetax_dx / (2 * inputs["spar_thickness"][ielem] * inputs["A_enc"][ielem])
        top = E * d2v_dx2 * inputs["htop"][ielem]
        bottom = -E * d2v_dx2 * inputs["hbottom"][ielem]
        front = E * d2w_dx2 * inputs["hfront"][ielem]
        rear = -E * d2w_dx2 * inputs["hrear"][ielem]
        vertical_shear = -E * d3v_dx3 * inputs["Qz"][ielem] / (2 * inputs["spar_thickness"][ielem])

        vonmises[ielem, 0] = np.sqrt((top + rear + axial) ** 2 + 3 * torsion**2) / tssf
        vonmises[ielem, 1] = np.sqrt((bottom + front + axial) ** 2 + 3 * torsion**2)
        vonmises[ielem, 2] = np.sqrt((front + axial) ** 2 + 3 * (torsion - vertical_shear) ** 2)
        vonmises[ielem, 3] = np.sqrt((rear + axial) ** 2 + 3 * (torsion + vertical_shear) ** 2) / tssf
    return vonmises


def get_surface(num_y):
    surface = get_default_surfaces()[0]
    surface["mesh"] = np.zeros((2, num_y, 3))
    surface["E"] = 70.0e9
    surface["G"] = 30.0e9
    surface["strength_factor_for_upper_skin"] = 1.2
    return surface


class Test(unittest.TestCase):
    def test(self):
        surface = get_default_surfaces()[0]

        # turn down some of these properties, so the absolute deriv error isn't magnified
        surface["E"] = 7
        surface["G"] = 3
        surface["yield"] = 0.02

        surface["strength_factor_for_upper_skin"] = 1.0

        comp = VonMisesWingbox(surface=surface)

        group = om.Group()

        indep_var_comp = om.IndepVarComp()

        ny = surface["mesh"].shape[1]

        nodesval = np.array([[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 2.0, 0.0], [0.0, 3.0, 0.0]])

        indep_var_comp.add_output("nodes", val=nodesval, units="m")
        indep_var_comp.add_output("disp", val=np.ones((ny, 6)), units="m")
        indep_var_comp.add_output("Qz", val=np.ones((ny - 1)), units="m**3")
        indep_var_comp.add_output("Iz", val=np.ones((ny - 1)))
        indep_var_comp.add_output("J", val=np.ones((ny - 1)), units="m**4")
        indep_var_comp.add_output("A_enc", val=np.ones((ny - 1)), units="m**2")
        indep_var_comp.add_output("spar_thickness", val=np.ones((ny - 1)), units="m")
        indep_var_comp.add_output("skin_thickness", val=np.ones((ny - 1)), units="m")
        indep_var_comp.add_output("htop", val=np.ones((ny - 1)), units="m")
        indep_var_comp.add_output("hbottom", val=np.ones((ny - 1)), units="m")
        indep_var_comp.add_output("hfront", val=np.ones((ny - 1)), units="m")
        indep_var_comp.add_output("hrear", val=np.ones((ny - 1)), units="m")

        group.add_subsystem("indep_var_comp", indep_var_comp, promotes=["*"])
        group.add_subsystem("vonmises_wingbox", comp, promotes=["*"])

        run_test(self, group, complex_flag=True, step=1e-8, atol=2e-5, compact_print=True)

    @settings(max_examples=20, deadline=None)
    @given(seed=st.integers(min_value=0, max_value=2**32 - 1), num_y=st.integers(min_value=2, max_value=8))
    def test_partials_match_cs(self, seed, num_y):
        """
        Given random swept and dihedraled nodes, random displacements and random cross-section properties, with
        realistic material properties,
        when the partials of VonMisesWingbox are checked against complex-step,
        then the analytic partials with respect to all inputs match.
        """
        rng = np.random.default_rng(seed)
        surface = get_surface(num_y)
        input_values = get_random_wingbox_stress_inputs(num_y, rng)
        check_partials_at_inputs(VonMisesWingbox(surface=surface), input_values, atol=1e-3, rtol=1e-9)

    def test_stresses_match_original_formula(self):
        """
        Assert that the vectorized von Mises stresses match the original element-by-element formulation for random
        nodes, displacements and cross-section properties.
        """
        num_y = 9
        rng = np.random.default_rng(0)
        surface = get_surface(num_y)
        input_values = get_random_wingbox_stress_inputs(num_y, rng)

        prob = om.Problem(reports=False)
        prob.model.add_subsystem("comp", VonMisesWingbox(surface=surface))
        prob.setup()
        for name, value in input_values.items():
            prob.set_val(f"comp.{name}", value)
        prob.run_model()

        expected = compute_vonmises_reference(surface, input_values)
        np.testing.assert_allclose(prob.get_val("comp.vonmises"), expected, rtol=1e-12)

    def test_zero_stress_partials_are_finite(self):
        """
        Given zero displacements, where the von Mises stress is zero and not differentiable,
        when the partials of VonMisesWingbox are computed,
        then they are all finite.
        """
        num_y = 5
        rng = np.random.default_rng(0)
        surface = get_surface(num_y)
        input_values = get_random_wingbox_stress_inputs(num_y, rng)
        input_values["disp"][:] = 0.0

        prob = om.Problem(reports=False)
        prob.model.add_subsystem("comp", VonMisesWingbox(surface=surface), promotes=["*"])
        prob.setup()
        for name, value in input_values.items():
            prob.set_val(name, value)
        prob.run_model()
        totals = prob.compute_totals(of=["vonmises"], wrt=list(input_values.keys()))

        for key, value in totals.items():
            self.assertTrue(np.all(np.isfinite(value)), msg=f"Non-finite derivative for {key}")


if __name__ == "__main__":
    unittest.main()
