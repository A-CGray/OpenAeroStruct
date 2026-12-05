import unittest
import numpy as np
from hypothesis import given, settings, strategies as st

from openmdao.utils.assert_utils import assert_near_equal
import openmdao.api as om
from openaerostruct.structures.compute_thrust_loads import ComputeThrustLoads
from openaerostruct.utils.testing import check_partials_at_inputs, run_test, get_default_surfaces


class Test(unittest.TestCase):
    def test_no_derivs(self):
        surface = get_default_surfaces()[0]

        surface["n_point_masses"] = 1

        comp = ComputeThrustLoads(surface=surface)

        group = om.Group()

        indep_var_comp = om.IndepVarComp()

        nodesval = np.array([[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 2.0, 0.0], [0.0, 3.0, 0.0]])

        engine_thrusts = np.array([[10.0]])

        point_mass_locations = np.array([[0.0, 0.1, -0.5]])

        indep_var_comp.add_output("nodes", val=nodesval, units="m")
        indep_var_comp.add_output("engine_thrusts", val=engine_thrusts, units="N")
        indep_var_comp.add_output("point_mass_locations", val=point_mass_locations, units="m")

        group.add_subsystem("indep_var_comp", indep_var_comp, promotes=["*"])
        group.add_subsystem("compute_point_mass_loads", comp, promotes=["*"])

        prob = om.Problem(model=group)
        prob.setup()
        prob.run_model()

        truth_array = np.array([-10.0, 0, 0.0, 0.0, 5.0, 1.0])

        assert_near_equal(prob["loads_from_thrusts"][0, :], truth_array, 1e-6)

    def test_derivs(self):
        surface = get_default_surfaces()[0]

        surface["n_point_masses"] = 2

        comp = ComputeThrustLoads(surface=surface)

        group = om.Group()

        indep_var_comp = om.IndepVarComp()

        nodesval = np.array([[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 2.0, 0.0], [0.0, 3.0, 0.0]])

        engine_thrusts = np.array([[2.0, 1.0]])

        point_mass_locations = np.array([[2.1, 0.1, 0.2], [3.2, 1.2, 0.3]])

        indep_var_comp.add_output("nodes", val=nodesval, units="m")
        indep_var_comp.add_output("engine_thrusts", val=engine_thrusts, units="N")
        indep_var_comp.add_output("point_mass_locations", val=point_mass_locations, units="m")

        group.add_subsystem("indep_var_comp", indep_var_comp, promotes=["*"])
        group.add_subsystem("compute_point_mass_loads", comp, promotes=["*"])

        run_test(self, group, complex_flag=True, step=1e-8, atol=1e-5, compact_print=True)

    def test_simple_values(self):
        surface = get_default_surfaces()[0]

        surface["n_point_masses"] = 1

        comp = ComputeThrustLoads(surface=surface)

        group = om.Group()

        indep_var_comp = om.IndepVarComp()

        nodesval = np.array([[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 2.0, 0.0], [0.0, 3.0, 0.0]])

        engine_thrusts = np.array([[1 / 9.8]])

        point_mass_locations = np.array([[0.55012, 0.1, 0.0]])

        indep_var_comp.add_output("nodes", val=nodesval, units="m")
        indep_var_comp.add_output("engine_thrusts", val=engine_thrusts, units="N")
        indep_var_comp.add_output("point_mass_locations", val=point_mass_locations, units="m")

        group.add_subsystem("indep_var_comp", indep_var_comp, promotes=["*"])
        group.add_subsystem("compute_point_mass_loads", comp, promotes=["*"])

        prob = run_test(self, group, complex_flag=True, step=1e-8, atol=1e-5, compact_print=True)

        # Practically all of the thrust goes to the closest node (the first one), along with the moment of the thrust
        # about that node, r x F with r = (0.55012, 0.1, 0) and F = (-thrust, 0, 0)
        thrust = 1 / 9.8
        truth_array = np.array([-thrust, 0.0, 0.0, 0.0, 0.0, 0.1 * thrust])

        assert_near_equal(prob["comp.loads_from_thrusts"][0, :], truth_array, 1e-6)

    @settings(max_examples=20, deadline=None)
    @given(seed=st.integers(min_value=0, max_value=2**32 - 1), n_point_masses=st.integers(min_value=1, max_value=3))
    def test_partials_match_cs(self, seed, n_point_masses):
        """
        Given random swept nodes and one or more randomly located engines with random engine thrusts,
        when the partials of ComputeThrustLoads are checked against complex-step,
        then the analytic partials of the nodal weightings and loads with respect to all inputs match.
        """
        surface = get_default_surfaces()[0]
        surface["n_point_masses"] = n_point_masses
        ny = surface["mesh"].shape[1]
        rng = np.random.default_rng(seed)

        nodes = np.zeros((ny, 3))
        nodes[:, 1] = np.cumsum(rng.uniform(0.5, 2.0, size=ny))
        nodes[:, 0] = rng.uniform(-0.5, 0.5, size=ny)
        nodes[:, 2] = rng.uniform(-0.2, 0.2, size=ny)
        locations = rng.uniform(-1.0, 1.0, size=(n_point_masses, 3))
        locations[:, 1] = rng.uniform(nodes[0, 1], nodes[-1, 1], size=n_point_masses)
        input_values = {
            "nodes": nodes,
            "point_mass_locations": locations,
            "engine_thrusts": rng.uniform(1e3, 1e5, size=n_point_masses),
        }
        check_partials_at_inputs(ComputeThrustLoads(surface=surface), input_values, atol=1e-6, rtol=1e-9)


if __name__ == "__main__":
    unittest.main()
