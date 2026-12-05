import unittest

import numpy as np
from hypothesis import given, settings, strategies as st

import openmdao.api as om
from openaerostruct.structures.fuel_loads import FuelLoads
from openaerostruct.utils.constants import grav_constant
from openaerostruct.utils.testing import check_partials_at_inputs, run_test, get_default_surfaces


class Test(unittest.TestCase):
    def test_0(self):
        surface = get_default_surfaces()[0]

        comp = FuelLoads(surface=surface)

        group = om.Group()

        indep_var_comp = om.IndepVarComp()

        nodesval = np.array([[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 2.0, 0.0], [0.0, 3.0, 0.0]], dtype=complex)

        indep_var_comp.add_output("nodes", val=nodesval, units="m")

        group.add_subsystem("indep_var_comp", indep_var_comp, promotes=["*"])
        group.add_subsystem("load", comp, promotes=["*"])

        run_test(self, group, complex_flag=True, atol=1e-2, rtol=1e-6)

    @settings(max_examples=20, deadline=None)
    @given(seed=st.integers(min_value=0, max_value=2**32 - 1), is_symmetric=st.booleans())
    def test_partials_match_cs(self, seed, is_symmetric):
        """
        Given a symmetric or non-symmetric surface with random swept and dihedral nodes, fuel volumes, fuel mass and
        load factor,
        when the partials of FuelLoads are checked against complex-step,
        then the analytic partials with respect to all inputs match.
        """
        surface = get_default_surfaces()[0]
        surface["symmetry"] = is_symmetric
        ny = surface["mesh"].shape[1]
        rng = np.random.default_rng(seed)

        nodes = np.zeros((ny, 3))
        nodes[:, 1] = np.cumsum(rng.uniform(0.5, 2.0, size=ny))
        nodes[:, 0] = rng.uniform(-0.5, 0.5, size=ny)
        nodes[:, 2] = rng.uniform(-0.2, 0.2, size=ny)
        input_values = {
            "nodes": nodes,
            "fuel_vols": rng.uniform(0.1, 10.0, size=ny - 1),
            "fuel_mass": rng.uniform(1e3, 1e5),
            "load_factor": rng.uniform(-1.0, 2.5),
        }
        check_partials_at_inputs(FuelLoads(surface=surface), input_values, atol=1e-6, rtol=1e-9)

    def test_loads_match_original_formula(self):
        """
        Assert that the vectorized loads match the original element-by-element formulation of the fuel loads for a
        swept wing with dihedral.
        """
        surface = get_default_surfaces()[0]
        ny = surface["mesh"].shape[1]
        rng = np.random.default_rng(0)
        nodes = np.zeros((ny, 3))
        nodes[:, 1] = np.cumsum(rng.uniform(0.5, 2.0, size=ny))
        nodes[:, 0] = rng.uniform(-0.5, 0.5, size=ny)
        nodes[:, 2] = rng.uniform(-0.2, 0.2, size=ny)
        vols = rng.uniform(0.1, 10.0, size=ny - 1)
        fuel_mass = 5e4
        load_factor = 2.5

        prob = om.Problem(reports=False)
        prob.model.add_subsystem("comp", FuelLoads(surface=surface))
        prob.setup()
        prob.set_val("comp.nodes", nodes)
        prob.set_val("comp.fuel_vols", vols)
        prob.set_val("comp.fuel_mass", fuel_mass)
        prob.set_val("comp.load_factor", load_factor)
        prob.run_model()

        # The original element-by-element formulation
        fuel_weight = (fuel_mass + surface["Wf_reserve"]) * grav_constant * load_factor / 2.0
        z_weights = vols * fuel_weight / np.sum(vols)
        expected = np.zeros((ny, 6))
        for i in range(ny - 1):
            delta = nodes[i + 1] - nodes[i]
            length = np.linalg.norm(delta)
            moment = z_weights[i] * length / 12.0 * np.sqrt(delta[0] ** 2 + delta[1] ** 2) / length
            expected[i : i + 2, 2] -= z_weights[i] / 2.0
            expected[i, 3] -= moment * delta[1] / length
            expected[i + 1, 3] += moment * delta[1] / length
            expected[i, 4] -= moment * delta[0] / length
            expected[i + 1, 4] += moment * delta[0] / length

        np.testing.assert_allclose(prob.get_val("comp.fuel_weight_loads"), expected, rtol=1e-12, atol=1e-8)


if __name__ == "__main__":
    unittest.main()
