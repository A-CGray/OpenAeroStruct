import unittest

import numpy as np
from hypothesis import given, settings, strategies as st

import openmdao.api as om
from openmdao.utils.assert_utils import assert_near_equal

from openaerostruct.structures.fuel_vol import WingboxFuelVol
from openaerostruct.utils.testing import check_partials_at_inputs, get_default_surfaces


def get_random_nodes(ny, rng):
    """Generate FEM nodes that are ordered spanwise with random sweep, dihedral and spacing."""
    nodes = np.zeros((ny, 3))
    nodes[:, 1] = np.cumsum(rng.uniform(0.5, 2.0, size=ny))
    nodes[:, 0] = rng.uniform(-0.5, 0.5, size=ny)
    nodes[:, 2] = rng.uniform(-0.2, 0.2, size=ny)
    return nodes


class Test(unittest.TestCase):
    def test_volumes(self):
        """Assert that the fuel volume of each element is its internal area times its length."""
        surface = get_default_surfaces()[0]
        ny = surface["mesh"].shape[1]
        nodes = np.zeros((ny, 3))
        nodes[:, 1] = [0.0, 1.0, 3.0, 6.0]
        nodes[:, 2] = [0.0, 0.0, 0.0, 4.0]

        prob = om.Problem(reports=False)
        prob.model.add_subsystem("comp", WingboxFuelVol(surface=surface))
        prob.setup()
        prob.set_val("comp.nodes", nodes)
        prob.set_val("comp.A_int", [1.0, 2.0, 3.0])
        prob.run_model()

        assert_near_equal(prob.get_val("comp.fuel_vols"), [1.0, 4.0, 15.0], 1e-12)

    @settings(max_examples=20, deadline=None)
    @given(seed=st.integers(min_value=0, max_value=2**32 - 1))
    def test_partials_match_cs(self, seed):
        """
        Given random spanwise-ordered nodes and random internal areas,
        when the partials of WingboxFuelVol are checked against complex-step,
        then the analytic partials with respect to the nodes and A_int match.
        """
        surface = get_default_surfaces()[0]
        rng = np.random.default_rng(seed)
        ny = surface["mesh"].shape[1]
        input_values = {"nodes": get_random_nodes(ny, rng), "A_int": rng.uniform(0.1, 2.0, size=ny - 1)}
        check_partials_at_inputs(WingboxFuelVol(surface=surface), input_values)


if __name__ == "__main__":
    unittest.main()
