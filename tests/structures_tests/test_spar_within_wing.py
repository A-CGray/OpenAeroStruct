import unittest

import numpy as np
from hypothesis import given, settings, strategies as st

from openaerostruct.structures.spar_within_wing import SparWithinWing
from openaerostruct.utils.testing import check_partials_at_inputs, run_test, get_default_surfaces


class Test(unittest.TestCase):
    def test(self):
        surface = get_default_surfaces()[0]

        comp = SparWithinWing(surface=surface)

        run_test(self, comp)

    @settings(max_examples=20, deadline=None)
    @given(seed=st.integers(min_value=0, max_value=2**32 - 1))
    def test_partials_match_cs(self, seed):
        """
        Given a randomly perturbed CRM mesh with random spar radii and thickness-to-chord ratios,
        when the partials of SparWithinWing are checked against complex-step,
        then the analytic partials with respect to the mesh, radius and t_over_c all match.
        """
        surface = get_default_surfaces()[0]
        rng = np.random.default_rng(seed)
        ny = surface["mesh"].shape[1]
        input_values = {
            "mesh": surface["mesh"] + 0.1 * rng.normal(size=surface["mesh"].shape),
            "radius": rng.uniform(0.01, 0.5, size=ny - 1),
            "t_over_c": rng.uniform(0.05, 0.2, size=ny - 1),
        }
        check_partials_at_inputs(SparWithinWing(surface=surface), input_values)


if __name__ == "__main__":
    unittest.main()
