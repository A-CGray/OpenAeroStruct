import unittest

import numpy as np
from hypothesis import given, settings, strategies as st

import openmdao.api as om
from openmdao.utils.assert_utils import assert_near_equal

from openaerostruct.structures.wingbox_fuel_vol_delta import WingboxFuelVolDelta
from openaerostruct.utils.testing import check_partials_at_inputs, get_default_surfaces

FUEL_DENSITY = 803.0


def get_surface(is_symmetric):
    surface = get_default_surfaces()[0]
    surface["symmetry"] = is_symmetric
    surface["fuel_density"] = FUEL_DENSITY
    return surface


class Test(unittest.TestCase):
    def test_values(self):
        """
        Given a symmetric and a non-symmetric surface with the same fuel volumes and fuel burn,
        when the fuel volume delta is computed,
        then it is the total volume minus the volume of the fuel and reserves, which are halved for the symmetric case.
        """
        for is_symmetric in [True, False]:
            surface = get_surface(is_symmetric)
            prob = om.Problem(reports=False)
            prob.model.add_subsystem("comp", WingboxFuelVolDelta(surface=surface))
            prob.setup()
            prob.set_val("comp.fuel_vols", [1.0, 2.0, 3.0])
            prob.set_val("comp.fuelburn", 20000.0)
            prob.run_model()

            symmetry_factor = 0.5 if is_symmetric else 1.0
            expected = 6.0 - symmetry_factor * (20000.0 + surface["Wf_reserve"]) / FUEL_DENSITY
            assert_near_equal(prob.get_val("comp.fuel_vol_delta"), expected, 1e-12)

    @settings(max_examples=10, deadline=None)
    @given(seed=st.integers(min_value=0, max_value=2**32 - 1), is_symmetric=st.booleans())
    def test_partials_match_cs(self, seed, is_symmetric):
        """
        Given a symmetric or non-symmetric surface with random fuel volumes and fuel burn,
        when the partials of WingboxFuelVolDelta are checked against complex-step,
        then the constant analytic partials match.
        """
        surface = get_surface(is_symmetric)
        rng = np.random.default_rng(seed)
        ny = surface["mesh"].shape[1]
        input_values = {"fuel_vols": rng.uniform(0.1, 10.0, size=ny - 1), "fuelburn": rng.uniform(1e3, 1e5)}
        check_partials_at_inputs(WingboxFuelVolDelta(surface=surface), input_values)


if __name__ == "__main__":
    unittest.main()
