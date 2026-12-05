import unittest

from hypothesis import given, settings, strategies as st

from openaerostruct.aerodynamics.vortex_mesh import VortexMesh
from openaerostruct.utils.testing import (
    check_partials_at_inputs,
    run_test,
    get_default_surfaces,
    get_ground_effect_surfaces,
)

import numpy as np

np.set_printoptions(linewidth=200)


class Test(unittest.TestCase):
    def test(self):
        surfaces = get_default_surfaces()

        comp = VortexMesh(surfaces=surfaces)

        run_test(self, comp)

    def test_groundplane(self):
        surfaces = get_ground_effect_surfaces()

        comp = VortexMesh(surfaces=surfaces)

        run_test(self, comp, atol=1e6)

    def test_right_wing(self):
        surfaces = get_default_surfaces()

        # flip each surface to lie on right
        for surface in surfaces:
            surface["mesh"] = surface["mesh"][:, ::-1, :]
            surface["mesh"][:, :, 1] *= -1.0

        comp = VortexMesh(surfaces=surfaces)

        run_test(self, comp, atol=1e6)


class TestGroundEffectPartials(unittest.TestCase):
    @settings(max_examples=15, deadline=None)
    @given(
        alpha=st.floats(min_value=-0.5, max_value=0.5, allow_nan=False),
        height=st.floats(min_value=0.1, max_value=100.0, allow_nan=False),
        seed=st.integers(min_value=0, max_value=2**32 - 1),
        is_right_wing=st.booleans(),
    )
    def test_ground_effect_partials_match_cs(self, alpha, height, seed, is_right_wing):
        """
        Given a randomly perturbed symmetric left or right wing with ground effect, at arbitrary angle of attack and
        height above the ground,
        when the partials of VortexMesh are checked against complex-step,
        then the analytic partials with respect to the mesh, alpha and height_agl all match.
        """
        surfaces = get_ground_effect_surfaces()
        if is_right_wing:
            for surface in surfaces:
                surface["mesh"] = surface["mesh"][:, ::-1, :]
                surface["mesh"][:, :, 1] *= -1.0

        rng = np.random.default_rng(seed)
        input_values = {"alpha": alpha, "height_agl": height}
        for surface in surfaces:
            mesh = surface["mesh"]
            input_values[f"{surface['name']}_def_mesh"] = mesh + 0.1 * rng.normal(size=mesh.shape)

        check_partials_at_inputs(VortexMesh(surfaces=surfaces), input_values)


if __name__ == "__main__":
    unittest.main()
