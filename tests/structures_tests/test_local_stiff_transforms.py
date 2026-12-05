import unittest

import numpy as np
from hypothesis import given, settings, strategies as st
import openmdao.api as om

from openaerostruct.structures.local_stiff_permuted import LocalStiffPermuted, mtx
from openaerostruct.structures.local_stiff_transformed import LocalStiffTransformed
from openaerostruct.utils.testing import check_partials_at_inputs, get_default_surfaces


def _get_surface(num_y):
    """Get a default wing surface with the given number of spanwise nodes."""
    surface = get_default_surfaces()[0]
    surface["mesh"] = np.zeros((2, num_y, 3))
    return surface


class TestLocalStiffPermuted(unittest.TestCase):
    @settings(max_examples=10, deadline=None)
    @given(num_y=st.integers(min_value=2, max_value=6), seed=st.integers(min_value=0, max_value=2**32 - 1))
    def test_matches_permutation_matrix_product(self, num_y, seed):
        """
        Given random local stiffness matrices,
        when LocalStiffPermuted is run,
        then each output matrix is P^T K P, where P is the permutation matrix of the component.
        """
        local_stiff = np.random.default_rng(seed).normal(size=(num_y - 1, 12, 12))

        prob = om.Problem(reports=False)
        prob.model.add_subsystem("comp", LocalStiffPermuted(surface=_get_surface(num_y)))
        prob.setup()
        prob.set_val("comp.local_stiff", local_stiff)
        prob.run_model()

        np.testing.assert_allclose(
            prob.get_val("comp.local_stiff_permuted"), np.einsum("jl,ilm,mk->ijk", mtx.T, local_stiff, mtx)
        )

    @settings(max_examples=10, deadline=None)
    @given(num_y=st.integers(min_value=2, max_value=6), seed=st.integers(min_value=0, max_value=2**32 - 1))
    def test_partials_match_cs(self, num_y, seed):
        """Assert that the partials of LocalStiffPermuted match complex-step for random local stiffness matrices."""
        local_stiff = np.random.default_rng(seed).normal(size=(num_y - 1, 12, 12))
        check_partials_at_inputs(LocalStiffPermuted(surface=_get_surface(num_y)), {"local_stiff": local_stiff})


class TestLocalStiffTransformed(unittest.TestCase):
    @settings(max_examples=10, deadline=None)
    @given(num_y=st.integers(min_value=2, max_value=6), seed=st.integers(min_value=0, max_value=2**32 - 1))
    def test_partials_match_cs(self, num_y, seed):
        """
        Given random transformation and permuted local stiffness matrices,
        when the partials of LocalStiffTransformed are checked against complex-step,
        then they match with respect to both inputs.
        """
        rng = np.random.default_rng(seed)
        input_values = {
            "transform": rng.normal(size=(num_y - 1, 12, 12)),
            "local_stiff_permuted": rng.normal(size=(num_y - 1, 12, 12)),
        }
        check_partials_at_inputs(LocalStiffTransformed(surface=_get_surface(num_y)), input_values, rtol=1e-9)


if __name__ == "__main__":
    unittest.main()
