import unittest

import numpy as np
from hypothesis import given, settings, strategies as st
import openmdao.api as om
from openmdao.utils.assert_utils import assert_check_partials

from unittest import mock

from openaerostruct.aerodynamics import eval_mtx
from openaerostruct.aerodynamics.eval_mtx import EvalVelMtx
from openaerostruct.utils.testing import (
    check_partials_at_inputs,
    run_test,
    get_default_surfaces,
    get_ground_effect_surfaces,
)

NUM_EVAL_POINTS = 3


def _get_vectors(surface, rng):
    """
    Build a vectors input for a surface, from random evaluation points to a regular vortex lattice.

    The evaluation points are offset from the lattice plane so that the induced velocity kernels are not singular.
    """
    nx = surface["mesh"].shape[0]
    ny = surface["mesh"].shape[1]
    nx_actual = 2 * nx if surface.get("groundplane", False) else nx
    ny_actual = 2 * ny - 1 if surface["symmetry"] else ny

    lattice = np.zeros((nx_actual, ny_actual, 3))
    lattice[:, :, 0] = np.linspace(0.0, 2.0, nx_actual)[:, np.newaxis]
    lattice[:, :, 1] = np.linspace(-5.0, 5.0, ny_actual)[np.newaxis, :]
    lattice += 0.05 * rng.normal(size=lattice.shape)
    eval_points = rng.uniform(-3.0, 3.0, size=(NUM_EVAL_POINTS, 3))
    eval_points[:, 2] = rng.uniform(0.5, 1.5, size=NUM_EVAL_POINTS)
    return eval_points[:, np.newaxis, np.newaxis, :] - lattice[np.newaxis, :, :, :]


class Test(unittest.TestCase):
    def test(self):
        surfaces = get_default_surfaces()

        comp = EvalVelMtx(surfaces=surfaces, num_eval_points=2, eval_name="test_name")

        run_test(self, comp, complex_flag=True)

    def test_assembled_jac(self):
        surfaces = get_default_surfaces()

        comp = EvalVelMtx(surfaces=surfaces, num_eval_points=2, eval_name="test_name")

        prob = om.Problem()
        prob.model.add_subsystem("comp", comp)

        prob.model.linear_solver = om.DirectSolver(assemble_jac=True)
        prob.model.options["assembled_jac_type"] = "csc"

        prob.setup(force_alloc_complex=True)

        prob.run_model()

        data = prob.check_partials(compact_print=True, out_stream=None, method="cs", step=1e-40)
        assert_check_partials(data, atol=1e20, rtol=1e-6)


class TestAnalyticPartials(unittest.TestCase):
    @settings(max_examples=15, deadline=None)
    @given(
        alpha=st.floats(min_value=-20.0, max_value=20.0, allow_nan=False),
        seed=st.integers(min_value=0, max_value=2**32 - 1),
        is_ground_effect=st.booleans(),
        is_right_wing=st.booleans(),
    )
    def test_partials_match_cs(self, alpha, seed, is_ground_effect, is_right_wing):
        """
        Given symmetric (left or right, with or without ground effect) and non-symmetric surfaces, an arbitrary angle
        of attack in degrees, and random evaluation points,
        when the partials of EvalVelMtx are checked against complex-step,
        then the analytic partials with respect to alpha and the vectors all match.
        """
        surfaces = get_ground_effect_surfaces() if is_ground_effect else get_default_surfaces()
        if is_right_wing:
            for surface in surfaces:
                surface["mesh"] = surface["mesh"][:, ::-1, :]
                surface["mesh"][:, :, 1] *= -1.0

        rng = np.random.default_rng(seed)
        input_values = {"alpha": alpha}
        for surface in surfaces:
            input_values[f"{surface['name']}_test_name_vectors"] = _get_vectors(surface, rng)

        comp = EvalVelMtx(surfaces=surfaces, num_eval_points=NUM_EVAL_POINTS, eval_name="test_name")
        check_partials_at_inputs(comp, input_values, atol=1e-9, rtol=1e-8)

    @settings(max_examples=5, deadline=None)
    @given(
        seed=st.integers(min_value=0, max_value=2**32 - 1),
        is_ground_effect=st.booleans(),
        is_right_wing=st.booleans(),
    )
    def test_partials_match_cs_without_sparse_subjacs(self, seed, is_ground_effect, is_right_wing):
        """
        Given an OpenMDAO version without scipy sparse subjacobians, so that the vectors partials are declared with
        rows and cols,
        when the partials of EvalVelMtx are checked against complex-step,
        then they match for symmetric (left or right, with or without ground effect) and non-symmetric surfaces.
        """
        surfaces = get_ground_effect_surfaces() if is_ground_effect else get_default_surfaces()
        if is_right_wing:
            for surface in surfaces:
                surface["mesh"] = surface["mesh"][:, ::-1, :]
                surface["mesh"][:, :, 1] *= -1.0

        rng = np.random.default_rng(seed)
        input_values = {"alpha": 3.0}
        for surface in surfaces:
            input_values[f"{surface['name']}_test_name_vectors"] = _get_vectors(surface, rng)

        with mock.patch.object(eval_mtx, "IS_SPARSE_SUBJAC_SUPPORTED", False):
            comp = EvalVelMtx(surfaces=surfaces, num_eval_points=NUM_EVAL_POINTS, eval_name="test_name")
            check_partials_at_inputs(comp, input_values, atol=1e-9, rtol=1e-8)


class GroundEffectTest(unittest.TestCase):
    def test(self):
        surfaces = get_ground_effect_surfaces()

        comp = EvalVelMtx(surfaces=surfaces, num_eval_points=2, eval_name="test_name")

        run_test(self, comp, complex_flag=True)

    def test_assembled_jac(self):
        surfaces = get_ground_effect_surfaces()

        comp = EvalVelMtx(surfaces=surfaces, num_eval_points=2, eval_name="test_name")

        prob = om.Problem()
        prob.model.add_subsystem("comp", comp)

        prob.model.linear_solver = om.DirectSolver(assemble_jac=True)
        prob.model.options["assembled_jac_type"] = "csc"

        prob.setup(force_alloc_complex=True)

        prob.run_model()

        data = prob.check_partials(compact_print=True, out_stream=None, method="cs", step=1e-40)
        assert_check_partials(data, atol=1e20, rtol=1e-6)


class TestRightWing(unittest.TestCase):
    def test(self):
        surfaces = get_default_surfaces()

        # flip each surface to lie on right
        for surface in surfaces:
            surface["mesh"] = surface["mesh"][:, ::-1, :]
            surface["mesh"][:, :, 1] *= -1.0

        comp = EvalVelMtx(surfaces=surfaces, num_eval_points=2, eval_name="test_name")

        run_test(self, comp, complex_flag=True)

    def test_assembled_jac(self):
        surfaces = get_default_surfaces()

        # flip each surface to lie on right
        for surface in surfaces:
            surface["mesh"] = surface["mesh"][:, ::-1, :]
            surface["mesh"][:, :, 1] *= -1.0

        comp = EvalVelMtx(surfaces=surfaces, num_eval_points=2, eval_name="test_name")

        prob = om.Problem()
        prob.model.add_subsystem("comp", comp)

        prob.model.linear_solver = om.DirectSolver(assemble_jac=True)
        prob.model.options["assembled_jac_type"] = "csc"

        prob.setup(force_alloc_complex=True)

        prob.run_model()

        data = prob.check_partials(compact_print=True, out_stream=None, method="cs", step=1e-40)
        assert_check_partials(data, atol=1e20, rtol=1e-6)


if __name__ == "__main__":
    unittest.main()
