import unittest

import numpy as np
from hypothesis import given, settings, strategies as st
import openmdao.api as om
from openmdao.utils.assert_utils import assert_check_partials

from openaerostruct.aerodynamics.eval_mtx import (
    EvalVelMtx,
    EvalVelMtxFromMesh,
    add_eval_vel_mtx_from_mesh,
    is_half_vortex_mesh_input,
)
from openaerostruct.aerodynamics.get_vectors import GetVectors
from openaerostruct.aerodynamics.vortex_mesh import VortexMesh
from openaerostruct.utils.testing import (
    check_partials_at_inputs,
    run_test,
    get_default_surfaces,
    get_ground_effect_surfaces,
)

NUM_EVAL_POINTS = 3


def _get_lattice_and_eval_points(surface, rng):
    """
    Build a randomly perturbed regular vortex lattice for a surface, and random evaluation points.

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
    return lattice, eval_points


def _get_vectors(surface, rng):
    """
    Build a vectors input for a surface, from random evaluation points to a regular vortex lattice.
    """
    lattice, eval_points = _get_lattice_and_eval_points(surface, rng)
    return eval_points[:, np.newaxis, np.newaxis, :] - lattice[np.newaxis, :, :, :]


def _get_surfaces(is_ground_effect, is_right_wing):
    """
    Get the default (symmetric and non-symmetric) or ground effect test surfaces, optionally flipped to the right.
    """
    surfaces = get_ground_effect_surfaces() if is_ground_effect else get_default_surfaces()
    if is_right_wing:
        for surface in surfaces:
            surface["mesh"] = surface["mesh"][:, ::-1, :]
            surface["mesh"][:, :, 1] *= -1.0
    return surfaces


def _get_mesh_inputs(surfaces, seed):
    """
    Get random EvalVelMtxFromMesh vortex mesh inputs for each surface, and evaluation points shared by all of them.

    For symmetric surfaces without ground effect, the vortex mesh input is only the real half of the vortex mesh.
    """
    rng = np.random.default_rng(seed)
    input_values = {}
    for surface in surfaces:
        lattice, input_values["test_name"] = _get_lattice_and_eval_points(surface, rng)
        if is_half_vortex_mesh_input(surface):
            lattice = lattice[:, : surface["mesh"].shape[1], :]
        input_values[f"{surface['name']}_vortex_mesh"] = lattice
    return input_values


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


class TestEvalVelMtxFromMesh(unittest.TestCase):
    @settings(max_examples=10, deadline=None)
    @given(
        alpha=st.floats(min_value=-20.0, max_value=20.0, allow_nan=False),
        seed=st.integers(min_value=0, max_value=2**32 - 1),
        is_ground_effect=st.booleans(),
        is_right_wing=st.booleans(),
    )
    def test_matches_get_vectors_and_eval_vel_mtx(self, alpha, seed, is_ground_effect, is_right_wing):
        """
        Given symmetric (left or right, with or without ground effect) and non-symmetric surfaces with randomly
        deformed meshes, random evaluation points, and an arbitrary angle of attack,
        when the vel_mtx outputs are computed from the VortexMesh outputs by EvalVelMtxFromMesh (added with
        add_eval_vel_mtx_from_mesh) and by a GetVectors component followed by an EvalVelMtx component,
        then the two agree.
        """
        surfaces = _get_surfaces(is_ground_effect, is_right_wing)
        rng = np.random.default_rng(seed)
        eval_points = rng.uniform(-3.0, 3.0, size=(NUM_EVAL_POINTS, 3))
        eval_points[:, 2] = rng.uniform(0.5, 1.5, size=NUM_EVAL_POINTS)
        def_meshes = {
            surface["name"]: surface["mesh"] + 0.01 * rng.normal(size=surface["mesh"].shape) for surface in surfaces
        }

        fused_prob = om.Problem()
        separate_prob = om.Problem()
        for prob in [fused_prob, separate_prob]:
            prob.model.add_subsystem("vortex_mesh", VortexMesh(surfaces=surfaces), promotes=["*"])
        add_eval_vel_mtx_from_mesh(
            fused_prob.model, "vel_mtx", surfaces, NUM_EVAL_POINTS, "test_name", promotes_inputs=["alpha", "test_name"]
        )
        separate_prob.model.add_subsystem(
            "vectors",
            GetVectors(surfaces=surfaces, num_eval_points=NUM_EVAL_POINTS, eval_name="test_name"),
            promotes=["*"],
        )
        separate_prob.model.add_subsystem(
            "vel_mtx",
            EvalVelMtx(surfaces=surfaces, num_eval_points=NUM_EVAL_POINTS, eval_name="test_name"),
            promotes=["*"],
        )

        for prob in [fused_prob, separate_prob]:
            # VortexMesh (with ground effect) takes alpha in radians and the vel_mtx components take it in degrees
            prob.model.set_input_defaults("alpha", val=alpha, units="deg")
            prob.setup()
            prob.set_val("alpha", alpha, units="deg")
            prob.set_val("test_name", eval_points)
            if is_ground_effect:
                prob.set_val("height_agl", 10.0)
            for name, def_mesh in def_meshes.items():
                prob.set_val(f"{name}_def_mesh", def_mesh)
            prob.run_model()

        for surface in surfaces:
            vel_mtx_name = f"{surface['name']}_test_name_vel_mtx"
            np.testing.assert_allclose(
                fused_prob.get_val(vel_mtx_name), separate_prob.get_val(vel_mtx_name), rtol=1e-12, atol=1e-14
            )

    @settings(max_examples=15, deadline=None)
    @given(
        alpha=st.floats(min_value=-20.0, max_value=20.0, allow_nan=False),
        seed=st.integers(min_value=0, max_value=2**32 - 1),
        is_ground_effect=st.booleans(),
        is_right_wing=st.booleans(),
    )
    def test_partials_match_cs(self, alpha, seed, is_ground_effect, is_right_wing):
        """
        Given symmetric (left or right, with or without ground effect) and non-symmetric surfaces, random vortex meshes
        and evaluation points, and an arbitrary angle of attack,
        when the partials of EvalVelMtxFromMesh are checked against complex-step,
        then the analytic partials with respect to alpha, the vortex meshes and the evaluation points all match.
        """
        surfaces = _get_surfaces(is_ground_effect, is_right_wing)
        input_values = _get_mesh_inputs(surfaces, seed)
        input_values["alpha"] = alpha

        comp = EvalVelMtxFromMesh(surfaces=surfaces, num_eval_points=NUM_EVAL_POINTS, eval_name="test_name")
        check_partials_at_inputs(comp, input_values, atol=1e-9, rtol=1e-8)


if __name__ == "__main__":
    unittest.main()
