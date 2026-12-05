import unittest

import numpy as np
from hypothesis import given, settings, strategies as st
import openmdao.api as om

from openaerostruct.aerodynamics.eval_mtx import (
    EvalVelocitiesFromMesh,
    VLMMtxRHSFromMesh,
    add_eval_vel_mtx_from_mesh,
    add_eval_velocities_from_mesh,
    add_vlm_mtx_rhs_from_mesh,
    get_half_vortex_mesh_src_indices,
    is_half_vortex_mesh_input,
)
from openaerostruct.aerodynamics.eval_velocities import EvalVelocities
from openaerostruct.aerodynamics.mtx_rhs import VLMMtxRHSComp
from openaerostruct.aerodynamics.vortex_mesh import VortexMesh
from openaerostruct.utils.testing import check_partials_at_inputs, get_default_surfaces, get_ground_effect_surfaces

HEIGHT_AGL = 10.0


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


def _get_system_size(surfaces):
    """Get the total number of panels of the surfaces."""
    return sum((surface["mesh"].shape[0] - 1) * (surface["mesh"].shape[1] - 1) for surface in surfaces)


def _get_random_inputs(surfaces, rng):
    """
    Get random deformed meshes, evaluation points, freestream velocities, normals and circulations for the surfaces.

    The evaluation points are offset from the plane of the meshes so that the induced velocity kernels are not
    singular.
    """
    system_size = _get_system_size(surfaces)
    eval_points = rng.uniform(-3.0, 3.0, size=(system_size, 3))
    eval_points[:, 2] = rng.uniform(0.5, 1.5, size=system_size)
    values = {
        "eval_points": eval_points,
        "freestream_velocities": rng.normal(size=(system_size, 3)),
        "circulations": rng.normal(size=system_size),
    }
    for surface in surfaces:
        name = surface["name"]
        values[f"{name}_def_mesh"] = surface["mesh"] + 0.01 * rng.normal(size=surface["mesh"].shape)
        values[f"{name}_normals"] = rng.normal(size=(surface["mesh"].shape[0] - 1, surface["mesh"].shape[1] - 1, 3))
    return values


def _get_vortex_mesh_inputs(surfaces, values, alpha):
    """
    Get the vortex mesh inputs of the fused AIC components by running VortexMesh on the deformed meshes.
    """
    prob = om.Problem(reports=False)
    prob.model.add_subsystem("vortex_mesh", VortexMesh(surfaces=surfaces), promotes=["*"])
    prob.setup()
    for surface in surfaces:
        prob.set_val(f"{surface['name']}_def_mesh", values[f"{surface['name']}_def_mesh"])
    if surfaces[0].get("groundplane", False):
        prob.set_val("alpha", alpha, units="deg")
        prob.set_val("height_agl", HEIGHT_AGL)
    prob.run_model()

    vortex_meshes = {}
    for surface in surfaces:
        mesh_name = f"{surface['name']}_vortex_mesh"
        vortex_mesh = prob.get_val(mesh_name)
        if is_half_vortex_mesh_input(surface):
            vortex_mesh = vortex_mesh[get_half_vortex_mesh_src_indices(surface)]
        vortex_meshes[mesh_name] = vortex_mesh
    return vortex_meshes


def _run_problem(model, surfaces, values, alpha, eval_name, input_names):
    """
    Set up and run a problem whose model starts from VortexMesh, with the given random inputs.

    The deformed meshes, evaluation points and alpha are always set, along with the values of input_names.
    """
    prob = om.Problem(model, reports=False)
    # VortexMesh (with ground effect) takes alpha in radians and the AIC components take it in degrees
    prob.model.set_input_defaults("alpha", val=alpha, units="deg")
    prob.setup()
    prob.set_val(eval_name, values["eval_points"])
    if surfaces[0].get("groundplane", False):
        prob.set_val("height_agl", HEIGHT_AGL)
    for input_name in input_names:
        prob.set_val(input_name, values[input_name])
    for surface in surfaces:
        prob.set_val(f"{surface['name']}_def_mesh", values[f"{surface['name']}_def_mesh"])
    prob.run_model()
    return prob


SURFACE_STRATEGIES = {
    "alpha": st.floats(min_value=-20.0, max_value=20.0, allow_nan=False),
    "seed": st.integers(min_value=0, max_value=2**32 - 1),
    "is_ground_effect": st.booleans(),
    "is_right_wing": st.booleans(),
}


class TestVLMMtxRHSFromMesh(unittest.TestCase):
    @settings(max_examples=10, deadline=None)
    @given(**SURFACE_STRATEGIES)
    def test_matches_eval_vel_mtx_and_mtx_rhs(self, alpha, seed, is_ground_effect, is_right_wing):
        """
        Given symmetric (left or right, with or without ground effect) and non-symmetric surfaces with randomly
        deformed meshes, random collocation points, freestream velocities and normals, and an arbitrary angle of attack,
        when the AIC matrix and right-hand side are computed from the VortexMesh outputs by VLMMtxRHSFromMesh and by an
        EvalVelMtxFromMesh component followed by a VLMMtxRHSComp component,
        then the two agree.
        """
        surfaces = _get_surfaces(is_ground_effect, is_right_wing)
        values = _get_random_inputs(surfaces, np.random.default_rng(seed))
        system_size = _get_system_size(surfaces)

        fused_model = om.Group()
        fused_model.add_subsystem("vortex_mesh", VortexMesh(surfaces=surfaces), promotes=["*"])
        add_vlm_mtx_rhs_from_mesh(
            fused_model, "mtx_rhs", surfaces, ["alpha", "coll_pts", "freestream_velocities", "*_normals"]
        )

        separate_model = om.Group()
        separate_model.add_subsystem("vortex_mesh", VortexMesh(surfaces=surfaces), promotes=["*"])
        add_eval_vel_mtx_from_mesh(separate_model, "mtx_assy", surfaces, system_size, "coll_pts", ["alpha", "coll_pts"])
        separate_model.add_subsystem("mtx_rhs", VLMMtxRHSComp(surfaces=surfaces), promotes=["*"])

        input_names = ["freestream_velocities"] + [f"{surface['name']}_normals" for surface in surfaces]
        fused_prob = _run_problem(fused_model, surfaces, values, alpha, "coll_pts", input_names)
        separate_prob = _run_problem(separate_model, surfaces, values, alpha, "coll_pts", input_names)

        for output_name in ["mtx", "rhs"]:
            np.testing.assert_allclose(
                fused_prob.get_val(output_name), separate_prob.get_val(output_name), rtol=1e-12, atol=1e-14
            )

    @settings(max_examples=15, deadline=None)
    @given(**SURFACE_STRATEGIES)
    def test_partials_match_cs(self, alpha, seed, is_ground_effect, is_right_wing):
        """
        Given symmetric (left or right, with or without ground effect) and non-symmetric surfaces with random vortex
        meshes, collocation points, freestream velocities and normals, and an arbitrary angle of attack,
        when the partials of VLMMtxRHSFromMesh are checked against complex-step,
        then they match for all inputs.
        """
        surfaces = _get_surfaces(is_ground_effect, is_right_wing)
        values = _get_random_inputs(surfaces, np.random.default_rng(seed))
        input_values = _get_vortex_mesh_inputs(surfaces, values, alpha)
        input_values.update(
            {
                "alpha": alpha,
                "coll_pts": values["eval_points"],
                "freestream_velocities": values["freestream_velocities"],
            }
        )
        for surface in surfaces:
            input_values[f"{surface['name']}_normals"] = values[f"{surface['name']}_normals"]

        check_partials_at_inputs(VLMMtxRHSFromMesh(surfaces=surfaces), input_values, atol=1e-9, rtol=1e-8)


class TestEvalVelocitiesFromMesh(unittest.TestCase):
    @settings(max_examples=10, deadline=None)
    @given(**SURFACE_STRATEGIES)
    def test_matches_eval_vel_mtx_and_eval_velocities(self, alpha, seed, is_ground_effect, is_right_wing):
        """
        Given symmetric (left or right, with or without ground effect) and non-symmetric surfaces with randomly
        deformed meshes, random force points, freestream velocities and circulations, and an arbitrary angle of attack,
        when the force point velocities are computed from the VortexMesh outputs by EvalVelocitiesFromMesh and by an
        EvalVelMtxFromMesh component followed by an EvalVelocities component,
        then the two agree.
        """
        surfaces = _get_surfaces(is_ground_effect, is_right_wing)
        values = _get_random_inputs(surfaces, np.random.default_rng(seed))
        system_size = _get_system_size(surfaces)

        fused_model = om.Group()
        fused_model.add_subsystem("vortex_mesh", VortexMesh(surfaces=surfaces), promotes=["*"])
        add_eval_velocities_from_mesh(
            fused_model, "eval_velocities", surfaces, ["alpha", "force_pts", "freestream_velocities", "circulations"]
        )

        separate_model = om.Group()
        separate_model.add_subsystem("vortex_mesh", VortexMesh(surfaces=surfaces), promotes=["*"])
        add_eval_vel_mtx_from_mesh(
            separate_model, "mtx_assy_forces", surfaces, system_size, "force_pts", ["alpha", "force_pts"]
        )
        separate_model.add_subsystem(
            "eval_velocities",
            EvalVelocities(surfaces=surfaces, num_eval_points=system_size, eval_name="force_pts"),
            promotes=["*"],
        )

        input_names = ["freestream_velocities", "circulations"]
        fused_prob = _run_problem(fused_model, surfaces, values, alpha, "force_pts", input_names)
        separate_prob = _run_problem(separate_model, surfaces, values, alpha, "force_pts", input_names)

        np.testing.assert_allclose(
            fused_prob.get_val("force_pts_velocities"),
            separate_prob.get_val("force_pts_velocities"),
            rtol=1e-12,
            atol=1e-14,
        )

    @settings(max_examples=15, deadline=None)
    @given(**SURFACE_STRATEGIES)
    def test_partials_match_cs(self, alpha, seed, is_ground_effect, is_right_wing):
        """
        Given symmetric (left or right, with or without ground effect) and non-symmetric surfaces with random vortex
        meshes, force points, freestream velocities and circulations, and an arbitrary angle of attack,
        when the partials of EvalVelocitiesFromMesh are checked against complex-step,
        then they match for all inputs.
        """
        surfaces = _get_surfaces(is_ground_effect, is_right_wing)
        values = _get_random_inputs(surfaces, np.random.default_rng(seed))
        input_values = _get_vortex_mesh_inputs(surfaces, values, alpha)
        input_values.update(
            {
                "alpha": alpha,
                "force_pts": values["eval_points"],
                "freestream_velocities": values["freestream_velocities"],
                "circulations": values["circulations"],
            }
        )

        check_partials_at_inputs(EvalVelocitiesFromMesh(surfaces=surfaces), input_values, atol=1e-9, rtol=1e-8)


if __name__ == "__main__":
    unittest.main()
