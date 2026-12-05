import unittest
import numpy as np
from hypothesis import given, settings, strategies as st

import openmdao.api as om
from openaerostruct.structures.wingbox_geometry import WingboxGeometry
from openaerostruct.meshing.mesh_generator import generate_mesh
from openaerostruct.utils.testing import check_partials_at_inputs, run_test, get_default_surfaces


class Test(unittest.TestCase):
    def test(self):
        surface = get_default_surfaces()[0]

        surface["data_x_upper"] = np.array(
            [
                0.1,
                0.11,
                0.12,
                0.13,
                0.14,
                0.15,
                0.16,
                0.17,
                0.18,
                0.19,
                0.2,
                0.21,
                0.22,
                0.23,
                0.24,
                0.25,
                0.26,
                0.27,
                0.28,
                0.29,
                0.3,
                0.31,
                0.32,
                0.33,
                0.34,
                0.35,
                0.36,
                0.37,
                0.38,
                0.39,
                0.4,
                0.41,
                0.42,
                0.43,
                0.44,
                0.45,
                0.46,
                0.47,
                0.48,
                0.49,
                0.5,
                0.51,
                0.52,
                0.53,
                0.54,
                0.55,
                0.56,
                0.57,
                0.58,
                0.59,
                0.6,
            ],
            dtype="complex128",
        )

        surface["data_x_lower"] = np.array(
            [
                0.1,
                0.11,
                0.12,
                0.13,
                0.14,
                0.15,
                0.16,
                0.17,
                0.18,
                0.19,
                0.2,
                0.21,
                0.22,
                0.23,
                0.24,
                0.25,
                0.26,
                0.27,
                0.28,
                0.29,
                0.3,
                0.31,
                0.32,
                0.33,
                0.34,
                0.35,
                0.36,
                0.37,
                0.38,
                0.39,
                0.4,
                0.41,
                0.42,
                0.43,
                0.44,
                0.45,
                0.46,
                0.47,
                0.48,
                0.49,
                0.5,
                0.51,
                0.52,
                0.53,
                0.54,
                0.55,
                0.56,
                0.57,
                0.58,
                0.59,
                0.6,
            ],
            dtype="complex128",
        )
        surface["data_y_upper"] = np.array(
            [
                0.0447,
                0.046,
                0.0472,
                0.0484,
                0.0495,
                0.0505,
                0.0514,
                0.0523,
                0.0531,
                0.0538,
                0.0545,
                0.0551,
                0.0557,
                0.0563,
                0.0568,
                0.0573,
                0.0577,
                0.0581,
                0.0585,
                0.0588,
                0.0591,
                0.0593,
                0.0595,
                0.0597,
                0.0599,
                0.06,
                0.0601,
                0.0602,
                0.0602,
                0.0602,
                0.0602,
                0.0602,
                0.0601,
                0.06,
                0.0599,
                0.0598,
                0.0596,
                0.0594,
                0.0592,
                0.0589,
                0.0586,
                0.0583,
                0.058,
                0.0576,
                0.0572,
                0.0568,
                0.0563,
                0.0558,
                0.0553,
                0.0547,
                0.0541,
            ],
            dtype="complex128",
        )
        surface["data_y_lower"] = np.array(
            [
                -0.0447,
                -0.046,
                -0.0473,
                -0.0485,
                -0.0496,
                -0.0506,
                -0.0515,
                -0.0524,
                -0.0532,
                -0.054,
                -0.0547,
                -0.0554,
                -0.056,
                -0.0565,
                -0.057,
                -0.0575,
                -0.0579,
                -0.0583,
                -0.0586,
                -0.0589,
                -0.0592,
                -0.0594,
                -0.0595,
                -0.0596,
                -0.0597,
                -0.0598,
                -0.0598,
                -0.0598,
                -0.0598,
                -0.0597,
                -0.0596,
                -0.0594,
                -0.0592,
                -0.0589,
                -0.0586,
                -0.0582,
                -0.0578,
                -0.0573,
                -0.0567,
                -0.0561,
                -0.0554,
                -0.0546,
                -0.0538,
                -0.0529,
                -0.0519,
                -0.0509,
                -0.0497,
                -0.0485,
                -0.0472,
                -0.0458,
                -0.0444,
            ],
            dtype="complex128",
        )

        # The twist angle is not differentiable at exactly zero twist, so twist the (untwisted) CRM mesh by lowering
        # its trailing edge
        mesh = surface["mesh"].copy()
        mesh[-1, :, 2] -= 0.1 * (mesh[-1, :, 0] - mesh[0, :, 0])
        surface["mesh"] = mesh

        comp = WingboxGeometry(surface=surface)

        group = om.Group()

        indep_var_comp = om.IndepVarComp()

        indep_var_comp.add_output("mesh", val=surface["mesh"], units="m")

        group.add_subsystem("indep_var_comp", indep_var_comp, promotes=["*"])
        group.add_subsystem("wingbox_geometry", comp, promotes=["*"])

        run_test(self, group, complex_flag=True)

    @settings(max_examples=20, deadline=None)
    @given(
        seed=st.integers(min_value=0, max_value=2**32 - 1),
        num_x=st.integers(min_value=2, max_value=4),
        num_y=st.sampled_from([3, 5, 7]),
    )
    def test_partials_match_cs(self, seed, num_x, num_y):
        """
        Given a randomly swept, twisted and dihedraled rectangular wing mesh of varying size,
        when the partials of WingboxGeometry are checked against complex-step,
        then the analytic partials of the chords and twists with respect to the mesh match.
        """
        rng = np.random.default_rng(seed)
        mesh = generate_mesh({"num_y": num_y, "num_x": num_x, "wing_type": "rect", "symmetry": True})
        ny = mesh.shape[1]
        mesh[:, :, 0] += rng.uniform(-0.5, 0.5, size=ny)  # sweep
        mesh[:, :, 2] += rng.uniform(-0.3, 0.3, size=ny)  # dihedral
        # twist, of either sign, about the leading edge
        twist = rng.choice([-1.0, 1.0], size=ny) * rng.uniform(0.01, 0.2, size=ny)
        mesh[:, :, 2] -= (mesh[:, :, 0] - mesh[0, :, 0]) * np.tan(twist)
        mesh += 0.01 * rng.normal(size=mesh.shape)

        surface = get_default_surfaces()[0]
        surface["mesh"] = mesh
        surface["data_x_upper"] = np.array([0.1, 0.6])
        surface["data_y_upper"] = np.array([0.0447, 0.0541])
        surface["data_y_lower"] = np.array([-0.0447, -0.0444])

        check_partials_at_inputs(WingboxGeometry(surface=surface), {"mesh": mesh})

    def test_outputs_match_original_formula(self):
        """
        Assert that the vectorized outputs match the original element-by-element arccos formulation for a swept,
        twisted wing with dihedral.
        """
        rng = np.random.default_rng(0)
        mesh = generate_mesh({"num_y": 7, "num_x": 3, "wing_type": "rect", "symmetry": True})
        ny = mesh.shape[1]
        mesh[:, :, 0] += rng.uniform(-0.5, 0.5, size=ny)
        mesh[:, :, 2] += rng.uniform(-0.3, 0.3, size=ny)
        mesh[-1, :, 2] -= rng.uniform(-0.2, 0.2, size=ny)

        surface = get_default_surfaces()[0]
        surface["mesh"] = mesh
        surface["data_x_upper"] = np.array([0.1, 0.6])
        surface["data_y_upper"] = np.array([0.0447, 0.0541])
        surface["data_y_lower"] = np.array([-0.0447, -0.0444])

        prob = om.Problem(reports=False)
        prob.model.add_subsystem("comp", WingboxGeometry(surface=surface))
        prob.setup()
        prob.set_val("comp.mesh", mesh)
        prob.run_model()

        # The original element-by-element formulation
        heights = surface["data_y_upper"] - surface["data_y_lower"]
        w = (surface["data_x_upper"][0] * heights[0] + surface["data_x_upper"][-1] * heights[-1]) / np.sum(heights)
        nodes = (1 - w) * mesh[0] + w * mesh[-1]
        chord_vectors = mesh[-1] - mesh[0]
        chords = np.linalg.norm(chord_vectors, axis=1)
        streamwise_chords = 0.5 * (chords[:-1] + chords[1:])
        fem_chords = np.zeros(ny - 1)
        fem_twists = np.zeros(ny - 1)
        twists = np.arccos(np.linalg.norm(chord_vectors[:, :2], axis=1) / chords)
        for ielem in range(ny - 1):
            elem_vec = nodes[ielem + 1] - nodes[ielem]
            cos_sweep = np.linalg.norm(elem_vec[1:]) / np.linalg.norm(elem_vec)
            fem_chords[ielem] = streamwise_chords[ielem] * cos_sweep
            fem_twists[ielem] = (twists[ielem] + twists[ielem + 1]) / 2 * streamwise_chords[ielem] / fem_chords[ielem]

        np.testing.assert_allclose(prob.get_val("comp.streamwise_chords"), streamwise_chords, rtol=1e-12)
        np.testing.assert_allclose(prob.get_val("comp.fem_chords"), fem_chords, rtol=1e-12)
        np.testing.assert_allclose(prob.get_val("comp.fem_twists"), fem_twists, rtol=1e-9)

    def test_zero_twist_derivative(self):
        """
        Given an untwisted mesh, where the twist angle has a kink,
        when the partials of WingboxGeometry are computed,
        then they are finite and the derivative of the twist with respect to the trailing edge z coordinate is the
        symmetric subgradient, zero.
        """
        mesh = generate_mesh({"num_y": 5, "num_x": 2, "wing_type": "rect", "symmetry": True})
        surface = get_default_surfaces()[0]
        surface["mesh"] = mesh
        surface["data_x_upper"] = np.array([0.1, 0.6])
        surface["data_y_upper"] = np.array([0.0447, 0.0541])
        surface["data_y_lower"] = np.array([-0.0447, -0.0444])

        prob = om.Problem(reports=False)
        prob.model.add_subsystem("comp", WingboxGeometry(surface=surface), promotes=["*"])
        prob.setup()
        prob.set_val("mesh", mesh)
        prob.run_model()
        totals = prob.compute_totals(of=["fem_twists"], wrt=["mesh"])["fem_twists", "mesh"]

        self.assertTrue(np.all(np.isfinite(totals)))
        dtwists_dte_z = totals.reshape((-1,) + mesh.shape)[:, -1, :, 2]
        np.testing.assert_array_equal(dtwists_dte_z, 0.0)


if __name__ == "__main__":
    unittest.main()
