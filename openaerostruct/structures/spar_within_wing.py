import numpy as np

import openmdao.api as om
from openaerostruct.structures.utils import radii


class SparWithinWing(om.ExplicitComponent):
    """
    Create a constraint to see if the spar is within the wing.
    This is based on the wing's t/c and the spar radius.

    .. warning::
        This component has not been extensively tested.
        It may require additional coding to work as intended.

    Parameters
    ----------
    mesh[nx, ny, 3] : numpy array
        Array defining the nodal points of the lifting surface.
    radius[ny-1] : numpy array
        Radius of each element of the FEM spar.
    t_over_c[ny-1] : numpy array
        The streamwise thickness-to-chord ratio of each VLM panel.

    Returns
    -------
    spar_within_wing[ny-1] : numpy array
        If all the values are negative, each element is within the wing,
        based on the surface's t_over_c value and the current chord.
        Set a constraint with
        `OASProblem.add_constraint('spar_within_wing', upper=0.)`
    """

    def initialize(self):
        self.options.declare("surface", types=dict)

    def setup(self):
        self.surface = surface = self.options["surface"]

        self.ny = surface["mesh"].shape[1]
        nx = surface["mesh"].shape[0]

        self.add_input("mesh", val=np.zeros((nx, self.ny, 3)), units="m")
        self.add_input("radius", val=np.zeros((self.ny - 1)), units="m")
        self.add_input("t_over_c", val=np.zeros((self.ny - 1)))
        self.add_output("spar_within_wing", val=np.zeros((self.ny - 1)), units="m")

        arange = np.arange(self.ny - 1)
        self.declare_partials("spar_within_wing", "radius", rows=arange, cols=arange, val=1.0)
        self.declare_partials("spar_within_wing", "t_over_c", rows=arange, cols=arange)

        # Each element's maximum radius depends on the chords at its two nodes, which in turn depend on the leading
        # and trailing edge points of the mesh at those nodes.
        mesh_indices = np.arange(nx * self.ny * 3).reshape((nx, self.ny, 3))
        cols = np.stack(
            [mesh_indices[0, :-1], mesh_indices[0, 1:], mesh_indices[-1, :-1], mesh_indices[-1, 1:]], axis=1
        ).flatten()
        rows = np.repeat(arange, 12)
        self.declare_partials("spar_within_wing", "mesh", rows=rows, cols=cols)

    def compute(self, inputs, outputs):
        mesh = inputs["mesh"]
        t_over_c = inputs["t_over_c"]
        max_radius = radii(mesh, t_over_c)
        outputs["spar_within_wing"] = inputs["radius"] - max_radius

    def compute_partials(self, inputs, partials):
        mesh = inputs["mesh"]
        t_over_c = inputs["t_over_c"]

        # max_radius = 0.25 * t_over_c * (chord_i + chord_{i+1}), where chord_j = |mesh[-1, j] - mesh[0, j]|
        vectors = mesh[-1, :, :] - mesh[0, :, :]
        chords = np.sqrt(np.sum(vectors**2, axis=1))
        # The chord is not differentiable when it is zero, use a zero derivative there rather than a NaN
        dchord_dvec = np.divide(
            vectors, chords[:, np.newaxis], out=np.zeros_like(vectors), where=chords[:, np.newaxis] > 0.0
        )

        partials["spar_within_wing", "t_over_c"] = -0.25 * (chords[:-1] + chords[1:])

        dmax_radius_dvec_0 = 0.25 * t_over_c[:, np.newaxis] * dchord_dvec[:-1]
        dmax_radius_dvec_1 = 0.25 * t_over_c[:, np.newaxis] * dchord_dvec[1:]
        partials["spar_within_wing", "mesh"] = np.stack(
            [dmax_radius_dvec_0, dmax_radius_dvec_1, -dmax_radius_dvec_0, -dmax_radius_dvec_1], axis=1
        ).flatten()
