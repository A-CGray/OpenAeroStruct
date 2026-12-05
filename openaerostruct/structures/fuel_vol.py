import numpy as np

import openmdao.api as om


class WingboxFuelVol(om.ExplicitComponent):
    """
    Computes the internal volumes of the wingbox segments.

    Parameters
    ----------
    nodes[ny, 3] : numpy array
        Coordinates of FEM nodes.
    A_int[ny-1] : numpy array
        Internal cross-sectional area of each wingbox segment.

    Returns
    -------
    fuel_vols[ny-1] : numpy array
        Internal volume of each wingbox segment.
    """

    def initialize(self):
        self.options.declare("surface", types=dict)

    def setup(self):
        self.surface = surface = self.options["surface"]

        self.ny = surface["mesh"].shape[1]

        self.add_input("nodes", val=np.zeros((self.ny, 3)), units="m")
        self.add_input("A_int", val=np.zeros((self.ny - 1)), units="m**2")
        self.add_output("fuel_vols", val=np.zeros((self.ny - 1)), units="m**3")

        # Each element's volume only depends on its own area and its two nodes
        arange = np.arange(self.ny - 1)
        self.declare_partials("fuel_vols", "A_int", rows=arange, cols=arange)

        node_indices = np.arange(self.ny * 3).reshape((self.ny, 3))
        rows = np.repeat(arange, 6)
        cols = np.hstack([node_indices[:-1], node_indices[1:]]).flatten()
        self.declare_partials("fuel_vols", "nodes", rows=rows, cols=cols)

    def compute(self, inputs, outputs):
        nodes = inputs["nodes"]
        element_lengths = np.sqrt(np.sum((nodes[1:] - nodes[:-1]) ** 2, axis=1))

        # Next we multiply the element lengths with the A_int for the internal volumes of the wingbox segments
        outputs["fuel_vols"] = element_lengths * inputs["A_int"]

    def compute_partials(self, inputs, partials):
        nodes = inputs["nodes"]
        A_int = inputs["A_int"]

        element_vectors = nodes[1:] - nodes[:-1]
        element_lengths = np.sqrt(np.sum(element_vectors**2, axis=1))
        # The length is not differentiable when it is zero, use a zero derivative there rather than a NaN
        dlength_dvec = np.divide(
            element_vectors,
            element_lengths[:, np.newaxis],
            out=np.zeros_like(element_vectors),
            where=element_lengths[:, np.newaxis] > 0.0,
        )

        partials["fuel_vols", "A_int"] = element_lengths
        dvol_dvec = A_int[:, np.newaxis] * dlength_dvec
        partials["fuel_vols", "nodes"] = np.hstack([-dvol_dvec, dvol_dvec]).flatten()
