import numpy as np

import openmdao.api as om
from openaerostruct.structures.utils import (
    compute_point_load_partials,
    compute_point_loads,
    get_point_load_sparsity,
)

# Engine thrusts act in the forward chordwise (-x) direction
THRUST_DIRECTION = np.array([-1.0, 0.0, 0.0])


class ComputeThrustLoads(om.ExplicitComponent):
    """
    Compute the loads on the structure due to the thrust of engines.
    The current method adds loads and moments to all of the structural nodes, but
    the nodes closest to the engines receive proportionally larger loads.

    Parameters
    ----------
    point_mass_locations[n_point_masses, 3] : numpy array
        XYZ location for each point mass in the global frame.
    engine_thrusts[n_point_masses] : numpy array
        Actual magnitude of each engine thrust, in same order as point_mass_locations.
    nodes[ny, 3] : numpy array
        Flattened array with coordinates for each FEM node.

    Returns
    -------
    nodal_weightings[n_point_masses, ny] : numpy array
        The normalized weighting factor for each node. The closest nodes have the
        greatest weighting, while farther away nodes have less.
    loads_from_thrusts[ny, 6] : numpy array
        The actual loads array that will be added to the total loads array.
        This is cumulative and includes the forces and moments from all point masses.
    """

    def initialize(self):
        self.options.declare("surface", types=dict)

    def setup(self):
        self.surface = surface = self.options["surface"]
        self.ny = surface["mesh"].shape[1]
        self.n_point_masses = surface["n_point_masses"]

        self.add_input("point_mass_locations", val=np.zeros((self.n_point_masses, 3)), units="m")
        self.add_input("engine_thrusts", val=np.zeros((self.n_point_masses)), units="N")
        self.add_input("nodes", val=np.zeros((self.ny, 3)), units="m")

        self.add_output("nodal_weightings", val=np.zeros((self.n_point_masses, self.ny)))
        self.add_output(
            "loads_from_thrusts", val=np.zeros((self.ny, 6)), units="N"
        )  # WARNING!!! UNITS ARE A MIXTURE OF N & N*m

        sparsity = get_point_load_sparsity(self.ny, self.n_point_masses, THRUST_DIRECTION)
        self.sparsity = sparsity

        # The nodal weightings only depend on the y coordinates of the nodes and the engines
        weighting_rows, weighting_cols = np.nonzero(sparsity["weightings_nodes_y"].reshape(-1, self.ny))
        self.declare_partials("nodal_weightings", "nodes", rows=weighting_rows, cols=3 * weighting_cols + 1)
        point_index, node_index = np.nonzero(sparsity["weightings_locations_y"])
        self.declare_partials(
            "nodal_weightings",
            "point_mass_locations",
            rows=point_index * self.ny + node_index,
            cols=3 * point_index + 1,
        )

        loads_name = "loads_from_thrusts"
        rows, cols = np.nonzero(sparsity["loads_nodes"].reshape(6 * self.ny, 3 * self.ny))
        self.declare_partials(loads_name, "nodes", rows=rows, cols=cols)
        rows, cols = np.nonzero(sparsity["loads_locations"].reshape(6 * self.ny, 3 * self.n_point_masses))
        self.declare_partials(loads_name, "point_mass_locations", rows=rows, cols=cols)
        rows, cols = np.nonzero(sparsity["loads_magnitudes"].reshape(6 * self.ny, self.n_point_masses))
        self.declare_partials(loads_name, "engine_thrusts", rows=rows, cols=cols)

    def compute(self, inputs, outputs):
        nodal_weightings, loads = compute_point_loads(
            inputs["nodes"], inputs["point_mass_locations"], inputs["engine_thrusts"], THRUST_DIRECTION
        )
        outputs["nodal_weightings"] = nodal_weightings
        outputs["loads_from_thrusts"] = loads

    def compute_partials(self, inputs, partials):
        sparsity = self.sparsity
        derivs = compute_point_load_partials(
            inputs["nodes"], inputs["point_mass_locations"], inputs["engine_thrusts"], THRUST_DIRECTION
        )

        partials["nodal_weightings", "nodes"] = derivs["weightings_nodes_y"].flatten()
        partials["nodal_weightings", "point_mass_locations"] = derivs["weightings_locations_y"].flatten()

        loads_name = "loads_from_thrusts"
        partials[loads_name, "nodes"] = derivs["loads_nodes"][sparsity["loads_nodes"]]
        partials[loads_name, "point_mass_locations"] = derivs["loads_locations"][sparsity["loads_locations"]]
        partials[loads_name, "engine_thrusts"] = derivs["loads_magnitudes"][sparsity["loads_magnitudes"]]
