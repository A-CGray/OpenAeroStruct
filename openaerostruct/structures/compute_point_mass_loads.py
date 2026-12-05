import numpy as np

import openmdao.api as om
from openaerostruct.structures.utils import (
    compute_point_load_partials,
    compute_point_loads,
    get_point_load_sparsity,
)
from openaerostruct.utils.constants import grav_constant

# Point mass weights act in the -z direction
WEIGHT_DIRECTION = np.array([0.0, 0.0, -1.0])


class ComputePointMassLoads(om.ExplicitComponent):
    """
    Compute the loads on the structure due to point masses.
    The current method adds loads and moments to all of the structural nodes, but
    the nodes closest to the point masses receive proportionally larger loads.

    Parameters
    ----------
    point_mass_locations[n_point_masses, 3] : numpy array
        XYZ location for each point mass in the global frame.
    point_masses[n_point_masses] : numpy array
        Actual magnitude of each point mass, in same order as point_mass_locations.
    nodes[ny, 3] : numpy array
        Flattened array with coordinates for each FEM node.
    load_factor : float
        Load factor for the flight point. Multiplier on the effects of gravity.

    Returns
    -------
    nodal_weightings[n_point_masses, ny] : numpy array
        The normalized weighting factor for each node. The closest nodes have the
        greatest weighting, while farther away nodes have less.
    loads_from_point_masses[ny, 6] : numpy array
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
        self.add_input("point_masses", val=np.zeros((self.n_point_masses)), units="kg")
        self.add_input("nodes", val=np.zeros((self.ny, 3)), units="m")
        self.add_input("load_factor", val=1.0)

        self.add_output("nodal_weightings", val=np.zeros((self.n_point_masses, self.ny)))
        self.add_output(
            "loads_from_point_masses", val=np.zeros((self.ny, 6)), units="N"
        )  # WARNING!!! UNITS ARE A MIXTURE OF N & N*m

        sparsity = get_point_load_sparsity(self.ny, self.n_point_masses, WEIGHT_DIRECTION)
        self.sparsity = sparsity

        # The nodal weightings only depend on the y coordinates of the nodes and the point masses
        weighting_rows, weighting_cols = np.nonzero(sparsity["weightings_nodes_y"].reshape(-1, self.ny))
        self.declare_partials("nodal_weightings", "nodes", rows=weighting_rows, cols=3 * weighting_cols + 1)
        point_index, node_index = np.nonzero(sparsity["weightings_locations_y"])
        self.declare_partials(
            "nodal_weightings",
            "point_mass_locations",
            rows=point_index * self.ny + node_index,
            cols=3 * point_index + 1,
        )

        loads_name = "loads_from_point_masses"
        rows, cols = np.nonzero(sparsity["loads_nodes"].reshape(6 * self.ny, 3 * self.ny))
        self.declare_partials(loads_name, "nodes", rows=rows, cols=cols)
        rows, cols = np.nonzero(sparsity["loads_locations"].reshape(6 * self.ny, 3 * self.n_point_masses))
        self.declare_partials(loads_name, "point_mass_locations", rows=rows, cols=cols)
        rows, cols = np.nonzero(sparsity["loads_magnitudes"].reshape(6 * self.ny, self.n_point_masses))
        self.declare_partials(loads_name, "point_masses", rows=rows, cols=cols)
        rows = np.nonzero(np.any(sparsity["loads_magnitudes"], axis=2).flatten())[0]
        self.declare_partials(loads_name, "load_factor", rows=rows, cols=np.zeros_like(rows))

    def compute(self, inputs, outputs):
        # The perceived weight of each point mass, in N
        weights = grav_constant * inputs["load_factor"][0] * inputs["point_masses"]
        nodal_weightings, loads = compute_point_loads(
            inputs["nodes"], inputs["point_mass_locations"], weights, WEIGHT_DIRECTION
        )
        outputs["nodal_weightings"] = nodal_weightings
        outputs["loads_from_point_masses"] = loads

    def compute_partials(self, inputs, partials):
        sparsity = self.sparsity
        point_masses = inputs["point_masses"]
        load_factor = inputs["load_factor"][0]
        weights = grav_constant * load_factor * point_masses
        derivs = compute_point_load_partials(inputs["nodes"], inputs["point_mass_locations"], weights, WEIGHT_DIRECTION)

        partials["nodal_weightings", "nodes"] = derivs["weightings_nodes_y"].flatten()
        partials["nodal_weightings", "point_mass_locations"] = derivs["weightings_locations_y"].flatten()

        loads_name = "loads_from_point_masses"
        partials[loads_name, "nodes"] = derivs["loads_nodes"][sparsity["loads_nodes"]]
        partials[loads_name, "point_mass_locations"] = derivs["loads_locations"][sparsity["loads_locations"]]
        dloads_dweights = derivs["loads_magnitudes"]
        partials[loads_name, "point_masses"] = (grav_constant * load_factor * dloads_dweights)[
            sparsity["loads_magnitudes"]
        ]
        dloads_dload_factor = dloads_dweights @ (grav_constant * point_masses)
        partials[loads_name, "load_factor"] = dloads_dload_factor[np.any(sparsity["loads_magnitudes"], axis=2)]
