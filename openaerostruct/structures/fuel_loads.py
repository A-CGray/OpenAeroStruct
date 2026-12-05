import numpy as np

import openmdao.api as om
from openaerostruct.utils.constants import grav_constant


class FuelLoads(om.ExplicitComponent):
    """
    Compute the nodal loads from the distributed fuel within the wing
    to be applied to the wing structure.



    """

    def initialize(self):
        self.options.declare("surface", types=dict)

    def setup(self):
        self.surface = surface = self.options["surface"]
        self.ny = surface["mesh"].shape[1]

        self.add_input("fuel_vols", val=np.ones((self.ny - 1)), units="m**3")
        self.add_input("nodes", val=np.zeros((self.ny, 3)), units="m")
        self.add_input("fuel_mass", val=1.0, units="kg")
        self.add_input("load_factor", val=1.0)
        self.add_output("fuel_weight_loads", val=np.zeros((self.ny, 6)), units="N")

        ny = self.ny
        self.symmetry_factor = 0.5 if self.surface["symmetry"] else 1.0

        # Only the z force and the x and y moments are nonzero. Because each element's fuel weight is proportional to
        # its share of the total fuel volume, these depend on every element's volume, the fuel mass and load factor.
        load_indices = np.arange(ny * 6).reshape((ny, 6))
        self.load_rows = load_indices[:, 2:5].flatten()
        self.declare_partials("fuel_weight_loads", "fuel_mass", rows=self.load_rows, cols=0 * self.load_rows)
        self.declare_partials("fuel_weight_loads", "load_factor", rows=self.load_rows, cols=0 * self.load_rows)
        rows = np.repeat(self.load_rows, ny - 1)
        cols = np.tile(np.arange(ny - 1), 3 * ny)
        self.declare_partials("fuel_weight_loads", "fuel_vols", rows=rows, cols=cols)

        # The moments at node j depend on the geometry of the elements on either side of it, and thus on nodes j-1,
        # j and j+1. The pattern is stored as (node, moment, neighbour offset, xyz), with invalid neighbours of the
        # first and last nodes masked out.
        node_index = np.arange(ny)[:, np.newaxis, np.newaxis, np.newaxis]
        moment_index = np.array([3, 4])[np.newaxis, :, np.newaxis, np.newaxis]
        neighbour_index = node_index + np.array([-1, 0, 1])[np.newaxis, np.newaxis, :, np.newaxis]
        xyz_index = np.arange(3)[np.newaxis, np.newaxis, np.newaxis, :]
        rows = np.broadcast_to(6 * node_index + moment_index, (ny, 2, 3, 3))
        cols = np.broadcast_to(3 * neighbour_index + xyz_index, (ny, 2, 3, 3))
        self.node_neighbour_mask = np.broadcast_to((neighbour_index >= 0) & (neighbour_index < ny), (ny, 2, 3, 3))
        self.declare_partials(
            "fuel_weight_loads", "nodes", rows=rows[self.node_neighbour_mask], cols=cols[self.node_neighbour_mask]
        )

    def _compute_fuel_weight(self, inputs):
        return (
            self.symmetry_factor
            * (inputs["fuel_mass"][0] + self.surface["Wf_reserve"])
            * grav_constant
            * inputs["load_factor"][0]
        )

    def _compute_unit_loads_map(self, nodes):
        """
        Compute the linear map from the fuel weight of each element to the nodal z forces and x and y moments.

        Returns
        -------
        load_map : numpy array
            Array of shape (ny, 3, ny - 1), where load_map[j, :, i] are the z force and x and y moments at node j due
            to a unit weight in element i.
        """
        ny = self.ny
        deltas = nodes[1:, :] - nodes[:-1, :]
        element_lengths = np.sqrt(np.sum(deltas**2, axis=1))
        horizontal_lengths = np.sqrt(deltas[:, 0] ** 2 + deltas[:, 1] ** 2)

        # The moment of an element's weight is weight * horizontal_length / 12, applied in opposite directions at its
        # two nodes, about an axis normal to the element's projection on the xy plane.
        moment_arms = np.empty((ny - 1, 2), dtype=nodes.dtype)
        moment_arms[:, 0] = horizontal_lengths * deltas[:, 1] / element_lengths / 12.0
        moment_arms[:, 1] = horizontal_lengths * deltas[:, 0] / element_lengths / 12.0

        load_map = np.zeros((ny, 3, ny - 1), dtype=nodes.dtype)
        elements = np.arange(ny - 1)
        load_map[elements, 0, elements] = -0.5
        load_map[elements + 1, 0, elements] = -0.5
        load_map[elements, 1:, elements] = -moment_arms
        load_map[elements + 1, 1:, elements] = moment_arms
        return load_map

    def compute(self, inputs, outputs):
        vols = inputs["fuel_vols"]

        # Assume the fuel weight is divided between the segments in proportion to their volumes and coincides with
        # the elastic axis
        z_weights = vols * self._compute_fuel_weight(inputs) / np.sum(vols)
        load_map = self._compute_unit_loads_map(inputs["nodes"])

        loads = outputs["fuel_weight_loads"]
        loads[:] = 0.0
        loads[:, 2:5] = load_map @ z_weights

    def compute_partials(self, inputs, partials):
        nodes = inputs["nodes"]
        vols = inputs["fuel_vols"]
        sum_vols = np.sum(vols)
        fuel_weight = self._compute_fuel_weight(inputs)
        load_map = self._compute_unit_loads_map(nodes)
        vol_fractions = vols / sum_vols
        z_weights = vol_fractions * fuel_weight

        # The loads are linear in the fuel weight
        unit_loads = (load_map @ vol_fractions).flatten()
        dweight_dmass = self.symmetry_factor * grav_constant * inputs["load_factor"][0]
        dweight_dload_factor = (
            self.symmetry_factor * (inputs["fuel_mass"][0] + self.surface["Wf_reserve"]) * grav_constant
        )
        partials["fuel_weight_loads", "fuel_mass"] = unit_loads * dweight_dmass
        partials["fuel_weight_loads", "load_factor"] = unit_loads * dweight_dload_factor

        # dz_weights_i/dvols_k = fuel_weight * (delta_ik - vol_fractions_i) / sum_vols
        dz_weights_dvols = fuel_weight / sum_vols * (np.eye(self.ny - 1) - vol_fractions[:, np.newaxis])
        partials["fuel_weight_loads", "fuel_vols"] = (load_map @ dz_weights_dvols).flatten()

        # Derivatives of the moment arms with respect to the element vectors d = nodes[i + 1] - nodes[i]. With
        # h = sqrt(dx^2 + dy^2) and L = |d|, the arms are h * dy / (12 L) and h * dx / (12 L).
        deltas = nodes[1:, :] - nodes[:-1, :]
        element_lengths = np.sqrt(np.sum(deltas**2, axis=1))[:, np.newaxis]
        horizontal_lengths = np.sqrt(deltas[:, 0] ** 2 + deltas[:, 1] ** 2)[:, np.newaxis]
        dh_dd = np.zeros_like(deltas)
        dh_dd[:, :2] = deltas[:, :2] / horizontal_lengths
        dL_dd = deltas / element_lengths

        darms_dd = np.empty((self.ny - 1, 2, 3))
        for arm_index, component in enumerate([1, 0]):
            d_component = deltas[:, component : component + 1]
            darm_dd = (
                d_component / element_lengths * dh_dd - horizontal_lengths * d_component / element_lengths**2 * dL_dd
            )
            darm_dd[:, component] += horizontal_lengths[:, 0] / element_lengths[:, 0]
            darms_dd[:, arm_index, :] = darm_dd / 12.0

        # Element i contributes -z_weights_i * arm_i to node i and +z_weights_i * arm_i to node i + 1. Pad so that
        # element_terms[j] belongs to element j - 1, then assemble the derivatives with respect to the neighbours
        # j - 1, j and j + 1 of each node j.
        element_terms = np.zeros((self.ny + 1, 2, 3))
        element_terms[1:-1] = z_weights[:, np.newaxis, np.newaxis] * darms_dd
        dmoments_dnodes = np.stack(
            [-element_terms[:-1], element_terms[:-1] + element_terms[1:], -element_terms[1:]], axis=2
        )
        partials["fuel_weight_loads", "nodes"] = dmoments_dnodes[self.node_neighbour_mask]
