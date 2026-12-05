import numpy as np

import openmdao.api as om


class WingboxFuelVolDelta(om.ExplicitComponent):
    """
    Create a constraint to ensure the wingbox has enough internal volume to
    store the required fuel.

    Parameters
    ----------
    fuelburn : float
        Fuel weight
    fuel_vols[ny-1] : numpy array
        The magnitude of each individual panel's fuel-carrying volumes.

    Returns
    -------
    fuel_vol_delta : float
        If the value is negative, then there isn't enough volume for the fuel.
    """

    def initialize(self):
        self.options.declare("surface", types=dict)

    def setup(self):
        self.surface = surface = self.options["surface"]

        self.ny = surface["mesh"].shape[1]

        self.add_input("fuelburn", val=0.0, units="kg")
        self.add_input("fuel_vols", val=np.zeros((self.ny - 1)), units="m**3")
        self.add_output("fuel_vol_delta", val=0.0, units="m**3")

        # The output is linear in both inputs, so the partials are constant
        self.symmetry_factor = 0.5 if self.surface["symmetry"] is True else 1.0
        self.declare_partials("fuel_vol_delta", "fuel_vols", val=1.0)
        self.declare_partials("fuel_vol_delta", "fuelburn", val=-self.symmetry_factor / self.surface["fuel_density"])

    def compute(self, inputs, outputs):
        fuel_weight = self.symmetry_factor * inputs["fuelburn"]
        reserves = self.symmetry_factor * self.surface["Wf_reserve"]
        fuel_density = self.surface["fuel_density"]

        sum_vols = np.sum(inputs["fuel_vols"])

        # This is used for the fuel-volume constraint. It should be positive for fuel to fit.
        outputs["fuel_vol_delta"] = sum_vols - (fuel_weight + reserves) / fuel_density
