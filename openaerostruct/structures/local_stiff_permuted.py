import numpy as np

import openmdao.api as om


row_indices = np.arange(12)
col_indices = np.array(
    [
        0,
        6,
        3,
        9,
        2,
        4,
        8,
        10,
        1,
        5,
        7,
        11,
    ]
)
mtx = np.zeros((12, 12))
mtx[row_indices, col_indices] = 1.0


class LocalStiffPermuted(om.ExplicitComponent):
    def initialize(self):
        self.options.declare("surface", types=dict)

    def setup(self):
        surface = self.options["surface"]

        self.ny = ny = surface["mesh"].shape[1]

        self.add_input("local_stiff", shape=(ny - 1, 12, 12))
        self.add_output("local_stiff_permuted", shape=(ny - 1, 12, 12))

        indices = np.arange(144 * (ny - 1)).reshape((ny - 1, 12, 12))

        # local_stiff_permuted[i, j, k] = local_stiff[i, l, m] with mtx[l, j] = mtx[m, k] = 1, so each output entry
        # is equal to a single input entry.
        inverse_indices = np.argsort(col_indices)
        rows = indices.flatten()
        cols = indices[:, inverse_indices, :][:, :, inverse_indices].flatten()
        self.declare_partials("local_stiff_permuted", "local_stiff", val=1.0, rows=rows, cols=cols)

    def compute(self, inputs, outputs):
        outputs["local_stiff_permuted"] = np.einsum("jl,ilm,mk->ijk", mtx.T, inputs["local_stiff"], mtx)
