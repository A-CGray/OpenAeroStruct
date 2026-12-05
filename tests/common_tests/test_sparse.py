import unittest

import numpy as np
from hypothesis import given, settings, strategies as st
from scipy.sparse import coo_matrix

from openaerostruct.utils.sparse import get_csc_matrix, get_csc_structure


class TestGetCSCStructure(unittest.TestCase):
    @settings(max_examples=50, deadline=None)
    @given(
        num_rows=st.integers(min_value=1, max_value=20),
        num_cols=st.integers(min_value=1, max_value=20),
        seed=st.integers(min_value=0, max_value=2**32 - 1),
        density=st.floats(min_value=0.0, max_value=1.0),
    )
    def test_matches_coo_matrix(self, num_rows, num_cols, seed, density):
        """
        Given random unique nonzero entries of a matrix in coordinate format, in random order,
        when a CSC matrix is built from the structure returned by get_csc_structure and the reordered entries,
        then it equals the matrix built directly from the coordinate format entries.
        """
        rng = np.random.default_rng(seed)
        is_nonzero = rng.random((num_rows, num_cols)) < density
        rows, cols = np.nonzero(is_nonzero)
        permutation = rng.permutation(rows.size)
        rows = rows[permutation]
        cols = cols[permutation]
        data = rng.normal(size=rows.size)
        shape = (num_rows, num_cols)

        order, indices, indptr = get_csc_structure(rows, cols, shape)
        csc = get_csc_matrix(indices, indptr, shape, data[order])

        np.testing.assert_array_equal(csc.toarray(), coo_matrix((data, (rows, cols)), shape=shape).toarray())

    def test_repeated_entries_raise(self):
        """Assert that get_csc_structure raises a ValueError when a (row, col) pair is repeated."""
        with self.assertRaises(ValueError):
            get_csc_structure(np.array([0, 1, 0]), np.array([2, 0, 2]), (2, 3))


if __name__ == "__main__":
    unittest.main()
