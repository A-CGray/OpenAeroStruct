import numpy as np
from scipy.sparse import csc_matrix


def get_csc_structure(rows, cols, shape):
    """
    Get the CSC storage structure of a sparse matrix whose nonzero entries are given in coordinate format.

    OpenMDAO computes matrix-vector products with subjacs stored as scipy sparse matrices much faster than with subjacs
    declared with rows and cols, so components with large sparse partials can declare them with
    ``declare_partials(of, wrt, val=get_csc_matrix(...))`` and set them in compute_partials with
    ``csc_matrix((data[order], indices, indptr), shape=shape)``.

    Parameters
    ----------
    rows, cols : numpy array of int
        Row and column indices of the nonzero entries. Each (row, col) pair must be unique.
    shape : tuple of int
        Shape of the matrix.

    Returns
    -------
    order : numpy array of int
        Permutation from the coordinate format entries to the CSC data array, i.e. csc_data = coo_data[order].
    indices : numpy array of int
        CSC row indices.
    indptr : numpy array of int
        CSC column pointers.
    """
    rows = np.asarray(rows).ravel()
    cols = np.asarray(cols).ravel()
    order = np.lexsort((rows, cols))
    sorted_rows = rows[order]
    sorted_cols = cols[order]
    is_repeated = (sorted_rows[1:] == sorted_rows[:-1]) & (sorted_cols[1:] == sorted_cols[:-1])
    if np.any(is_repeated):
        raise ValueError("The (row, col) pairs of the nonzero entries must be unique.")

    indptr = np.zeros(shape[1] + 1, dtype=np.int32 if rows.size < np.iinfo(np.int32).max else np.int64)
    np.cumsum(np.bincount(sorted_cols, minlength=shape[1]), out=indptr[1:])
    jac = csc_matrix((np.ones(rows.size), sorted_rows, indptr), shape=shape)
    return order, jac.indices, jac.indptr


def get_csc_matrix(indices, indptr, shape, data=None):
    """
    Build a CSC matrix from its storage structure.

    Parameters
    ----------
    indices, indptr : numpy array of int
        CSC row indices and column pointers, as returned by get_csc_structure.
    shape : tuple of int
        Shape of the matrix.
    data : numpy array or None
        Nonzero entries in CSC order. If None, all entries are one, which is a suitable placeholder value when
        declaring partials.

    Returns
    -------
    csc_matrix
        The sparse matrix.
    """
    if data is None:
        data = np.ones(indices.size)
    return csc_matrix((data, indices, indptr), shape=shape)


def declare_csc_partials(component, of, wrt, rows, cols, shape):
    """
    Declare sparse partials stored as a CSC matrix, given their nonzero entries in coordinate format.

    Parameters
    ----------
    component : om.ExplicitComponent
        The component declaring the partials, after the "of" and "wrt" variables have been added.
    of, wrt : str
        Names of the output and input.
    rows, cols : numpy array of int
        Row and column indices of the nonzero entries. Each (row, col) pair must be unique.
    shape : tuple of int
        Shape of the partials, (size of of, size of wrt).

    Returns
    -------
    tuple
        The CSC structure of the partials, to pass to set_csc_partials.
    """
    order, indices, indptr = get_csc_structure(rows, cols, shape)
    component.declare_partials(of, wrt, val=get_csc_matrix(indices, indptr, shape))
    return order, indices, indptr, shape


def set_csc_partials(partials, of, wrt, csc_structure, data):
    """
    Set partials declared with declare_csc_partials.

    Parameters
    ----------
    partials : Jacobian
        The partials passed to compute_partials.
    of, wrt : str
        Names of the output and input.
    csc_structure : tuple
        The CSC structure returned by declare_csc_partials.
    data : numpy array
        Values of the nonzero entries, in the same order as the rows and cols given to declare_csc_partials.
    """
    order, indices, indptr, shape = csc_structure
    partials[of, wrt] = get_csc_matrix(indices, indptr, shape, np.ravel(data)[order])
