import numpy as np

import openmdao.api as om
from scipy.sparse import csc_matrix

from openaerostruct.utils.sparse import declare_csc_partials, set_csc_partials


tol = 1e-10
FOUR_PI = 4.0 * np.pi

# Offsets of the nodes A, B, C and D of each vortex ring from its (i, j) node
RING_NODE_I_OFFSETS = np.array([0, 0, 1, 1])
RING_NODE_J_OFFSETS = np.array([1, 0, 0, 1])


def _split_components(array):
    """
    Split an array of 3-vectors into a tuple of contiguous component arrays.

    Parameters
    ----------
    array : numpy array[..., 3]
        Array of vectors, with the vector components in the last axis.

    Returns
    -------
    tuple of numpy array[...]
        The x, y and z components of the vectors.
    """
    return tuple(np.ascontiguousarray(array[..., ii]) for ii in range(3))


def _compute_cross_components(a, b):
    """
    Compute the cross product of two vectors stored as component tuples.

    Parameters
    ----------
    a, b : tuple of numpy array
        The x, y and z components of the first and second vectors.

    Returns
    -------
    tuple of numpy array
        The x, y and z components of a x b.
    """
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _compute_finite_vortex_terms(r1, n1, r2, n2):
    """
    Compute the pieces of the Biot-Savart velocity induced by a unit-strength finite vortex filament.

    The induced velocity is v = f * (r1 x r2), where f = (1/|r1| + 1/|r2|) / (|r1||r2| + r1.r2) / (4 pi). f is set to
    zero where the denominator is close to zero, i.e. where the evaluation point lies on the line of the filament.

    Parameters
    ----------
    r1, r2 : tuple of numpy array
        Components of the vectors from the start and end of the filament to the evaluation points.
    n1, n2 : numpy array
        Norms of r1 and r2.

    Returns
    -------
    cross : tuple of numpy array
        Components of r1 x r2.
    f : numpy array
        Scalar multiplier such that the induced velocity is f * cross.
    den : numpy array
        The denominator |r1||r2| + r1.r2.
    is_valid : numpy array of bool
        Where the denominator is large enough for the velocity to be nonzero.
    """
    cross = _compute_cross_components(r1, r2)
    den = n1 * n2 + r1[0] * r2[0] + r1[1] * r2[1] + r1[2] * r2[2]
    is_valid = np.abs(den) > tol
    num = 1.0 / n1 + 1.0 / n2
    f = np.divide(num, den * FOUR_PI, out=np.zeros_like(den), where=is_valid)
    return cross, f, den, is_valid


def _compute_finite_vortex(r1, n1, inv_n1, r2, n2, inv_n2):
    """
    Compute the velocity induced at the evaluation points by unit-strength finite vortex filaments.

    This is the same calculation as _compute_finite_vortex_terms, written with in-place operations to limit the number
    of temporary arrays, because it dominates the cost of the VLM analysis.

    Parameters
    ----------
    r1, r2 : tuple of numpy array
        Components of the vectors from the start and end of the filaments to the evaluation points.
    n1, n2 : numpy array
        Norms of r1 and r2.
    inv_n1, inv_n2 : numpy array
        Reciprocals of the norms of r1 and r2.

    Returns
    -------
    tuple of numpy array
        Components of the induced velocities.
    """
    den = n1 * n2
    tmp = np.empty_like(den)
    for ii in range(3):
        den += np.multiply(r1[ii], r2[ii], out=tmp)

    # f = (1/|r1| + 1/|r2|) / (|r1||r2| + r1.r2) / (4 pi), set to zero where the denominator is close to zero
    f = inv_n1 + inv_n2
    is_invalid = np.abs(den) <= tol
    with np.errstate(divide="ignore", invalid="ignore"):
        f /= den
    f[is_invalid] = 0.0
    f *= 1.0 / FOUR_PI

    vel = []
    for ii in range(3):
        jj = (ii + 1) % 3
        kk = (ii + 2) % 3
        vel_comp = r1[jj] * r2[kk]
        vel_comp -= np.multiply(r1[kk], r2[jj], out=tmp)
        vel_comp *= f
        vel.append(vel_comp)
    return tuple(vel)


def _compute_finite_vortex_jacobians(r1, n1, r2, n2):
    """
    Compute the velocity induced by unit-strength finite vortex filaments and its Jacobians.

    Parameters
    ----------
    r1, r2 : tuple of numpy array
        Components of the vectors from the start and end of the filaments to the evaluation points.
    n1, n2 : numpy array
        Norms of r1 and r2.

    Returns
    -------
    jac1, jac2 : numpy array[..., 3, 3]
        Jacobians of the induced velocity with respect to r1 and r2. jac[..., a, b] = dv_a / dr_b.
    """
    cross, f, den, is_valid = _compute_finite_vortex_terms(r1, n1, r2, n2)

    # v = f * c with f = num / (4 pi den), num = 1/n1 + 1/n2, den = n1 n2 + r1.r2
    # df/dr1 = (dnum/dr1 * den - num * dden/dr1) / (4 pi den^2), dnum/dr1 = -r1 / n1^3, dden/dr1 = n2 / n1 r1 + r2
    inv_den = np.divide(1.0, den, out=np.zeros_like(den), where=is_valid)
    inv_n1 = 1.0 / n1
    inv_n2 = 1.0 / n2
    num = inv_n1 + inv_n2
    # df/dr1 = coef1_r1 * r1 + coef_r2 * r2, and df/dr2 = coef2_r2 * r2 + coef_r1 * r1
    coef1_r1 = -(inv_n1**3 + num * n2 * inv_n1 * inv_den) * inv_den / FOUR_PI
    coef2_r2 = -(inv_n2**3 + num * n1 * inv_n2 * inv_den) * inv_den / FOUR_PI
    coef_other = -num * inv_den**2 / FOUR_PI

    shape = den.shape + (3, 3)
    jac1 = np.empty(shape, dtype=den.dtype)
    jac2 = np.empty(shape, dtype=den.dtype)
    for bb in range(3):
        df_dr1_b = coef1_r1 * r1[bb] + coef_other * r2[bb]
        df_dr2_b = coef2_r2 * r2[bb] + coef_other * r1[bb]
        for aa in range(3):
            jac1[..., aa, bb] = cross[aa] * df_dr1_b
            jac2[..., aa, bb] = cross[aa] * df_dr2_b

    # d(r1 x r2)/dr1 = -[r2]x and d(r1 x r2)/dr2 = [r1]x, where [r]x is the cross product matrix of r
    f_r1 = [f * r1[ii] for ii in range(3)]
    f_r2 = [f * r2[ii] for ii in range(3)]
    jac1[..., 0, 1] += f_r2[2]
    jac1[..., 0, 2] -= f_r2[1]
    jac1[..., 1, 0] -= f_r2[2]
    jac1[..., 1, 2] += f_r2[0]
    jac1[..., 2, 0] += f_r2[1]
    jac1[..., 2, 1] -= f_r2[0]

    jac2[..., 0, 1] -= f_r1[2]
    jac2[..., 0, 2] += f_r1[1]
    jac2[..., 1, 0] += f_r1[2]
    jac2[..., 1, 2] -= f_r1[0]
    jac2[..., 2, 0] -= f_r1[1]
    jac2[..., 2, 1] += f_r1[0]

    return jac1, jac2


def _compute_semi_infinite_vortex(u, r, n):
    """
    Compute the velocity induced by unit-strength semi-infinite vortex filaments starting at r and pointing along u.

    Parameters
    ----------
    u : tuple of float
        Components of the unit vector giving the direction of the filaments.
    r : tuple of numpy array
        Components of the vectors from the start of the filaments to the evaluation points.
    n : numpy array
        Norm of r.

    Returns
    -------
    tuple of numpy array
        Components of the induced velocities.
    """
    u_x_r = _compute_cross_components(u, r)
    u_d_r = u[0] * r[0] + u[1] * r[1] + u[2] * r[2]
    g = 1.0 / (n * (n - u_d_r) * FOUR_PI)
    return (g * u_x_r[0], g * u_x_r[1], g * u_x_r[2])


def _compute_semi_infinite_vortex_jacobian(u, r, n):
    """
    Compute the Jacobian of the velocity induced by unit-strength semi-infinite vortex filaments with respect to r.

    Parameters
    ----------
    u : tuple of float
        Components of the unit vector giving the direction of the filaments.
    r : tuple of numpy array
        Components of the vectors from the start of the filaments to the evaluation points.
    n : numpy array
        Norm of r.

    Returns
    -------
    numpy array[..., 3, 3]
        jac[..., a, b] = dv_a / dr_b.
    """
    # v = (u x r) / (4 pi d), with d = n (n - u.r), dd/dr = 2 r - (u.r) / n r - n u
    u_x_r = _compute_cross_components(u, r)
    u_d_r = u[0] * r[0] + u[1] * r[1] + u[2] * r[2]
    inv_d = 1.0 / (n * (n - u_d_r))
    g = inv_d / FOUR_PI
    coef_r = -(2.0 - u_d_r / n) * inv_d * g
    coef_u = n * inv_d * g

    jac = np.empty(n.shape + (3, 3), dtype=np.result_type(n, *u))
    for bb in range(3):
        dg_dr_b = coef_r * r[bb] + coef_u * u[bb]
        for aa in range(3):
            jac[..., aa, bb] = u_x_r[aa] * dg_dr_b

    # d(u x r)/dr = [u]x
    jac[..., 0, 1] -= g * u[2]
    jac[..., 0, 2] += g * u[1]
    jac[..., 1, 0] += g * u[2]
    jac[..., 1, 2] -= g * u[0]
    jac[..., 2, 0] -= g * u[1]
    jac[..., 2, 1] += g * u[0]
    return jac


def _compute_semi_infinite_vortex_u_deriv(u, r, n, u_deriv):
    """
    Compute the directional derivative of the semi-infinite vortex velocity with respect to the vortex direction u.

    Parameters
    ----------
    u : tuple of float
        Components of the unit vector giving the direction of the filaments.
    r : tuple of numpy array
        Components of the vectors from the start of the filaments to the evaluation points.
    n : numpy array
        Norm of r.
    u_deriv : tuple of float
        Components of the perturbation direction of u.

    Returns
    -------
    numpy array[..., 3]
        The derivative of the induced velocity in the direction u_deriv.
    """
    u_x_r = _compute_cross_components(u, r)
    du_x_r = _compute_cross_components(u_deriv, r)
    u_d_r = u[0] * r[0] + u[1] * r[1] + u[2] * r[2]
    du_d_r = u_deriv[0] * r[0] + u_deriv[1] * r[1] + u_deriv[2] * r[2]
    den = n * (n - u_d_r)
    den_deriv = -n * du_d_r
    inv_den2 = 1.0 / (den**2 * FOUR_PI)
    return np.stack([(du_x_r[ii] * den - u_x_r[ii] * den_deriv) * inv_den2 for ii in range(3)], axis=-1)


def _compute_norm(r):
    """
    Compute the norm of vectors stored as a component tuple.

    Parameters
    ----------
    r : tuple of numpy array
        Components of the vectors.

    Returns
    -------
    numpy array
        The vector norms.
    """
    return np.sqrt(r[0] * r[0] + r[1] * r[1] + r[2] * r[2])


def _slice_components(r, index):
    """
    Index each array of a component tuple.

    Parameters
    ----------
    r : tuple of numpy array
        Components of the vectors.
    index : tuple
        Index applied to each component.

    Returns
    -------
    tuple of numpy array
        The indexed components.
    """
    return tuple(comp[index] for comp in r)


def _compute_ring_velocities(r, u):
    """
    Compute the velocity induced at the evaluation points by each unit-strength vortex ring of a lattice.

    Each ring is made of four filaments, with A = (i, j + 1), B = (i, j), C = (i + 1, j) and D = (i + 1, j + 1).
    Neighbouring rings share filaments, so the velocity induced by each spanwise filament (H, from (i, j + 1) to
    (i, j)) and each chordwise filament (V, from (i, j) to (i + 1, j)) is computed once and the ring velocity is
    H[i, j] - H[i + 1, j] + V[i, j] - V[i, j + 1]. The last row of rings is a horseshoe: its rear filament is replaced
    by two semi-infinite filaments trailing from the trailing edge nodes along u.

    Parameters
    ----------
    r : tuple of numpy array[num_eval_points, nx, ny]
        Components of the vectors from the lattice nodes to the evaluation points.
    u : tuple of float
        Direction of the trailing semi-infinite vortices.

    Returns
    -------
    tuple of numpy array[num_eval_points, nx - 1, ny - 1]
        Components of the velocity induced by each ring.
    """
    n = _compute_norm(r)
    inv_n = 1.0 / n

    span_vel = _compute_finite_vortex(
        _slice_components(r, (slice(None), slice(None, -1), slice(1, None))),
        n[:, :-1, 1:],
        inv_n[:, :-1, 1:],
        _slice_components(r, (slice(None), slice(None, -1), slice(None, -1))),
        n[:, :-1, :-1],
        inv_n[:, :-1, :-1],
    )
    chord_vel = _compute_finite_vortex(
        _slice_components(r, (slice(None), slice(None, -1))),
        n[:, :-1],
        inv_n[:, :-1],
        _slice_components(r, (slice(None), slice(1, None))),
        n[:, 1:],
        inv_n[:, 1:],
    )
    trailing_vel = _compute_semi_infinite_vortex(u, _slice_components(r, (slice(None), -1)), n[:, -1])

    rings = []
    for ii in range(3):
        ring = chord_vel[ii][:, :, :-1] - chord_vel[ii][:, :, 1:]
        ring += span_vel[ii]
        ring[:, :-1] -= span_vel[ii][:, 1:]
        ring[:, -1] += trailing_vel[ii][:, :-1] - trailing_vel[ii][:, 1:]
        rings.append(ring)
    return tuple(rings)


def _compute_ring_jacobians(r, u):
    """
    Compute the Jacobians of the velocity induced by each unit-strength vortex ring with respect to its four nodes.

    See _compute_ring_velocities for the ring and filament definitions.

    Parameters
    ----------
    r : tuple of numpy array[num_eval_points, nx, ny]
        Components of the vectors from the lattice nodes to the evaluation points.
    u : tuple of float
        Direction of the trailing semi-infinite vortices.

    Returns
    -------
    numpy array[4, num_eval_points, nx - 1, ny - 1, 3, 3]
        Jacobians of the ring velocities with respect to the vectors at nodes A, B, C and D.
    """
    n = _compute_norm(r)

    span_jac1, span_jac2 = _compute_finite_vortex_jacobians(
        _slice_components(r, (slice(None), slice(None, -1), slice(1, None))),
        n[:, :-1, 1:],
        _slice_components(r, (slice(None), slice(None, -1), slice(None, -1))),
        n[:, :-1, :-1],
    )
    chord_jac1, chord_jac2 = _compute_finite_vortex_jacobians(
        _slice_components(r, (slice(None), slice(None, -1))),
        n[:, :-1],
        _slice_components(r, (slice(None), slice(1, None))),
        n[:, 1:],
    )
    trailing_jac = _compute_semi_infinite_vortex_jacobian(u, _slice_components(r, (slice(None), -1)), n[:, -1])

    num_eval_points, nx, ny = n.shape
    derivs = np.empty((4, num_eval_points, nx - 1, ny - 1, 3, 3), dtype=n.dtype)
    # node A = (i, j + 1): start of H[i, j], start of V[i, j + 1] (negative)
    np.subtract(span_jac1, chord_jac1[:, :, 1:], out=derivs[0])
    # node B = (i, j): end of H[i, j], start of V[i, j]
    np.add(span_jac2, chord_jac1[:, :, :-1], out=derivs[1])
    # node C = (i + 1, j): end of V[i, j], end of H[i + 1, j] (negative, except on the last row)
    derivs[2] = chord_jac2[:, :, :-1]
    derivs[2, :, :-1] -= span_jac2[:, 1:]
    derivs[2, :, -1] += trailing_jac[:, :-1]
    # node D = (i + 1, j + 1): end of V[i, j + 1] (negative), start of H[i + 1, j] (negative, except on the last row)
    np.negative(chord_jac2[:, :, 1:], out=derivs[3])
    derivs[3, :, :-1] -= span_jac1[:, 1:]
    derivs[3, :, -1] -= trailing_jac[:, 1:]
    return derivs


def _is_right_wing(surface):
    """
    Check whether a symmetric surface is the right half of the wing, in which case its "y" indexing is flipped.

    Parameters
    ----------
    surface : dict
        Surface dictionary.

    Returns
    -------
    bool
        True if the surface mesh goes from the root to the tip.
    """
    return abs(surface["mesh"][0, 0, 1]) < abs(surface["mesh"][0, -1, 1])


def _get_actual_mesh_size(surface):
    """
    Get the size of the vortex mesh of a surface, including its mirror images about the symmetry and ground planes.

    Parameters
    ----------
    surface : dict
        Surface dictionary.

    Returns
    -------
    nx_actual, ny_actual : int
        Number of chordwise and spanwise vortex mesh nodes.
    """
    nx, ny = surface["mesh"].shape[:2]
    nx_actual = 2 * nx if surface.get("groundplane", False) else nx
    ny_actual = 2 * ny - 1 if surface["symmetry"] else ny
    return nx_actual, ny_actual


def _get_panel_j_map(surface):
    """
    Get the spanwise index of the vel_mtx panel that each ring of the vortex lattice of a surface contributes to.

    For symmetric surfaces, the rings of the mirrored half contribute to the vel_mtx entries of their real counterparts.

    Parameters
    ----------
    surface : dict
        Surface dictionary.

    Returns
    -------
    numpy array of int
        For each spanwise ring index j of the vortex lattice, the spanwise panel index in the vel_mtx.
    """
    ny = surface["mesh"].shape[1]
    _, ny_actual = _get_actual_mesh_size(surface)
    ring_j = np.arange(ny_actual - 1)
    if not surface["symmetry"]:
        return ring_j
    panel_j = np.where(ring_j < ny - 1, ring_j, 2 * (ny - 1) - 1 - ring_j)
    if _is_right_wing(surface):
        panel_j = ny - 2 - panel_j
    return panel_j


def _get_ring_jacobian_index_grids(surface, num_eval_points, num_output_components=3):
    """
    Get the indices that each ring Jacobian entry corresponds to.

    The ring Jacobian entries are ordered as the arrays returned by _compute_ring_jacobians, stacked over the real
    surface and its ground-plane mirror image (if any): [surface, node (A, B, C, D), eval point, i, j, a, b], where j
    runs over the rings of the real and the mirrored halves for symmetric surfaces, a is the velocity component and b
    the vortex mesh coordinate.

    Parameters
    ----------
    surface : dict
        Surface dictionary.
    num_eval_points : int
        Number of evaluation points.
    num_output_components : int
        Size of the velocity component axis a. Use 1 for ring Jacobians that have been contracted over a.

    Returns
    -------
    dict of numpy array of int
        Flattened arrays, one entry per ring Jacobian entry, of the evaluation point index ("eval"), the panel index
        within the surface ("panel"), the velocity component ("a"), the vortex mesh coordinate ("b"), and the
        flattened index of the vortex mesh coordinate within the [nx_actual, ny_actual, 3] vortex mesh ("node").
    """
    nx, ny = surface["mesh"].shape[:2]
    nx_actual, ny_actual = _get_actual_mesh_size(surface)
    num_surfaces_to_compute = nx_actual // nx

    surf_idx, vertex_idx, eval_idx, i_idx, j_idx, a_idx, b_idx = np.meshgrid(
        np.arange(num_surfaces_to_compute),
        np.arange(4),
        np.arange(num_eval_points),
        np.arange(nx - 1),
        np.arange(ny_actual - 1),
        np.arange(num_output_components),
        np.arange(3),
        indexing="ij",
        sparse=True,
    )

    # Offsets of nodes A, B, C and D from the (i, j) node of each ring
    node_i = surf_idx * nx + i_idx + RING_NODE_I_OFFSETS[vertex_idx]
    node_j = j_idx + RING_NODE_J_OFFSETS[vertex_idx]
    panel = i_idx * (ny - 1) + _get_panel_j_map(surface)[j_idx]

    shape = np.broadcast_shapes(node_i.shape, node_j.shape, eval_idx.shape, a_idx.shape, b_idx.shape)
    return {
        "eval": np.broadcast_to(eval_idx, shape).ravel(),
        "panel": np.broadcast_to(panel, shape).ravel(),
        "a": np.broadcast_to(a_idx, shape).ravel(),
        "b": np.broadcast_to(b_idx, shape).ravel(),
        "node": np.broadcast_to((node_i * ny_actual + node_j) * 3 + b_idx, shape).ravel(),
    }


def _get_ring_jacobian_indices(surface, num_eval_points):
    """
    Get the indices of the vel_mtx entry and of the vortex mesh node that each ring Jacobian entry corresponds to.

    See _get_ring_jacobian_index_grids for the ordering of the ring Jacobian entries.

    Parameters
    ----------
    surface : dict
        Surface dictionary.
    num_eval_points : int
        Number of evaluation points.

    Returns
    -------
    rows : numpy array of int
        Flattened vel_mtx index of each Jacobian entry.
    eval_indices : numpy array of int
        Index of the evaluation point of each Jacobian entry.
    node_indices : numpy array of int
        Flattened index (within the [nx_actual, ny_actual, 3] vortex mesh) of the vortex mesh coordinate of each
        Jacobian entry.
    """
    nx, ny = surface["mesh"].shape[:2]
    grids = _get_ring_jacobian_index_grids(surface, num_eval_points)
    rows = (grids["eval"] * (nx - 1) * (ny - 1) + grids["panel"]) * 3 + grids["a"]
    return rows, grids["eval"], grids["node"]


def is_half_vortex_mesh_input(surface):
    """
    Check whether EvalVelMtxFromMesh takes only the real half of the vortex mesh of a surface as an input.

    For symmetric surfaces without ground effect, the mirrored half of the vortex mesh is the reflection of the real
    half across the symmetry plane, so EvalVelMtxFromMesh builds it internally. This halves the number of nonzero
    entries of the vel_mtx Jacobian with respect to the vortex mesh.

    Parameters
    ----------
    surface : dict
        Surface dictionary.

    Returns
    -------
    bool
        True if only the real half of the vortex mesh is an input.
    """
    return surface["symmetry"] and not surface.get("groundplane", False)


def get_half_vortex_mesh_src_indices(surface):
    """
    Get the indices of the real half of the full (mirrored) vortex mesh output by VortexMesh for a symmetric surface.

    Parameters
    ----------
    surface : dict
        Surface dictionary.

    Returns
    -------
    tuple of slice
        Indices into the [nx, 2 * ny - 1, 3] vortex mesh.
    """
    ny = surface["mesh"].shape[1]
    if _is_right_wing(surface):
        return om.slicer[:, ny - 1 :, :]
    return om.slicer[:, :ny, :]


def _get_full_mesh_node_map(surface):
    """
    Map the nodes of the full (mirrored) vortex mesh of a symmetric surface to the nodes of its real half.

    Parameters
    ----------
    surface : dict
        Surface dictionary.

    Returns
    -------
    half_j : numpy array of int
        For each spanwise index of the full vortex mesh, the spanwise index of the corresponding real half node.
    is_mirrored : numpy array of bool
        For each spanwise index of the full vortex mesh, whether the node is the reflection of the real half node.
    """
    ny = surface["mesh"].shape[1]
    full_j = np.arange(2 * ny - 1)
    if _is_right_wing(surface):
        # The real half is the last ny nodes, and the first ny - 1 nodes are its reflection in reverse order
        half_j = np.abs(full_j - (ny - 1))
        is_mirrored = full_j < ny - 1
    else:
        # The real half is the first ny nodes, and the last ny - 1 nodes are its reflection in reverse order
        half_j = np.where(full_j < ny, full_j, 2 * (ny - 1) - full_j)
        is_mirrored = full_j >= ny
    return half_j, is_mirrored


def _get_vortex_mesh_input_size(surface):
    """
    Get the size of the vortex mesh input of EvalVelMtxFromMesh and the fused AIC components for a surface.

    Parameters
    ----------
    surface : dict
        Surface dictionary.

    Returns
    -------
    tuple of int
        Shape of the vortex mesh input.
    """
    nx, ny = surface["mesh"].shape[:2]
    if is_half_vortex_mesh_input(surface):
        return (nx, ny, 3)
    nx_actual, ny_actual = _get_actual_mesh_size(surface)
    return (nx_actual, ny_actual, 3)


def _map_ring_jacobian_to_mesh_input(surface, node_indices):
    """
    Map ring Jacobian entries, which are derivatives with respect to the vectors from the vortex mesh nodes to the
    evaluation points, to derivatives with respect to the vortex mesh input.

    The vectors are eval_point - mesh_node, so the derivatives are negated. For half vortex mesh inputs, the nodes of
    the mirrored half map to the real half nodes they are reflections of, with the y coordinate negated.

    Parameters
    ----------
    surface : dict
        Surface dictionary.
    node_indices : numpy array of int
        Flattened index of the coordinate within the full [nx_actual, ny_actual, 3] vortex mesh of each entry.

    Returns
    -------
    cols : numpy array of int
        Flattened index of the coordinate within the vortex mesh input of each entry.
    signs : numpy array
        Factor to apply to each ring Jacobian entry.
    """
    nx_actual, ny_actual = _get_actual_mesh_size(surface)
    if not is_half_vortex_mesh_input(surface):
        return node_indices, -np.ones(node_indices.size)

    nx, ny = surface["mesh"].shape[:2]
    half_j, is_mirrored = _get_full_mesh_node_map(surface)
    node_i, node_j, coord = np.unravel_index(node_indices, (nx_actual, ny_actual, 3))
    cols = np.ravel_multi_index((node_i, half_j[node_j], coord), (nx, ny, 3))
    signs = np.where(is_mirrored[node_j] & (coord == 1), 1.0, -1.0)
    return cols, signs


def _build_full_vortex_mesh(surface, mesh):
    """
    Build the full vortex mesh of a surface from its vortex mesh input (see is_half_vortex_mesh_input).

    Parameters
    ----------
    surface : dict
        Surface dictionary.
    mesh : numpy array
        The vortex mesh input.

    Returns
    -------
    numpy array[nx_actual, ny_actual, 3]
        The full vortex mesh.
    """
    if not is_half_vortex_mesh_input(surface):
        return mesh
    half_j, is_mirrored = _get_full_mesh_node_map(surface)
    # np.take keeps the mesh C-contiguous, which the vortex kernels are much faster with
    full_mesh = np.take(mesh, half_j, axis=1)
    full_mesh[:, is_mirrored, 1] *= -1.0
    return full_mesh


def _compute_vectors_from_mesh(surface, mesh, eval_points):
    """
    Compute the components of the vectors from the full vortex mesh nodes of a surface to the evaluation points.

    Parameters
    ----------
    surface : dict
        Surface dictionary.
    mesh : numpy array
        The vortex mesh input (see is_half_vortex_mesh_input).
    eval_points : numpy array[num_eval_points, 3]
        The evaluation points.

    Returns
    -------
    tuple of numpy array[num_eval_points, nx_actual, ny_actual]
        Components of the vectors.
    """
    full_mesh = _build_full_vortex_mesh(surface, mesh)
    return tuple(eval_points[:, np.newaxis, np.newaxis, ii] - full_mesh[np.newaxis, :, :, ii] for ii in range(3))


class _EvalVelMtxBase(om.ExplicitComponent):
    """
    Base class for the components that compute the aerodynamic influence coefficient (AIC) matrices of the VLM.

    Each vel_mtx Jacobian is a sum of ring Jacobian entries (see _get_ring_jacobian_indices), where several ring
    entries can map to the same Jacobian entry. Subclasses declare their Jacobians with _declare_ring_partials, which
    precomputes that mapping.
    """

    def initialize(self):
        self.options.declare("surfaces", types=list)

        # (of, wrt, entry_indices, sign, csc_structure) for each Jacobian declared by _declare_ring_partials
        self._ring_partials = []

    def _declare_ring_partials(self, of, wrt, rows, cols, shape, sign):
        """
        Declare a sparse Jacobian that is the sum of ring Jacobian entries.

        Parameters
        ----------
        of, wrt : str
            Names of the output and input.
        rows, cols : numpy array of int
            Jacobian row and column of each ring Jacobian entry. Repeated (row, col) pairs are summed.
        shape : tuple of int
            Shape of the Jacobian.
        sign : float or numpy array
            Factor applied to the ring Jacobian entries, either a scalar or one per entry.
        """
        # Sorting the unique entries by column then row gives the CSC ordering.
        keys = cols.astype(np.int64) * shape[0] + rows
        unique_keys, entry_indices = np.unique(keys, return_inverse=True)
        jac_rows = unique_keys % shape[0]
        jac_cols = unique_keys // shape[0]

        # Sparse matrix subjacs have much faster matrix-vector products than subjacs declared with rows and cols.
        indptr = np.zeros(shape[1] + 1, dtype=int)
        np.cumsum(np.bincount(jac_cols, minlength=shape[1]), out=indptr[1:])
        jac = csc_matrix((np.ones(jac_rows.size), jac_rows, indptr), shape=shape)
        self.declare_partials(of, wrt, val=jac)

        self._ring_partials.append((of, wrt, entry_indices, sign, (jac.indices, jac.indptr, shape)))

    def _set_ring_partials(self, partials, of, ring_jacobians, wrt=None):
        """
        Set the Jacobians declared with _declare_ring_partials for an output (and optionally an input) from the ring
        Jacobian entries.
        """
        ring_jacobians = np.ravel(ring_jacobians)
        for jac_of, jac_wrt, entry_indices, sign, (indices, indptr, shape) in self._ring_partials:
            if jac_of != of or (wrt is not None and jac_wrt != wrt):
                continue
            jac_data = np.bincount(entry_indices, ring_jacobians * sign, minlength=indices.size)
            partials[of, jac_wrt] = csc_matrix((jac_data, indices, indptr), shape=shape)

    def _compute_vel_mtx(self, surface, r, alpha):
        """
        Compute the vel_mtx of a surface.

        Parameters
        ----------
        surface : dict
            Surface dictionary.
        r : tuple of numpy array[num_eval_points, nx_actual, ny_actual]
            Components of the vectors from the vortex mesh nodes to the evaluation points.
        alpha : float
            Angle of attack in degrees.

        Returns
        -------
        numpy array[num_eval_points, nx - 1, ny - 1, 3]
            The vel_mtx.
        """
        nx, ny = surface["mesh"].shape[:2]
        u = (np.cos(alpha * np.pi / 180.0), 0.0, np.sin(alpha * np.pi / 180.0))

        # Here, we compute the AIC terms from the four filaments that make up a ring around each panel. Thus, we are
        # using vortex rings to construct the AIC matrix. Later, we will convert these to horseshoe vortices to compute
        # the panel forces. With ground effect, the image of the surface in the ground plane has opposite circulation.
        rings = _compute_ring_velocities(_slice_components(r, (slice(None), slice(None, nx))), u)
        if surface.get("groundplane", False):
            image_rings = _compute_ring_velocities(_slice_components(r, (slice(None), slice(nx, None))), u)
            rings = tuple(ring - image_ring for ring, image_ring in zip(rings, image_rings))

        # If the surface is symmetric, add the contribution of the mirrored panels to the real ones.
        if surface["symmetry"]:
            rings = tuple(ring[:, :, : ny - 1] + ring[:, :, ny - 1 :][:, :, ::-1] for ring in rings)

            # If this is a right-hand symmetrical wing, we need to flip the "y" indexing
            if _is_right_wing(surface):
                rings = tuple(ring[:, :, ::-1] for ring in rings)

        return np.stack(rings, axis=-1)

    def _compute_vel_mtx_partials(self, surface, r, alpha):
        """
        Compute the ring Jacobian entries and the alpha derivatives of the vel_mtx of a surface.

        Parameters
        ----------
        surface : dict
            Surface dictionary.
        r : tuple of numpy array[num_eval_points, nx_actual, ny_actual]
            Components of the vectors from the vortex mesh nodes to the evaluation points.
        alpha : float
            Angle of attack in degrees.

        Returns
        -------
        ring_jacobians : numpy array[num_surfaces_to_compute, 4, num_eval_points, nx - 1, ny_actual - 1, 3, 3]
            Ring Jacobian entries, ordered as described in _get_ring_jacobian_index_grids.
        dvel_mtx_dalpha : numpy array[num_eval_points, ny - 1, 3]
            Derivative of the vel_mtx with respect to alpha, for the last row of panels.
        """
        nx, ny = surface["mesh"].shape[:2]
        cosa = np.cos(alpha * np.pi / 180.0)
        sina = np.sin(alpha * np.pi / 180.0)
        u = (cosa, 0.0, sina)
        # Derivative of the trailing vortex direction with respect to alpha (in degrees)
        u_deriv = (-sina * np.pi / 180.0, 0.0, cosa * np.pi / 180.0)

        if surface.get("groundplane", False):
            # The image of the surface in the ground plane has opposite circulation
            surfaces_to_compute = [
                _slice_components(r, (slice(None), slice(None, nx))),
                _slice_components(r, (slice(None), slice(nx, None))),
            ]
            vortex_mults = [1.0, -1.0]
        else:
            surfaces_to_compute = [r]
            vortex_mults = [1.0]

        ring_jacobians = []
        dvel_mtx_dalpha = np.zeros((r[0].shape[0], r[0].shape[2] - 1, 3))
        for surface_to_compute, vortex_mult in zip(surfaces_to_compute, vortex_mults):
            derivs = _compute_ring_jacobians(surface_to_compute, u)
            if vortex_mult != 1.0:
                derivs *= vortex_mult
            ring_jacobians.append(derivs)

            # The semi-infinite trailing vortices are the only terms that depend on alpha
            trailing_r = _slice_components(surface_to_compute, (slice(None), -1))
            trailing_n = _compute_norm(trailing_r)
            dres = _compute_semi_infinite_vortex_u_deriv(u, trailing_r, trailing_n, u_deriv)
            dvel_mtx_dalpha += vortex_mult * (dres[:, :-1] - dres[:, 1:])

        if surface["symmetry"]:
            dvel_mtx_dalpha = dvel_mtx_dalpha[:, : ny - 1, :] + dvel_mtx_dalpha[:, ny - 1 :, :][:, ::-1, :]

            # If this is a right-hand symmetrical wing, we need to flip the "y" indexing
            if _is_right_wing(surface):
                dvel_mtx_dalpha = dvel_mtx_dalpha[:, ::-1, :]

        if len(ring_jacobians) == 1:
            # Avoid copying the (large) ring Jacobians when there is no ground-plane image
            return ring_jacobians[0][np.newaxis], dvel_mtx_dalpha
        return np.stack(ring_jacobians), dvel_mtx_dalpha


class EvalVelMtx(_EvalVelMtxBase):
    """
    Computes the aerodynamic influence coefficient (AIC) matrix for the VLM
    analysis.

    This component is used in two places a given model, first to
    construct the AIC matrix using the collocation points as evaluation points,
    then to construct the AIC matrix where the force points are the evaluation
    points. The first matrix is used to solve for the circulations, while
    the second matrix is used to compute the forces acting on each panel.

    These calculations are rather complicated for a few reasons.
    Each surface interacts with every other surface, including itself.
    Also, in the general case, we have panel in both the spanwise and chordwise
    directions for all surfaces.
    Because of that, we need to compute the influence of each panel on every
    other panel, which results in rather large arrays for the
    intermediate calculations. Accordingly, the derivatives are complicated.

    The actual calcuations done here vary a fair bit in the case of symmetry.
    Not because the physics change, but because we need to account for a
    "ghost" version of the lifting surface, where we want to add the effects
    from the panels across the symmetry plane, but we don't want to actually
    use any of the evaluation points since we're not interested in the
    performance of this "ghost" version, since it's exactly symmetrical.
    This basically results in us looping through more calculations as if the
    panels were actually there.

    The calculations also vary when we consider ground effect.
    This is accomplished by mirroring a second copy of the mesh across
    the ground plane. The documentation has more detailed explanations.
    The ground effect is only implemented for symmetric wings.

    Parameters
    ----------
    alpha : float
        The angle of attack for the aircraft (all lifting surfaces) in degrees.
    vectors[num_eval_points, nx, ny, 3] : numpy array
        The vectors from the aerodynamic meshes to the evaluation points for
        every surface to every surface. For the symmetric case, the third
        dimension is length (2 * ny - 1). There is one of these arrays
        for each lifting surface in the problem.

    Returns
    -------
    vel_mtx[num_eval_points, nx - 1, ny - 1, 3] : numpy array
        The AIC matrix for the all lifting surfaces representing the aircraft.
        This has some sparsity pattern, but it is more dense than the FEM matrix
        and the entries have a wide range of magnitudes. One exists for each
        combination of surface name and evaluation points name.
    """

    def initialize(self):
        super().initialize()
        self.options.declare("eval_name", types=str)
        self.options.declare("num_eval_points", types=int)

    def setup(self):
        surfaces = self.options["surfaces"]
        eval_name = self.options["eval_name"]
        num_eval_points = self.options["num_eval_points"]

        self.add_input("alpha", val=1.0, units="deg", tags=["mphys_input"])
        self._ring_partials = []

        for surface in surfaces:
            nx, ny = surface["mesh"].shape[:2]
            name = surface["name"]
            nx_actual, ny_actual = _get_actual_mesh_size(surface)

            # Get the names for the vectors and vel_mtx. We have the lifting
            # surface name coming in here, as well as the eval_name.
            vectors_name = "{}_{}_vectors".format(name, eval_name)
            vel_mtx_name = "{}_{}_vel_mtx".format(name, eval_name)

            self.add_input(vectors_name, shape=(num_eval_points, nx_actual, ny_actual, 3), units="m")
            self.add_output(vel_mtx_name, shape=(num_eval_points, nx - 1, ny - 1, 3), units="1/m")

            rows, eval_indices, node_indices = _get_ring_jacobian_indices(surface, num_eval_points)
            mesh_size = nx_actual * ny_actual * 3
            vel_mtx_size = num_eval_points * (nx - 1) * (ny - 1) * 3
            self._declare_ring_partials(
                vel_mtx_name,
                vectors_name,
                rows,
                eval_indices * mesh_size + node_indices,
                (vel_mtx_size, num_eval_points * mesh_size),
                1.0,
            )
            _declare_alpha_partials(self, surface, vel_mtx_name, num_eval_points)

    def compute(self, inputs, outputs):
        eval_name = self.options["eval_name"]
        alpha = inputs["alpha"][0]

        for surface in self.options["surfaces"]:
            name = surface["name"]
            vectors_name = "{}_{}_vectors".format(name, eval_name)
            vel_mtx_name = "{}_{}_vel_mtx".format(name, eval_name)
            outputs[vel_mtx_name] = self._compute_vel_mtx(surface, _split_components(inputs[vectors_name]), alpha)

    def compute_partials(self, inputs, partials):
        eval_name = self.options["eval_name"]
        alpha = inputs["alpha"][0]

        for surface in self.options["surfaces"]:
            name = surface["name"]
            vectors_name = "{}_{}_vectors".format(name, eval_name)
            vel_mtx_name = "{}_{}_vel_mtx".format(name, eval_name)
            ring_jacobians, dvel_mtx_dalpha = self._compute_vel_mtx_partials(
                surface, _split_components(inputs[vectors_name]), alpha
            )
            self._set_ring_partials(partials, vel_mtx_name, ring_jacobians)
            partials[vel_mtx_name, "alpha"] = dvel_mtx_dalpha.ravel()


def _declare_alpha_partials(component, surface, vel_mtx_name, num_eval_points):
    """
    Declare the partials of a vel_mtx with respect to alpha.

    alpha only affects the direction of the semi-infinite trailing vortices, which only contribute to the last
    chordwise row of panels.
    """
    nx, ny = surface["mesh"].shape[:2]
    vel_mtx_indices = np.arange(num_eval_points * (nx - 1) * (ny - 1) * 3).reshape((num_eval_points, nx - 1, ny - 1, 3))
    alpha_rows = vel_mtx_indices[:, -1, :, :].flatten()
    component.declare_partials(vel_mtx_name, "alpha", rows=alpha_rows, cols=np.zeros_like(alpha_rows))


class EvalVelMtxFromMesh(_EvalVelMtxBase):
    """
    Computes the aerodynamic influence coefficient (AIC) matrix for the VLM analysis directly from the vortex meshes
    and the evaluation points.

    This is equivalent to a GetVectors component followed by an EvalVelMtx component, but it does not store the very
    large arrays of vectors from every vortex mesh node to every evaluation point as OpenMDAO variables. See EvalVelMtx
    for details of the calculations.

    Parameters
    ----------
    alpha : float
        The angle of attack for the aircraft (all lifting surfaces) in degrees.
    vortex_mesh[nx, ny, 3] : numpy array
        The vortex mesh of each lifting surface. For symmetric surfaces without ground effect, this is only the real
        half of the vortex mesh (see get_half_vortex_mesh_src_indices), which is reflected across the symmetry plane
        internally. Otherwise, it includes the mirrored copies of the mesh about the symmetry plane (for symmetric
        surfaces, ny is 2 * ny - 1) and the ground plane (with ground effect, nx is 2 * nx).
    eval_name[num_eval_points, 3] : numpy array
        The evaluation points, either collocation or force points.

    Returns
    -------
    vel_mtx[num_eval_points, nx - 1, ny - 1, 3] : numpy array
        The AIC matrix for each lifting surface and evaluation points name.
    """

    def initialize(self):
        super().initialize()
        self.options.declare("eval_name", types=str)
        self.options.declare("num_eval_points", types=int)

    def setup(self):
        surfaces = self.options["surfaces"]
        eval_name = self.options["eval_name"]
        num_eval_points = self.options["num_eval_points"]

        self.add_input("alpha", val=1.0, units="deg", tags=["mphys_input"])
        self.add_input(eval_name, val=np.zeros((num_eval_points, 3)), units="m")
        self._ring_partials = []

        for surface in surfaces:
            nx, ny = surface["mesh"].shape[:2]
            name = surface["name"]
            mesh_name = name + "_vortex_mesh"
            vel_mtx_name = "{}_{}_vel_mtx".format(name, eval_name)
            mesh_shape = _get_vortex_mesh_input_size(surface)

            self.add_input(mesh_name, val=np.zeros(mesh_shape), units="m")
            self.add_output(vel_mtx_name, shape=(num_eval_points, nx - 1, ny - 1, 3), units="1/m")

            # The derivatives with respect to the evaluation points are the ring Jacobians summed over the nodes.
            rows, eval_indices, node_indices = _get_ring_jacobian_indices(surface, num_eval_points)
            vel_mtx_size = num_eval_points * (nx - 1) * (ny - 1) * 3
            mesh_cols, mesh_signs = _map_ring_jacobian_to_mesh_input(surface, node_indices)
            self._declare_ring_partials(
                vel_mtx_name, mesh_name, rows, mesh_cols, (vel_mtx_size, int(np.prod(mesh_shape))), mesh_signs
            )
            self._declare_ring_partials(
                vel_mtx_name,
                eval_name,
                rows,
                eval_indices * 3 + node_indices % 3,
                (vel_mtx_size, num_eval_points * 3),
                1.0,
            )
            _declare_alpha_partials(self, surface, vel_mtx_name, num_eval_points)

    def _compute_vectors(self, inputs, surface):
        """
        Compute the components of the vectors from the vortex mesh nodes of a surface to the evaluation points.
        """
        mesh = inputs[surface["name"] + "_vortex_mesh"]
        return _compute_vectors_from_mesh(surface, mesh, inputs[self.options["eval_name"]])

    def compute(self, inputs, outputs):
        eval_name = self.options["eval_name"]
        alpha = inputs["alpha"][0]

        for surface in self.options["surfaces"]:
            vel_mtx_name = "{}_{}_vel_mtx".format(surface["name"], eval_name)
            outputs[vel_mtx_name] = self._compute_vel_mtx(surface, self._compute_vectors(inputs, surface), alpha)

    def compute_partials(self, inputs, partials):
        eval_name = self.options["eval_name"]
        alpha = inputs["alpha"][0]

        for surface in self.options["surfaces"]:
            vel_mtx_name = "{}_{}_vel_mtx".format(surface["name"], eval_name)
            vectors = self._compute_vectors(inputs, surface)
            ring_jacobians, dvel_mtx_dalpha = self._compute_vel_mtx_partials(surface, vectors, alpha)
            self._set_ring_partials(partials, vel_mtx_name, ring_jacobians)
            partials[vel_mtx_name, "alpha"] = dvel_mtx_dalpha.ravel()


def _get_surface_panel_offsets(surfaces):
    """
    Get the index of the first panel of each surface in the VLM system, and the total number of panels.

    Parameters
    ----------
    surfaces : list of dict
        Surface dictionaries.

    Returns
    -------
    offsets : list of int
        Index of the first panel of each surface.
    system_size : int
        Total number of panels.
    """
    offsets = []
    system_size = 0
    for surface in surfaces:
        nx, ny = surface["mesh"].shape[:2]
        offsets.append(system_size)
        system_size += (nx - 1) * (ny - 1)
    return offsets, system_size


def _contract_velocity_components(ring_jacobians, normals):
    """
    Contract ring Jacobians with the normals at their evaluation points over the velocity components.

    This is np.einsum("svexyab,ea->svexyb", ring_jacobians, normals), written as explicit multiply-adds because they are
    several times faster.

    Parameters
    ----------
    ring_jacobians : numpy array[num_surfaces_to_compute, 4, num_eval_points, nx - 1, ny_actual - 1, 3, 3]
        Ring Jacobians, see _get_ring_jacobian_index_grids.
    normals : numpy array[num_eval_points, 3]
        Normals at the evaluation points.

    Returns
    -------
    numpy array[num_surfaces_to_compute, 4, num_eval_points, nx - 1, ny_actual - 1, 3]
        The contracted ring Jacobians.
    """
    weights = normals[np.newaxis, np.newaxis, :, np.newaxis, np.newaxis, :, np.newaxis]
    contracted = ring_jacobians[..., 0, :] * weights[..., 0, :]
    for aa in range(1, 3):
        contracted += ring_jacobians[..., aa, :] * weights[..., aa, :]
    return contracted


class VLMMtxRHSFromMesh(_EvalVelMtxBase):
    """
    Computes the VLM AIC matrix and right-hand side directly from the vortex meshes, the collocation points and the
    panel normals.

    This is equivalent to an EvalVelMtxFromMesh component (with the collocation points as evaluation points) followed
    by a VLMMtxRHSComp component, but it does not store the vel_mtx arrays as OpenMDAO variables, and its partials
    with respect to the vortex meshes are three times sparser than those of the vel_mtx.

    Parameters
    ----------
    alpha : float
        The angle of attack for the aircraft (all lifting surfaces) in degrees.
    coll_pts[system_size, 3] : numpy array
        The collocation points of all lifting surfaces.
    freestream_velocities[system_size, 3] : numpy array
        The freestream velocities at the collocation points.
    vortex_mesh[nx, ny, 3] : numpy array
        The vortex mesh of each lifting surface (see EvalVelMtxFromMesh).
    normals[nx-1, ny-1, 3] : numpy array
        The normal vector of each panel of each lifting surface.

    Returns
    -------
    mtx[system_size, system_size] : numpy array
        The AIC matrix of the VLM linear system for the circulations, i.e. the normal velocity at each collocation
        point induced by each unit-strength vortex ring.
    rhs[system_size] : numpy array
        The right-hand side of the VLM linear system, i.e. minus the normal freestream velocity at each collocation
        point.
    """

    def setup(self):
        surfaces = self.options["surfaces"]
        self.panel_offsets, system_size = _get_surface_panel_offsets(surfaces)
        self.system_size = system_size

        self.add_input("alpha", val=1.0, units="deg", tags=["mphys_input"])
        self.add_input("coll_pts", val=np.zeros((system_size, 3)), units="m")
        self.add_input("freestream_velocities", shape=(system_size, 3), units="m/s")
        self.add_output("mtx", shape=(system_size, system_size), units="1/m")
        self.add_output("rhs", shape=system_size, units="m/s")
        self._ring_partials = []

        mtx_size = system_size * system_size
        coll_pts_rows = []
        coll_pts_cols = []
        alpha_rows = []
        self.normals_csc_structures = dict()
        for surface, offset in zip(surfaces, self.panel_offsets):
            nx, ny = surface["mesh"].shape[:2]
            num_panels = (nx - 1) * (ny - 1)
            name = surface["name"]
            mesh_name = name + "_vortex_mesh"
            normals_name = name + "_normals"
            mesh_shape = _get_vortex_mesh_input_size(surface)

            self.add_input(mesh_name, val=np.zeros(mesh_shape), units="m")
            self.add_input(normals_name, shape=(nx - 1, ny - 1, 3))

            # mtx[e, offset + p] = sum_a vel_mtx[e, p, a] * normals[e, a], so the vortex mesh and collocation point
            # partials are the ring Jacobians contracted with the normals over the velocity components.
            grids = _get_ring_jacobian_index_grids(surface, system_size, num_output_components=1)
            rows = grids["eval"] * system_size + offset + grids["panel"]
            mesh_cols, mesh_signs = _map_ring_jacobian_to_mesh_input(surface, grids["node"])
            self._declare_ring_partials(
                "mtx", mesh_name, rows, mesh_cols, (mtx_size, int(np.prod(mesh_shape))), mesh_signs
            )
            coll_pts_rows.append(rows)
            coll_pts_cols.append(grids["eval"] * 3 + grids["b"])

            # The alpha partials are nonzero for the last row of panels of each surface
            panels = np.arange(num_panels).reshape((nx - 1, ny - 1))
            alpha_rows.append((np.arange(system_size)[:, np.newaxis] * system_size + offset + panels[-1]).ravel())

            # d mtx[e, :] / d normals[e] = vel_mtx[e, :, :] for the collocation points e of this surface
            mtx_indices = np.arange(mtx_size).reshape((system_size, system_size))
            normals_indices = np.arange(num_panels * 3).reshape((num_panels, 3))
            self.normals_csc_structures[name] = declare_csc_partials(
                self,
                "mtx",
                normals_name,
                rows=np.broadcast_to(
                    mtx_indices[offset : offset + num_panels, :, np.newaxis], (num_panels, system_size, 3)
                ),
                cols=np.broadcast_to(normals_indices[:, np.newaxis, :], (num_panels, system_size, 3)),
                shape=(mtx_size, num_panels * 3),
            )
            self.declare_partials(
                "rhs",
                normals_name,
                rows=np.repeat(np.arange(offset, offset + num_panels), 3),
                cols=normals_indices.ravel(),
            )

        self._declare_ring_partials(
            "mtx",
            "coll_pts",
            np.concatenate(coll_pts_rows),
            np.concatenate(coll_pts_cols),
            (mtx_size, system_size * 3),
            1.0,
        )
        self.alpha_rows = np.concatenate(alpha_rows)
        self.declare_partials("mtx", "alpha", rows=self.alpha_rows, cols=np.zeros_like(self.alpha_rows))
        self.declare_partials(
            "rhs", "freestream_velocities", rows=np.repeat(np.arange(system_size), 3), cols=np.arange(system_size * 3)
        )

    def _get_normals(self, inputs):
        """
        Get the normals of all the panels of all the surfaces.
        """
        return np.concatenate(
            [inputs[surface["name"] + "_normals"].reshape((-1, 3)) for surface in self.options["surfaces"]]
        )

    def _compute_vel_mtx_all(self, inputs, surface):
        """
        Compute the vel_mtx of a surface, with the panels of the surface flattened, and the vectors used to compute it.
        """
        vectors = _compute_vectors_from_mesh(surface, inputs[surface["name"] + "_vortex_mesh"], inputs["coll_pts"])
        vel_mtx = self._compute_vel_mtx(surface, vectors, inputs["alpha"][0])
        return vel_mtx.reshape((self.system_size, -1, 3)), vectors

    def compute(self, inputs, outputs):
        normals = self._get_normals(inputs)
        for surface, offset in zip(self.options["surfaces"], self.panel_offsets):
            vel_mtx, _ = self._compute_vel_mtx_all(inputs, surface)
            outputs["mtx"][:, offset : offset + vel_mtx.shape[1]] = np.einsum("epa,ea->ep", vel_mtx, normals)
        outputs["rhs"] = -np.einsum("ea,ea->e", inputs["freestream_velocities"], normals)

    def compute_partials(self, inputs, partials):
        system_size = self.system_size
        alpha = inputs["alpha"][0]
        normals = self._get_normals(inputs)

        coll_pts_ring_jacobians = []
        dmtx_dalpha = []
        vel_mtx_all = np.empty((system_size, system_size, 3))
        for surface, offset in zip(self.options["surfaces"], self.panel_offsets):
            name = surface["name"]
            vel_mtx, vectors = self._compute_vel_mtx_all(inputs, surface)
            vel_mtx_all[:, offset : offset + vel_mtx.shape[1]] = vel_mtx
            ring_jacobians, dvel_mtx_dalpha = self._compute_vel_mtx_partials(surface, vectors, alpha)

            # Contract the ring Jacobians with the normals of the evaluation points over the velocity components
            ring_jacobians = _contract_velocity_components(ring_jacobians, normals)
            self._set_ring_partials(partials, "mtx", ring_jacobians, wrt=name + "_vortex_mesh")
            coll_pts_ring_jacobians.append(ring_jacobians.ravel())
            dmtx_dalpha.append(np.einsum("epa,ea->ep", dvel_mtx_dalpha, normals).ravel())

        # d mtx[e, :] / d normals[e] = vel_mtx[e, :, :], for the collocation points e of each surface
        for surface, offset in zip(self.options["surfaces"], self.panel_offsets):
            name = surface["name"]
            nx, ny = surface["mesh"].shape[:2]
            num_panels = (nx - 1) * (ny - 1)
            set_csc_partials(
                partials,
                "mtx",
                name + "_normals",
                self.normals_csc_structures[name],
                vel_mtx_all[offset : offset + num_panels],
            )
            partials["rhs", name + "_normals"] = -inputs["freestream_velocities"][offset : offset + num_panels].ravel()

        self._set_ring_partials(partials, "mtx", np.concatenate(coll_pts_ring_jacobians), wrt="coll_pts")
        partials["mtx", "alpha"] = np.concatenate(dmtx_dalpha)
        partials["rhs", "freestream_velocities"] = -normals.ravel()


class EvalVelocitiesFromMesh(_EvalVelMtxBase):
    """
    Computes the velocities at the force points directly from the vortex meshes and the horseshoe circulations.

    This is equivalent to an EvalVelMtxFromMesh component (with the force points as evaluation points) followed by an
    EvalVelocities component, but it does not store the vel_mtx arrays as OpenMDAO variables, and its partials with
    respect to the vortex meshes are dense blocks rather than much larger sparse matrices.

    Parameters
    ----------
    alpha : float
        The angle of attack for the aircraft (all lifting surfaces) in degrees.
    force_pts[system_size, 3] : numpy array
        The force points of all lifting surfaces.
    freestream_velocities[system_size, 3] : numpy array
        The freestream velocities at the force points.
    circulations[system_size] : numpy array
        The horseshoe vortex circulations.
    vortex_mesh[nx, ny, 3] : numpy array
        The vortex mesh of each lifting surface (see EvalVelMtxFromMesh).

    Returns
    -------
    force_pts_velocities[system_size, 3] : numpy array
        The sum of the freestream velocities and the velocities induced by the circulations at the force points.
    """

    def setup(self):
        surfaces = self.options["surfaces"]
        self.panel_offsets, system_size = _get_surface_panel_offsets(surfaces)
        self.system_size = system_size

        self.add_input("alpha", val=1.0, units="deg", tags=["mphys_input"])
        self.add_input("force_pts", val=np.zeros((system_size, 3)), units="m")
        self.add_input("freestream_velocities", shape=(system_size, 3), units="m/s")
        self.add_input("circulations", shape=system_size, units="m**2/s", tags=["mphys_coupling"])
        self.add_output("force_pts_velocities", shape=(system_size, 3), units="m/s")

        self.panel_j_maps = dict()
        for surface in surfaces:
            mesh_name = surface["name"] + "_vortex_mesh"
            self.add_input(mesh_name, val=np.zeros(_get_vortex_mesh_input_size(surface)), units="m")
            self.panel_j_maps[surface["name"]] = _get_panel_j_map(surface)

            # Every velocity depends on every vortex mesh node of every surface
            self.declare_partials("force_pts_velocities", mesh_name)

        # Each velocity only depends on its own force point, and on every circulation
        velocity_indices = np.arange(system_size * 3).reshape((system_size, 3))
        self.declare_partials(
            "force_pts_velocities",
            "force_pts",
            rows=np.repeat(velocity_indices, 3, axis=1).ravel(),
            cols=np.tile(velocity_indices, (1, 3)).ravel(),
        )
        self.declare_partials("force_pts_velocities", "circulations")
        self.declare_partials("force_pts_velocities", "alpha")
        self.declare_partials(
            "force_pts_velocities",
            "freestream_velocities",
            val=1.0,
            rows=np.arange(system_size * 3),
            cols=np.arange(system_size * 3),
        )

    def _compute_vel_mtx_all(self, inputs, surface):
        """
        Compute the vel_mtx of a surface, with the panels of the surface flattened, and the vectors used to compute it.
        """
        vectors = _compute_vectors_from_mesh(surface, inputs[surface["name"] + "_vortex_mesh"], inputs["force_pts"])
        vel_mtx = self._compute_vel_mtx(surface, vectors, inputs["alpha"][0])
        return vel_mtx.reshape((self.system_size, -1, 3)), vectors

    def compute(self, inputs, outputs):
        circulations = inputs["circulations"]
        velocities = inputs["freestream_velocities"].copy()
        for surface, offset in zip(self.options["surfaces"], self.panel_offsets):
            vel_mtx, _ = self._compute_vel_mtx_all(inputs, surface)
            velocities += np.einsum("epa,p->ea", vel_mtx, circulations[offset : offset + vel_mtx.shape[1]])
        outputs["force_pts_velocities"] = velocities

    def compute_partials(self, inputs, partials):
        system_size = self.system_size
        alpha = inputs["alpha"][0]
        circulations = inputs["circulations"]

        dvel_dcirc = np.zeros((system_size, 3, system_size))
        dvel_dalpha = np.zeros((system_size, 3))
        dvel_dpts = np.zeros((system_size, 3, 3))
        for surface, offset in zip(self.options["surfaces"], self.panel_offsets):
            name = surface["name"]
            nx, ny = surface["mesh"].shape[:2]
            num_panels = (nx - 1) * (ny - 1)
            nx_actual, ny_actual = _get_actual_mesh_size(surface)
            surface_circulations = circulations[offset : offset + num_panels].reshape((nx - 1, ny - 1))

            vel_mtx, vectors = self._compute_vel_mtx_all(inputs, surface)
            ring_jacobians, dvel_mtx_dalpha = self._compute_vel_mtx_partials(surface, vectors, alpha)
            dvel_dcirc[:, :, offset : offset + num_panels] = vel_mtx.transpose((0, 2, 1))
            dvel_dalpha += np.einsum("epa,p->ea", dvel_mtx_dalpha, surface_circulations[-1])

            # Weight each ring Jacobian by the circulation of the panel it contributes to, then sum the
            # contributions of the rings to each node of the full vortex mesh.
            ring_circulations = surface_circulations[:, self.panel_j_maps[name]]
            ring_jacobians = (
                ring_jacobians * ring_circulations[np.newaxis, np.newaxis, np.newaxis, :, :, np.newaxis, np.newaxis]
            )
            node_jacobians = np.zeros((system_size, nx_actual, ny_actual, 3, 3))
            for surface_idx in range(ring_jacobians.shape[0]):
                for vertex_idx in range(4):
                    node_i = surface_idx * nx + RING_NODE_I_OFFSETS[vertex_idx]
                    node_j = RING_NODE_J_OFFSETS[vertex_idx]
                    node_jacobians[:, node_i : node_i + nx - 1, node_j : node_j + ny_actual - 1] += ring_jacobians[
                        surface_idx, vertex_idx
                    ]

            # The vectors are force_point - mesh_node
            dvel_dpts += node_jacobians.sum(axis=(1, 2))
            node_jacobians *= -1.0
            if is_half_vortex_mesh_input(surface):
                # Add the derivatives with respect to the mirrored nodes to those of the real nodes they are
                # reflections of, where the reflection negates the y coordinate.
                half_j, is_mirrored = _get_full_mesh_node_map(surface)
                node_jacobians[:, :, is_mirrored, :, 1] *= -1.0
                half_jacobians = np.zeros((system_size, nx, ny, 3, 3))
                half_jacobians[:, :, half_j[~is_mirrored]] += node_jacobians[:, :, ~is_mirrored]
                half_jacobians[:, :, half_j[is_mirrored]] += node_jacobians[:, :, is_mirrored]
                node_jacobians = half_jacobians

            # [eval point, a, node coordinates]
            partials["force_pts_velocities", name + "_vortex_mesh"] = node_jacobians.transpose((0, 3, 1, 2, 4)).reshape(
                (system_size * 3, -1)
            )

        partials["force_pts_velocities", "circulations"] = dvel_dcirc.reshape((system_size * 3, system_size))
        partials["force_pts_velocities", "alpha"] = dvel_dalpha.reshape((system_size * 3, 1))
        partials["force_pts_velocities", "force_pts"] = dvel_dpts.ravel()


def _add_vortex_mesh_component(group, subsystem_name, component, surfaces, promotes_inputs):
    """
    Add a component that takes vortex mesh inputs (see is_half_vortex_mesh_input) to a group, and connect it to the
    promoted vortex meshes of the group.
    """
    full_mesh_names = []
    for surface in surfaces:
        if not is_half_vortex_mesh_input(surface):
            full_mesh_names.append(surface["name"] + "_vortex_mesh")

    group.add_subsystem(
        subsystem_name, component, promotes_inputs=promotes_inputs + full_mesh_names, promotes_outputs=["*"]
    )

    for surface in surfaces:
        if is_half_vortex_mesh_input(surface):
            mesh_name = surface["name"] + "_vortex_mesh"
            group.connect(
                mesh_name,
                "{}.{}".format(subsystem_name, mesh_name),
                src_indices=get_half_vortex_mesh_src_indices(surface),
            )


def add_eval_vel_mtx_from_mesh(group, subsystem_name, surfaces, num_eval_points, eval_name, promotes_inputs):
    """
    Add an EvalVelMtxFromMesh component to a group and connect it to the promoted vortex meshes of the group.

    Parameters
    ----------
    group : om.Group
        The group to add the component to. The vortex meshes output by VortexMesh must be promoted to this group.
    subsystem_name : str
        Name of the component.
    surfaces : list of dict
        Surface dictionaries.
    num_eval_points : int
        Number of evaluation points.
    eval_name : str
        Name of the evaluation points input.
    promotes_inputs : list of str
        Inputs to promote, other than the vortex meshes.
    """
    component = EvalVelMtxFromMesh(surfaces=surfaces, num_eval_points=num_eval_points, eval_name=eval_name)
    _add_vortex_mesh_component(group, subsystem_name, component, surfaces, promotes_inputs)


def add_vlm_mtx_rhs_from_mesh(group, subsystem_name, surfaces, promotes_inputs):
    """
    Add a VLMMtxRHSFromMesh component to a group and connect it to the promoted vortex meshes of the group.

    Parameters
    ----------
    group : om.Group
        The group to add the component to. The vortex meshes output by VortexMesh must be promoted to this group.
    subsystem_name : str
        Name of the component.
    surfaces : list of dict
        Surface dictionaries.
    promotes_inputs : list of str
        Inputs to promote, other than the vortex meshes.
    """
    _add_vortex_mesh_component(group, subsystem_name, VLMMtxRHSFromMesh(surfaces=surfaces), surfaces, promotes_inputs)


def add_eval_velocities_from_mesh(group, subsystem_name, surfaces, promotes_inputs):
    """
    Add an EvalVelocitiesFromMesh component to a group and connect it to the promoted vortex meshes of the group.

    Parameters
    ----------
    group : om.Group
        The group to add the component to. The vortex meshes output by VortexMesh must be promoted to this group.
    subsystem_name : str
        Name of the component.
    surfaces : list of dict
        Surface dictionaries.
    promotes_inputs : list of str
        Inputs to promote, other than the vortex meshes.
    """
    component = EvalVelocitiesFromMesh(surfaces=surfaces)
    _add_vortex_mesh_component(group, subsystem_name, component, surfaces, promotes_inputs)
