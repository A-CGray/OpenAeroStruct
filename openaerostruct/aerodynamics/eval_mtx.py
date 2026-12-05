import numpy as np

import openmdao.api as om
from scipy.sparse import csc_matrix

try:
    # OpenMDAO 3.41 added subjacs stored as scipy sparse matrices, whose matrix-vector products are much faster than
    # those of subjacs declared with rows and cols.
    from openmdao.jacobians.subjac import CSCSubjac  # noqa: F401

    IS_SPARSE_SUBJAC_SUPPORTED = True
except ImportError:
    IS_SPARSE_SUBJAC_SUPPORTED = False


tol = 1e-10
FOUR_PI = 4.0 * np.pi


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


def _compute_finite_vortex(r1, n1, r2, n2):
    """
    Compute the velocity induced at the evaluation points by unit-strength finite vortex filaments.

    Parameters
    ----------
    r1, r2 : tuple of numpy array
        Components of the vectors from the start and end of the filaments to the evaluation points.
    n1, n2 : numpy array
        Norms of r1 and r2.

    Returns
    -------
    numpy array[..., 3]
        The induced velocities.
    """
    cross, f, _, _ = _compute_finite_vortex_terms(r1, n1, r2, n2)
    return np.stack([f * cross[0], f * cross[1], f * cross[2]], axis=-1)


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
    numpy array[..., 3]
        The induced velocities.
    """
    u_x_r = _compute_cross_components(u, r)
    u_d_r = u[0] * r[0] + u[1] * r[1] + u[2] * r[2]
    g = 1.0 / (n * (n - u_d_r) * FOUR_PI)
    return np.stack([g * u_x_r[0], g * u_x_r[1], g * u_x_r[2]], axis=-1)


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


def _compute_ring_velocities(vectors, u):
    """
    Compute the velocity induced at the evaluation points by each unit-strength vortex ring of a lattice.

    Each ring is made of four filaments, with A = (i, j + 1), B = (i, j), C = (i + 1, j) and D = (i + 1, j + 1).
    Neighbouring rings share filaments, so the velocity induced by each spanwise filament (H, from (i, j + 1) to
    (i, j)) and each chordwise filament (V, from (i, j) to (i + 1, j)) is computed once and the ring velocity is
    H[i, j] - H[i + 1, j] + V[i, j] - V[i, j + 1]. The last row of rings is a horseshoe: its rear filament is replaced
    by two semi-infinite filaments trailing from the trailing edge nodes along u.

    Parameters
    ----------
    vectors : numpy array[num_eval_points, nx, ny, 3]
        Vectors from the lattice nodes to the evaluation points.
    u : tuple of float
        Direction of the trailing semi-infinite vortices.

    Returns
    -------
    numpy array[num_eval_points, nx - 1, ny - 1, 3]
        Velocity induced by each ring.
    """
    r = _split_components(vectors)
    n = _compute_norm(r)

    span_vel = _compute_finite_vortex(
        _slice_components(r, (slice(None), slice(None, -1), slice(1, None))),
        n[:, :-1, 1:],
        _slice_components(r, (slice(None), slice(None, -1), slice(None, -1))),
        n[:, :-1, :-1],
    )
    chord_vel = _compute_finite_vortex(
        _slice_components(r, (slice(None), slice(None, -1))),
        n[:, :-1],
        _slice_components(r, (slice(None), slice(1, None))),
        n[:, 1:],
    )
    trailing_vel = _compute_semi_infinite_vortex(u, _slice_components(r, (slice(None), -1)), n[:, -1])

    rings = chord_vel[:, :, :-1] - chord_vel[:, :, 1:]
    rings += span_vel
    rings[:, :-1] -= span_vel[:, 1:]
    rings[:, -1] += trailing_vel[:, :-1] - trailing_vel[:, 1:]
    return rings


def _compute_ring_jacobians(vectors, u):
    """
    Compute the Jacobians of the velocity induced by each unit-strength vortex ring with respect to its four nodes.

    See _compute_ring_velocities for the ring and filament definitions.

    Parameters
    ----------
    vectors : numpy array[num_eval_points, nx, ny, 3]
        Vectors from the lattice nodes to the evaluation points.
    u : tuple of float
        Direction of the trailing semi-infinite vortices.

    Returns
    -------
    numpy array[4, num_eval_points, nx - 1, ny - 1, 3, 3]
        Jacobians of the ring velocities with respect to the vectors at nodes A, B, C and D.
    """
    r = _split_components(vectors)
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


class EvalVelMtx(om.ExplicitComponent):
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
        self.options.declare("surfaces", types=list)
        self.options.declare("eval_name", types=str)
        self.options.declare("num_eval_points", types=int)

    def setup(self):
        surfaces = self.options["surfaces"]
        eval_name = self.options["eval_name"]
        num_eval_points = self.options["num_eval_points"]

        self.add_input("alpha", val=1.0, units="deg", tags=["mphys_input"])

        self.surface_indices_repeated = dict()
        self.vel_mtx_jac_entry_indices = dict()
        self.vel_mtx_jac_csc_structure = dict()

        for surface in surfaces:
            mesh = surface["mesh"]
            nx = mesh.shape[0]
            ny = mesh.shape[1]
            name = surface["name"]

            ground_effect = surface.get("groundplane", False)

            # Get the names for the vectors and vel_mtx. We have the lifting
            # surface name coming in here, as well as the eval_name.
            vectors_name = "{}_{}_vectors".format(name, eval_name)
            vel_mtx_name = "{}_{}_vel_mtx".format(name, eval_name)

            # Here we set up the rows and cols for the sparse Jacobians.

            # The logic differs if the surface is symmetric or not, due to the
            # existence of the "ghost" surface; the reflection of the actual.
            if ground_effect:
                nx_actual = 2 * nx
            else:
                nx_actual = nx
            if surface["symmetry"]:
                ny_actual = 2 * ny - 1
                duplicate_jac_entry_idx_set_1 = np.array([], int)
                duplicate_jac_entry_idx_set_2 = np.array([], int)
                jac_start_ind_running_total = 0
            else:
                ny_actual = ny

            self.add_input(vectors_name, shape=(num_eval_points, nx_actual, ny_actual, 3), units="m")

            # Get an array of indices representing the number of entries
            # in the vectors array.
            vectors_indices = np.arange(num_eval_points * nx_actual * ny_actual * 3).reshape(
                (num_eval_points, nx_actual, ny_actual, 3)
            )
            vel_mtx_indices = np.arange(num_eval_points * (nx - 1) * (ny - 1) * 3).reshape(
                (num_eval_points, nx - 1, ny - 1, 3)
            )
            vel_mtx_idx_expanded = np.arange(num_eval_points * (nx - 1) * (ny - 1) * 3 * 3).reshape(
                (num_eval_points, nx - 1, ny - 1, 3, 3)
            )
            aic_base = np.einsum("ijkl,m->ijklm", vel_mtx_indices, np.ones(3, int))
            aic_len = np.sum(np.prod(aic_base.shape))

            if ground_effect:
                # mirrored surface along the x mesh direction
                surfaces_to_compute = [vectors_indices[:, :nx, :], vectors_indices[:, nx:, :]]
            else:
                surfaces_to_compute = [vectors_indices[:, :, :]]

            rows = np.array([], int)
            cols = np.array([], int)

            for surface_to_compute in surfaces_to_compute:
                inds_A = surface_to_compute[:, 0:-1, 1:, :]
                inds_B = surface_to_compute[:, 0:-1, 0:-1, :]
                inds_C = surface_to_compute[:, 1:, 0:-1, :]
                inds_D = surface_to_compute[:, 1:, 1:, :]
                vertices_to_compute = [inds_A, inds_B, inds_C, inds_D]
                # symmetric meshes end up with duplicated jacobian entries that need to be deleted later
                # vertices A and D duplicate their last entries y-wise
                # vertices B and C duplicate their first entries y-wise
                jac_dup_sets = [1, 2, 2, 1]
                for ivert, vertex_to_compute in enumerate(vertices_to_compute):
                    jac_dup_set = jac_dup_sets[ivert]
                    if surface["symmetry"]:
                        rows = np.concatenate([rows, aic_base.flatten()])
                        cols = np.concatenate(
                            [
                                cols,
                                np.einsum(
                                    "ijkm,l->ijklm", vertex_to_compute[:, :, : ny - 1, :], np.ones(3, int)
                                ).flatten(),
                            ]
                        )
                        if jac_dup_set == 1:
                            duplicate_jac_entry_idx_set_1 = np.concatenate(
                                [
                                    duplicate_jac_entry_idx_set_1,
                                    jac_start_ind_running_total + vel_mtx_idx_expanded[:, :, -1, :, :].flatten(),
                                ]
                            )
                        jac_start_ind_running_total += aic_len

                        rows = np.concatenate([rows, aic_base[:, :, ::-1, :].flatten()])
                        cols = np.concatenate(
                            [
                                cols,
                                np.einsum(
                                    "ijkm,l->ijklm", vertex_to_compute[:, :, ny - 1 :, :], np.ones(3, int)
                                ).flatten(),
                            ]
                        )
                        if jac_dup_set == 2:
                            duplicate_jac_entry_idx_set_2 = np.concatenate(
                                [
                                    duplicate_jac_entry_idx_set_2,
                                    jac_start_ind_running_total + vel_mtx_idx_expanded[:, :, 0, :, :].flatten(),
                                ]
                            )
                        jac_start_ind_running_total += aic_len

                    else:
                        rows = np.concatenate([rows, aic_base.flatten()])
                        cols = np.concatenate(
                            [cols, np.einsum("ijkm,l->ijklm", vertex_to_compute[:, :, :, :], np.ones(3, int)).flatten()]
                        )

            if surface["symmetry"]:
                # need to determine the location of duplicate indices, knock them out, and save the locations for compute_partials
                self.surface_indices_repeated[name] = [
                    duplicate_jac_entry_idx_set_1.copy(),
                    duplicate_jac_entry_idx_set_2.copy(),
                ]

                is_kept = np.ones(cols.size, dtype=bool)
                is_kept[duplicate_jac_entry_idx_set_2] = False
                entry_indices = np.flatnonzero(is_kept)
                cols = cols[is_kept]
                rows = rows[is_kept]

                # If this is a right-hand symmetrical wing, we need to flip the "y" indexing
                right_wing = abs(surface["mesh"][0, 0, 1]) < abs(surface["mesh"][0, -1, 1])
                if right_wing:
                    flipped_vel_mtx_indices = vel_mtx_indices[:, :, ::-1, :]
                    flipped_rows = flipped_vel_mtx_indices.flatten()[rows]
                    rows = flipped_rows
            else:
                entry_indices = np.arange(cols.size)

            self.add_output(vel_mtx_name, shape=(num_eval_points, nx - 1, ny - 1, 3), units="1/m")

            if IS_SPARSE_SUBJAC_SUPPORTED:
                # Store the Jacobian as a CSC matrix, sorting the entries by column then row. entry_indices maps the
                # derivatives assembled in compute_partials to the CSC data array.
                jac_shape = (vel_mtx_indices.size, vectors_indices.size)
                order = np.lexsort((rows, cols))
                entry_indices = entry_indices[order]
                rows = rows[order]
                cols = cols[order]
                indptr = np.zeros(jac_shape[1] + 1, dtype=int)
                np.cumsum(np.bincount(cols, minlength=jac_shape[1]), out=indptr[1:])
                jac = csc_matrix((np.ones(rows.size), rows, indptr), shape=jac_shape)
                self.vel_mtx_jac_csc_structure[name] = (jac.indices, jac.indptr, jac_shape)
                self.declare_partials(vel_mtx_name, vectors_name, val=jac)
            else:
                self.declare_partials(vel_mtx_name, vectors_name, rows=rows, cols=cols)
            self.vel_mtx_jac_entry_indices[name] = entry_indices

            # alpha only affects the direction of the semi-infinite trailing vortices, which only contribute to the
            # last chordwise row of panels
            alpha_rows = vel_mtx_indices[:, -1, :, :].flatten()
            self.declare_partials(vel_mtx_name, "alpha", rows=alpha_rows, cols=np.zeros_like(alpha_rows))

    def compute(self, inputs, outputs):
        surfaces = self.options["surfaces"]
        eval_name = self.options["eval_name"]

        alpha = inputs["alpha"][0]
        cosa = np.cos(alpha * np.pi / 180.0)
        sina = np.sin(alpha * np.pi / 180.0)
        u = (cosa, 0.0, sina)

        for surface in surfaces:
            nx = surface["mesh"].shape[0]
            ny = surface["mesh"].shape[1]
            name = surface["name"]
            ground_effect = surface.get("groundplane", False)

            vectors_name = "{}_{}_vectors".format(name, eval_name)
            vel_mtx_name = "{}_{}_vel_mtx".format(name, eval_name)

            # Here, we compute the AIC terms from the four filaments that make up a ring around each panel. Thus, we
            # are using vortex rings to construct the AIC matrix. Later, we will convert these to horseshoe vortices
            # to compute the panel forces.
            if ground_effect:
                # mirrored surface along the x mesh direction
                surfaces_to_compute = [inputs[vectors_name][:, :nx, :, :], inputs[vectors_name][:, nx:, :, :]]
                vortex_mults = [1.0, -1.0]
            else:
                surfaces_to_compute = [inputs[vectors_name]]
                vortex_mults = [1.0]

            vel_mtx = sum(
                vortex_mult * _compute_ring_velocities(surface_to_compute, u)
                for surface_to_compute, vortex_mult in zip(surfaces_to_compute, vortex_mults)
            )

            # If the surface is symmetric, add the contribution of the mirrored panels to the real ones.
            if surface["symmetry"]:
                vel_mtx = vel_mtx[:, :, : ny - 1, :] + vel_mtx[:, :, ny - 1 :, :][:, :, ::-1, :]

                # If this is a right-hand symmetrical wing, we need to flip the "y" indexing
                right_wing = abs(surface["mesh"][0, 0, 1]) < abs(surface["mesh"][0, -1, 1])
                if right_wing:
                    vel_mtx = vel_mtx[:, :, ::-1, :]

            outputs[vel_mtx_name] = vel_mtx

    def compute_partials(self, inputs, partials):
        surfaces = self.options["surfaces"]
        eval_name = self.options["eval_name"]

        alpha = inputs["alpha"][0]
        cosa = np.cos(alpha * np.pi / 180.0)
        sina = np.sin(alpha * np.pi / 180.0)
        u = (cosa, 0.0, sina)
        # Derivative of the trailing vortex direction with respect to alpha (in degrees)
        u_deriv = (-sina * np.pi / 180.0, 0.0, cosa * np.pi / 180.0)

        for surface in surfaces:
            nx = surface["mesh"].shape[0]
            ny = surface["mesh"].shape[1]
            name = surface["name"]
            ground_effect = surface.get("groundplane", False)

            vectors_name = "{}_{}_vectors".format(name, eval_name)
            vel_mtx_name = "{}_{}_vel_mtx".format(name, eval_name)

            if ground_effect:
                # mirrored surface along the x mesh direction
                surfaces_to_compute = [inputs[vectors_name][:, :nx, :, :], inputs[vectors_name][:, nx:, :, :]]
                vortex_mults = [1.0, -1.0]
            else:
                surfaces_to_compute = [inputs[vectors_name]]
                vortex_mults = [1.0]

            assembled_derivs = []
            num_eval_points = inputs[vectors_name].shape[0]
            num_trailing_vortices = inputs[vectors_name].shape[2] - 1
            dvel_mtx_dalpha = np.zeros((num_eval_points, num_trailing_vortices, 3))

            for surface_to_compute, vortex_mult in zip(surfaces_to_compute, vortex_mults):
                derivs = _compute_ring_jacobians(surface_to_compute, u)
                if vortex_mult != 1.0:
                    derivs *= vortex_mult

                # The semi-infinite trailing vortices are the only terms that depend on alpha
                trailing_r = _split_components(surface_to_compute[:, -1])
                trailing_n = _compute_norm(trailing_r)
                dres = _compute_semi_infinite_vortex_u_deriv(u, trailing_r, trailing_n, u_deriv)
                dres = vortex_mult * (dres[:, :-1] - dres[:, 1:])
                dvel_mtx_dalpha += dres

                if surface["symmetry"]:
                    # The Jacobian entries are ordered by node (A, B, C, D), then by the real and mirrored halves.
                    derivs = derivs.reshape((4, num_eval_points, nx - 1, 2, ny - 1, 3, 3)).transpose(
                        (0, 3, 1, 2, 4, 5, 6)
                    )
                assembled_derivs.append(derivs.ravel())

            assembled_derivs = np.concatenate(assembled_derivs)

            if surface["symmetry"]:
                # now, combine the duplicate entries and delete the repeated ones
                first_repeated_index, second_repeated_index = self.surface_indices_repeated[name]
                assembled_derivs[first_repeated_index] += assembled_derivs[second_repeated_index]
            jac_data = assembled_derivs[self.vel_mtx_jac_entry_indices[name]]
            if IS_SPARSE_SUBJAC_SUPPORTED:
                indices, indptr, jac_shape = self.vel_mtx_jac_csc_structure[name]
                partials[vel_mtx_name, vectors_name] = csc_matrix((jac_data, indices, indptr), shape=jac_shape)
            else:
                partials[vel_mtx_name, vectors_name] = jac_data

            if surface["symmetry"]:
                dvel_mtx_dalpha = dvel_mtx_dalpha[:, : ny - 1, :] + dvel_mtx_dalpha[:, ny - 1 :, :][:, ::-1, :]

                # If this is a right-hand symmetrical wing, we need to flip the "y" indexing
                right_wing = abs(surface["mesh"][0, 0, 1]) < abs(surface["mesh"][0, -1, 1])
                if right_wing:
                    dvel_mtx_dalpha = dvel_mtx_dalpha[:, ::-1, :]
            partials[vel_mtx_name, "alpha"] = dvel_mtx_dalpha.flatten()
