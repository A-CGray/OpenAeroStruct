import numpy as np


def norm(vec, axis=None):
    return np.sqrt(np.sum(vec**2, axis=axis))


def unit(vec):
    return vec / norm(vec)


def norm_d(vec):
    vec_d = vec / norm(vec)
    return vec_d


def unit_d(vec):
    n_d = norm_d(vec)
    normvec = norm(vec)
    vec_d = np.outer((-vec / (normvec * normvec)), n_d) + 1 / normvec * np.eye(len(vec))

    return vec_d


# This is a limited cross product definition for 3 vectors
def cross_d(a, b):
    if not isinstance(a, np.ndarray):
        a = np.array(a)
        if a.shape != (3,):
            raise ValueError("a must be a (3,) nd array")
    if not isinstance(b, np.ndarray):
        b = np.array(b)
        if b.shape != (3,):
            raise ValueError("b must be a (3,) nd array")

    dcda = np.zeros([3, 3])
    dcdb = np.zeros([3, 3])

    dcda[0, 1] = b[2]
    dcda[0, 2] = -b[1]
    dcda[1, 0] = -b[2]
    dcda[1, 2] = b[0]
    dcda[2, 0] = b[1]
    dcda[2, 1] = -b[0]

    dcdb[0, 1] = -a[2]
    dcdb[0, 2] = a[1]
    dcdb[1, 0] = a[2]
    dcdb[1, 2] = -a[0]
    dcdb[2, 0] = -a[1]
    dcdb[2, 1] = a[0]

    return dcda, dcdb


def radii(mesh, t_c=0.15):
    """
    Obtain the radii of the FEM element based on local chord.
    """
    vectors = mesh[-1, :, :] - mesh[0, :, :]
    chords = np.sqrt(np.sum(vectors**2, axis=1))
    mean_chords = 0.5 * chords[:-1] + 0.5 * chords[1:]
    return t_c * mean_chords * 0.5


def compute_lamina_transformation_matrix(theta):
    """
    Compute the stress and strain transformation matrices for a given ply angle.

    This is the matrix $T$ that transforms stresses and strains from the global to the material coordinate system:

    .. math::
        \begin{bmatrix}
        \sigma_1 \\\\
        \sigma_2 \\\\
        \tau_{12}
        \end{bmatrix}
        =
        T
        \begin{bmatrix}
        \sigma_x \\\\
        \sigma_y \\\\
        \tau_{xy}
        \end{bmatrix}

    Parameters
    ----------
    theta : float
        Angle in degrees.

    Returns
    -------
    T : numpy array
        Transformation matrix.
    """
    theta = np.deg2rad(theta)
    c = np.cos(theta)
    s = np.sin(theta)

    T = np.zeros((3, 3))
    T[0, 0] = c**2
    T[0, 1] = s**2
    T[0, 2] = 2 * s * c
    T[1, 0] = s**2
    T[1, 1] = c**2
    T[1, 2] = -2 * s * c
    T[2, 0] = -s * c
    T[2, 1] = s * c
    T[2, 2] = c**2 - s**2

    return T


def compute_composite_stiffness(surface):
    """
    Function to compute the effective E and G stiffness values for a composite material,
    based on the ply_fractions, ply angles and individual fiber and matrix properties.

    Parameters
    ----------
    surface : dict
        OpenAeroStruct surface dictionary.
    """
    E1 = surface["E1"]
    E2 = surface["E2"]
    v12 = surface["nu12"]
    G12 = surface["G12"]
    v21 = (E2 / E1) * v12
    ply_fractions = surface["ply_fractions"]
    ply_angles = surface["ply_angles"]
    num_plies = len(ply_fractions)

    # check inputs
    if len(ply_fractions) != len(ply_angles):
        raise ValueError("Length of ply_fractions and ply_angles must be equal")
    if sum(ply_fractions) != 1:
        raise ValueError("Sum of ply_fractions must be 1")

    # finding the Q matrix
    Q = np.zeros((3, 3))
    Q[0, 0] = E1 / (1 - v12 * v21)
    Q[0, 1] = v12 * E2 / (1 - v12 * v21)
    Q[0, 2] = 0
    Q[1, 0] = v21 * E1 / (1 - v12 * v21)
    Q[1, 1] = E2 / (1 - v12 * v21)
    Q[1, 2] = 0
    Q[2, 0] = 0
    Q[2, 1] = 0
    Q[2, 2] = G12

    # finding the Q_bar matrix for each ply in the form of a 3D Array
    # See https://www.efunda.com/formulae/solid_mechanics/composites/comp_lamina_arbitrary.cfm for reference
    Q_bar = np.zeros((num_plies, 3, 3))
    Q_bar_eff = np.zeros((3, 3))
    for i in range(num_plies):
        theta = ply_angles[i]
        T = compute_lamina_transformation_matrix(theta)
        T_inv = np.linalg.inv(T)
        Q_bar[i] = T_inv @ Q @ T_inv.T
        Q_bar_eff += ply_fractions[i] * Q_bar[i]

    S_bar_eff = np.linalg.inv(Q_bar_eff)
    E_eff = 1 / S_bar_eff[0, 0]
    G_eff = 1 / S_bar_eff[2, 2]

    # replacing the values in the surface dictionary
    surface["E"] = E_eff
    surface["G"] = G_eff

    # no need to return anything as the values are updated in the surface dictionary (call by reference)


# Power and regularization of the inverse-distance weighting used to distribute point loads to the FEM nodes
POINT_LOAD_DISTANCE_POWER = 10
POINT_LOAD_DISTANCE_REGULARIZATION = 1e-10


def compute_point_loads(nodes, locations, magnitudes, direction):
    """
    Distribute point loads (e.g. point mass weights or engine thrusts) to the FEM nodes.

    Each point load is split between the nodes using normalized inverse-distance weights based on the spanwise (y)
    distance between the node and the load, so the closest nodes receive the largest share. Each node also receives
    the moment of its share of the load about the node.

    Parameters
    ----------
    nodes : numpy array
        FEM node coordinates, shape (ny, 3).
    locations : numpy array
        Point load locations, shape (n_loads, 3).
    magnitudes : numpy array
        Magnitude of each point load, shape (n_loads,).
    direction : numpy array
        Unit vector giving the direction of the point loads, shape (3,).

    Returns
    -------
    nodal_weightings : numpy array
        Normalized weighting of each load at each node, shape (n_loads, ny).
    loads : numpy array
        Nodal forces and moments summed over all point loads, shape (ny, 6).
    """
    xyz_dist, nodal_weightings, _, _ = _compute_point_load_weightings(nodes, locations)
    load_moment_dirs = np.cross(xyz_dist, direction)

    loads = np.zeros((nodes.shape[0], 6), dtype=np.result_type(nodes, locations, magnitudes))
    scaled_weightings = magnitudes[:, np.newaxis] * nodal_weightings
    loads[:, :3] = np.sum(scaled_weightings, axis=0)[:, np.newaxis] * direction
    loads[:, 3:] = np.einsum("pj,pjm->jm", scaled_weightings, load_moment_dirs)
    return nodal_weightings, loads


def compute_point_load_partials(nodes, locations, magnitudes, direction):
    """
    Compute the derivatives of the outputs of compute_point_loads with respect to its inputs.

    Parameters
    ----------
    nodes : numpy array
        FEM node coordinates, shape (ny, 3).
    locations : numpy array
        Point load locations, shape (n_loads, 3).
    magnitudes : numpy array
        Magnitude of each point load, shape (n_loads,).
    direction : numpy array
        Unit vector giving the direction of the point loads, shape (3,).

    Returns
    -------
    dict
        Dense derivative arrays:
        "weightings_nodes_y": d nodal_weightings[p, j] / d nodes[k, 1], shape (n_loads, ny, ny);
        "weightings_locations_y": d nodal_weightings[p, j] / d locations[p, 1], shape (n_loads, ny);
        "loads_magnitudes": d loads[j, c] / d magnitudes[p], shape (ny, 6, n_loads);
        "loads_nodes": d loads[j, c] / d nodes[k, a], shape (ny, 6, ny, 3);
        "loads_locations": d loads[j, c] / d locations[p, a], shape (ny, 6, n_loads, 3).
    """
    ny = nodes.shape[0]
    n_loads = locations.shape[0]
    xyz_dist, nodal_weightings, raw_weights, draw_weights = _compute_point_load_weightings(nodes, locations)
    sum_weights = np.sum(raw_weights, axis=1)

    # nodal_weightings[p, j] = w[p, j] / sum_k w[p, k], where w depends on the spanwise distance s[p, k]:
    # d nodal_weightings[p, j] / d s[p, k] = dw[p, k] * (delta_jk - nodal_weightings[p, j]) / sum_weights[p]
    dweightings_ds = (
        draw_weights[:, np.newaxis, :]
        * (np.eye(ny)[np.newaxis, :, :] - nodal_weightings[:, :, np.newaxis])
        / sum_weights[:, np.newaxis, np.newaxis]
    )
    # s[p, k] = locations[p, 1] - nodes[k, 1]
    dweightings_dnodes_y = -dweightings_ds
    dweightings_dlocations_y = np.sum(dweightings_ds, axis=2)

    # Moment direction of each load about each node, and the moment directions of unit changes in the distance
    load_moment_dirs = np.cross(xyz_dist, direction)
    unit_moment_dirs = np.cross(np.eye(3), direction)

    # loads[j, :3] = sum_p magnitudes[p] * nodal_weightings[p, j] * direction
    # loads[j, 3:] = sum_p magnitudes[p] * nodal_weightings[p, j] * (xyz_dist[p, j] x direction)
    unit_loads = np.zeros((n_loads, ny, 6), dtype=load_moment_dirs.dtype)
    unit_loads[:, :, :3] = direction
    unit_loads[:, :, 3:] = load_moment_dirs
    dloads_dmagnitudes = np.einsum("pj,pjc->jcp", nodal_weightings, unit_loads)

    scaled_unit_loads = magnitudes[:, np.newaxis, np.newaxis] * unit_loads
    dloads_dnodes = np.zeros((ny, 6, ny, 3), dtype=dloads_dmagnitudes.dtype)
    dloads_dnodes[:, :, :, 1] = np.einsum("pjc,pjk->jck", scaled_unit_loads, dweightings_dnodes_y)
    # The moment arm xyz_dist[p, j] = locations[p] - nodes[j] depends directly on node j
    scaled_weightings = magnitudes[:, np.newaxis] * nodal_weightings
    node_index = np.arange(ny)
    dloads_dnodes[node_index, 3:, node_index, :] -= np.einsum("pj,am->jma", scaled_weightings, unit_moment_dirs)

    dloads_dlocations = np.zeros((ny, 6, n_loads, 3), dtype=dloads_dmagnitudes.dtype)
    dloads_dlocations[:, :, :, 1] = np.einsum("pjc,pj->jcp", scaled_unit_loads, dweightings_dlocations_y)
    dloads_dlocations[:, 3:, :, :] += np.einsum("pj,am->jmpa", scaled_weightings, unit_moment_dirs)

    return {
        "weightings_nodes_y": dweightings_dnodes_y,
        "weightings_locations_y": dweightings_dlocations_y,
        "loads_magnitudes": dloads_dmagnitudes,
        "loads_nodes": dloads_dnodes,
        "loads_locations": dloads_dlocations,
    }


def get_point_load_sparsity(ny, n_loads, direction):
    """
    Get the nonzero patterns of the derivatives returned by compute_point_load_partials.

    Parameters
    ----------
    ny : int
        Number of FEM nodes.
    n_loads : int
        Number of point loads.
    direction : numpy array
        Unit vector giving the direction of the point loads, shape (3,).

    Returns
    -------
    dict
        Boolean masks with the same keys and shapes as the dict returned by compute_point_load_partials. Note that the
        weightings derivatives are dense with respect to the y coordinates.
    """
    is_force_component = direction != 0.0
    # (e_a x direction)[m] is nonzero if moment component m depends on the distance component a
    is_moment_dependency = np.cross(np.eye(3), direction).T != 0.0
    is_moment_component = np.any(is_moment_dependency, axis=1)
    is_load_component = np.concatenate([is_force_component, is_moment_component])

    loads_nodes = np.zeros((ny, 6, ny, 3), dtype=bool)
    loads_nodes[:, is_load_component, :, 1] = True
    node_index = np.arange(ny)
    loads_nodes[node_index, 3:, node_index, :] |= is_moment_dependency

    loads_locations = np.zeros((ny, 6, n_loads, 3), dtype=bool)
    loads_locations[:, is_load_component, :, 1] = True
    loads_locations[:, 3:, :, :] |= is_moment_dependency[np.newaxis, :, np.newaxis, :]

    loads_magnitudes = np.zeros((ny, 6, n_loads), dtype=bool)
    loads_magnitudes[:, is_load_component, :] = True

    return {
        "weightings_nodes_y": np.ones((n_loads, ny, ny), dtype=bool),
        "weightings_locations_y": np.ones((n_loads, ny), dtype=bool),
        "loads_magnitudes": loads_magnitudes,
        "loads_nodes": loads_nodes,
        "loads_locations": loads_locations,
    }


def _compute_point_load_weightings(nodes, locations):
    """
    Compute the normalized inverse-distance weightings of each point load at each node.

    Returns
    -------
    xyz_dist : numpy array
        Vectors from the nodes to the point loads, shape (n_loads, ny, 3).
    nodal_weightings : numpy array
        Normalized weights, shape (n_loads, ny).
    raw_weights : numpy array
        Unnormalized inverse-distance weights, shape (n_loads, ny).
    draw_weights : numpy array
        Derivative of raw_weights with respect to the spanwise distance, shape (n_loads, ny).
    """
    xyz_dist = locations[:, np.newaxis, :] - nodes[np.newaxis, :, :]
    span_dist = xyz_dist[:, :, 1]
    dist_power = span_dist**POINT_LOAD_DISTANCE_POWER
    raw_weights = 1.0 / (dist_power + POINT_LOAD_DISTANCE_REGULARIZATION)
    draw_weights = -POINT_LOAD_DISTANCE_POWER * span_dist ** (POINT_LOAD_DISTANCE_POWER - 1) * raw_weights**2
    nodal_weightings = raw_weights / np.sum(raw_weights, axis=1)[:, np.newaxis]
    return xyz_dist, nodal_weightings, raw_weights, draw_weights
