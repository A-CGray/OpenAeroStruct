"""
Element kinematics and critical-point strains for the wingbox stress components (VonMisesWingbox and TsaiWuWingbox),
along with their analytic derivatives.

Both components compute, for each FEM element, the axial strain and engineering shear strain at the 4 critical points
of the wingbox cross-section (see Fig. 4 of Chauhan 2019 OAS wingbox paper). These depend on the element's two nodes
and their displacements through 5 kinematic quantities (derivatives of the element's displacement field), and on the
element's cross-section properties.
"""

import numpy as np

# Order of the per-element cross-section inputs used by the functions in this module
SECTION_INPUT_NAMES = ["Qz", "J", "A_enc", "spar_thickness", "htop", "hbottom", "hfront", "hrear"]

# Number of critical points in the wingbox cross-section, and of strain components (axial, shear) at each point
NUM_CRITICAL_POINTS = 4
NUM_STRAIN_COMPONENTS = 2

# Number of kinematic quantities: du/dx, dtheta_x/dx, d2v/dx2, d2w/dx2 and d3v/dx3
NUM_KINEMATIC_QUANTITIES = 5

# Number of per-element geometric inputs: the coordinates of the two nodes, then the displacements of the two nodes
NUM_GEOMETRIC_INPUTS = 18

# SECTION_DEPENDENCY[k, j] is True if the strains at critical point k depend on section input j
#                                 Qz,    J,    A_enc, spar_t, htop,  hbot,  hfront, hrear
SECTION_DEPENDENCY = np.array(
    [
        [False, True, True, True, True, False, False, True],  # 0: top skin & rear spar
        [False, True, True, True, False, True, True, False],  # 1: bottom skin & front spar
        [True, True, True, True, False, False, True, False],  # 2: front spar
        [True, True, True, True, False, False, False, True],  # 3: rear spar
    ]
)

# Derivative of the cross product x_loc x [1, 0, 0] with respect to x_loc
_DCROSS_X_GLOBAL = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])


def _skew(vectors):
    """
    Get the matrices [v]_x such that [v]_x @ w = v x w, for an array of vectors of shape (n, 3).
    """
    skew = np.zeros(vectors.shape + (3,), dtype=vectors.dtype)
    skew[:, 0, 1] = -vectors[:, 2]
    skew[:, 0, 2] = vectors[:, 1]
    skew[:, 1, 0] = vectors[:, 2]
    skew[:, 1, 2] = -vectors[:, 0]
    skew[:, 2, 0] = -vectors[:, 1]
    skew[:, 2, 1] = vectors[:, 0]
    return skew


def _normalize(vectors, do_partials):
    """
    Normalize an array of vectors of shape (n, 3), and optionally compute the derivative of the unit vectors with
    respect to the original vectors, (I - u u^T) / |v|, of shape (n, 3, 3).
    """
    lengths = np.sqrt(np.sum(vectors**2, axis=1))
    units = vectors / lengths[:, np.newaxis]
    if not do_partials:
        return units, lengths, None
    dunits = (np.eye(3) - units[:, :, np.newaxis] * units[:, np.newaxis, :]) / lengths[:, np.newaxis, np.newaxis]
    return units, lengths, dunits


def compute_element_kinematics(nodes, disp, do_partials=False):
    """
    Compute derivatives of the displacement field of each beam element, in the element's local frame.

    The element local frame has x running along the element from node 0 to node 1, y = unit(x_loc x [1, 0, 0]) and
    z = unit(x_loc x y_loc). OAS meshes are ordered by increasing global y, so for a wing without much dihedral, local y
    points down and local z points forward.

    The axial displacement and twist vary linearly along the element, so their derivatives are constant. The transverse
    displacements v (local y) and w (local z) are cubic Hermite polynomials along the element, interpolated from the
    nodal displacements and slopes, where the slopes come from the nodal rotations as dv/dx = theta_z and
    dw/dx = -theta_y. These are the same shape functions that the element stiffness matrix in LocalStiff is built from.
    The curvatures are evaluated at node 1 (x = L), and the third derivative of the cubic is constant.

    Parameters
    ----------
    nodes : numpy array
        FEM node coordinates, shape (ny, 3).
    disp : numpy array
        Displacements and rotations of each node, shape (ny, 6).
    do_partials : bool
        Whether to also compute the derivatives of the kinematic quantities.

    Returns
    -------
    kinematics : numpy array
        [du/dx, dtheta_x/dx, d2v/dx2, d2w/dx2, d3v/dx3] for each element, shape (ny - 1, 5).
    dkinematics : numpy array or None
        Derivatives of the kinematic quantities with respect to [node 0 (3), node 1 (3), disp 0 (6), disp 1 (6)] of
        each element, shape (ny - 1, 5, 18). None if do_partials is False.
    """
    num_elems = nodes.shape[0] - 1
    x_global = np.array([1.0, 0.0, 0.0])

    elem_vectors = nodes[1:] - nodes[:-1]
    x_loc, lengths, dx_loc = _normalize(elem_vectors, do_partials)
    y_raw = np.cross(x_loc, x_global)
    y_loc, _, dy_loc_draw = _normalize(y_raw, do_partials)
    z_raw = np.cross(x_loc, y_loc)
    z_loc, _, dz_loc_draw = _normalize(z_raw, do_partials)

    # Rotation from global to local coordinates, rows are the local axes
    T = np.stack([x_loc, y_loc, z_loc], axis=1)

    # Local displacements [u0, r0, u1, r1], each a 3-vector
    disp_blocks = np.stack([disp[:-1, :3], disp[:-1, 3:], disp[1:, :3], disp[1:, 3:]], axis=1)
    local_disp = np.einsum("nrc,nbc->nbr", T, disp_blocks)
    u0 = local_disp[:, 0]
    r0 = local_disp[:, 1]
    u1 = local_disp[:, 2]
    r1 = local_disp[:, 3]

    kinematics = np.empty((num_elems, NUM_KINEMATIC_QUANTITIES), dtype=local_disp.dtype)
    kinematics[:, 0] = (u1[:, 0] - u0[:, 0]) / lengths
    kinematics[:, 1] = (r1[:, 0] - r0[:, 0]) / lengths
    kinematics[:, 2] = 6 * (u0[:, 1] - u1[:, 1]) / lengths**2 + (2 * r0[:, 2] + 4 * r1[:, 2]) / lengths
    kinematics[:, 3] = 6 * (u0[:, 2] - u1[:, 2]) / lengths**2 - (2 * r0[:, 1] + 4 * r1[:, 1]) / lengths
    kinematics[:, 4] = 12 * (u0[:, 1] - u1[:, 1]) / lengths**3 + 6 * (r0[:, 2] + r1[:, 2]) / lengths**2

    if not do_partials:
        return kinematics, None

    # The kinematic quantities are linear in the local displacements, kinematics = C(L) @ local_disp, with the local
    # displacements flattened as [u0, r0, u1, r1]. Build C and its derivative with respect to L.
    inv_L = 1.0 / lengths
    inv_L2 = inv_L**2
    inv_L3 = inv_L**3
    inv_L4 = inv_L**4
    C = np.zeros((num_elems, NUM_KINEMATIC_QUANTITIES, 12))
    dC_dL = np.zeros((num_elems, NUM_KINEMATIC_QUANTITIES, 12))
    # (kinematic quantity, local displacement index, coefficient * L^power, power)
    coefficients = [
        (0, 6, 1.0, -1),
        (0, 0, -1.0, -1),
        (1, 9, 1.0, -1),
        (1, 3, -1.0, -1),
        (2, 1, 6.0, -2),
        (2, 7, -6.0, -2),
        (2, 5, 2.0, -1),
        (2, 11, 4.0, -1),
        (3, 2, 6.0, -2),
        (3, 8, -6.0, -2),
        (3, 4, -2.0, -1),
        (3, 10, -4.0, -1),
        (4, 1, 12.0, -3),
        (4, 7, -12.0, -3),
        (4, 5, 6.0, -2),
        (4, 11, 6.0, -2),
    ]
    inv_L_powers = {-1: (inv_L, inv_L2), -2: (inv_L2, inv_L3), -3: (inv_L3, inv_L4)}
    for kin_index, disp_index, coefficient, power in coefficients:
        L_power, L_power_minus_one = inv_L_powers[power]
        C[:, kin_index, disp_index] = coefficient * L_power
        dC_dL[:, kin_index, disp_index] = coefficient * power * L_power_minus_one

    # Derivatives of the local axes with respect to the element vector e = node 1 - node 0
    dy_loc = dy_loc_draw @ _DCROSS_X_GLOBAL @ dx_loc
    dz_raw = -_skew(y_loc) @ dx_loc + _skew(x_loc) @ dy_loc
    dz_loc = dz_loc_draw @ dz_raw
    dT = np.stack([dx_loc, dy_loc, dz_loc], axis=1)  # (n, local axis, global component, e component)

    # Derivatives of the flattened local displacements with respect to e
    dlocal_disp_de = np.einsum("nrck,nbc->nbrk", dT, disp_blocks).reshape(num_elems, 12, 3)

    dkinematics_de = (
        np.einsum("nqd,nd->nq", dC_dL, local_disp.reshape(num_elems, 12))[:, :, np.newaxis] * (x_loc[:, np.newaxis, :])
    )
    dkinematics_de += C @ dlocal_disp_de

    dkinematics = np.empty((num_elems, NUM_KINEMATIC_QUANTITIES, NUM_GEOMETRIC_INPUTS))
    dkinematics[:, :, 0:3] = -dkinematics_de
    dkinematics[:, :, 3:6] = dkinematics_de
    # The local displacement blocks are T @ (global displacement blocks)
    for block in range(4):
        dkinematics[:, :, 6 + 3 * block : 9 + 3 * block] = C[:, :, 3 * block : 3 * block + 3] @ T
    return kinematics, dkinematics


def compute_critical_point_strains(nodes, disp, section, E, G, do_partials=False):
    """
    Compute the axial strain and the engineering shear strain (gamma = 2 * epsilon_xy) at the 4 critical points of
    each element's wingbox cross-section, positive is tensile.

    Parameters
    ----------
    nodes : numpy array
        FEM node coordinates, shape (ny, 3).
    disp : numpy array
        Displacements and rotations of each node, shape (ny, 6).
    section : dict
        Per-element cross-section properties, keyed by the names in SECTION_INPUT_NAMES, each of shape (ny - 1,).
    E : float
        Young's modulus.
    G : float
        Shear modulus.
    do_partials : bool
        Whether to also compute the derivatives of the strains.

    Returns
    -------
    strains : numpy array
        [axial strain, engineering shear strain] at each critical point of each element, shape (ny - 1, 4, 2).
    dstrains_dgeom : numpy array or None
        Derivatives of the strains with respect to [node 0 (3), node 1 (3), disp 0 (6), disp 1 (6)] of each element,
        shape (ny - 1, 4, 2, 18).
    dstrains_dsection : numpy array or None
        Derivatives of the strains with respect to the section inputs, in the order of SECTION_INPUT_NAMES, shape
        (ny - 1, 4, 2, 8).
    """
    kinematics, dkinematics = compute_element_kinematics(nodes, disp, do_partials)
    du_dx = kinematics[:, 0]
    dthetax_dx = kinematics[:, 1]
    d2v_dx2 = kinematics[:, 2]
    d2w_dx2 = kinematics[:, 3]
    d3v_dx3 = kinematics[:, 4]

    Qz = section["Qz"]
    J = section["J"]
    A_enc = section["A_enc"]
    spar_thickness = section["spar_thickness"]
    htop = section["htop"]
    hbottom = section["hbottom"]
    hfront = section["hfront"]
    hrear = section["hrear"]

    axial_strain = du_dx

    # Engineering shear strain due to torsion. This is the Bredt shear stress tau = T / (2 t A_enc), with torque
    # T = G * J * dthetax/dx and t the spar thickness, divided by G. A positive value is a shear flow circulating in the
    # +theta_x direction, which points along -y in the front spar and +y in the rear spar.
    torsion_shear_strain = J * dthetax_dx / (2 * spar_thickness * A_enc)

    # Bending strains due to vertical bending: epsilon = -y * d2v/dx2. The top skin is at y = -htop and the bottom skin
    # at y = +hbottom, because local y points down.
    top_bending_strain = d2v_dx2 * htop
    bottom_bending_strain = -d2v_dx2 * hbottom

    # Bending strains due to in-plane (fore-aft) bending, epsilon = +/- d2w/dx2 * h
    front_bending_strain = d2w_dx2 * hfront
    rear_bending_strain = -d2w_dx2 * hrear

    # Engineering shear strain in the spars due to the vertical shear force, gamma = tau / G. The vertical shear force
    # on the section is V_y = -E * Iz * d3v/dx3 (Euler-Bernoulli beam), and the shear stress at the neutral axis is
    # tau = V_y * Qz / (Iz * b), where the cut through the neutral axis passes through both spars so the width is
    # b = 2 * spar_thickness. Iz cancels out, leaving the expression below. This is the y component, so positive
    # points along +y in both spars.
    vertical_shear_strain = -E / G * d3v_dx3 * Qz / (2 * spar_thickness)

    strains = np.empty((len(du_dx), NUM_CRITICAL_POINTS, NUM_STRAIN_COMPONENTS), dtype=kinematics.dtype)
    # Critical point 0: top skin & rear spar
    strains[:, 0, 0] = top_bending_strain + rear_bending_strain + axial_strain
    strains[:, 0, 1] = torsion_shear_strain
    # Critical point 1: bottom skin & front spar
    strains[:, 1, 0] = bottom_bending_strain + front_bending_strain + axial_strain
    strains[:, 1, 1] = torsion_shear_strain
    # Critical point 2: front spar
    strains[:, 2, 0] = front_bending_strain + axial_strain
    strains[:, 2, 1] = torsion_shear_strain - vertical_shear_strain
    # Critical point 3: rear spar
    strains[:, 3, 0] = rear_bending_strain + axial_strain
    strains[:, 3, 1] = torsion_shear_strain + vertical_shear_strain

    if not do_partials:
        return strains, None, None

    num_elems = len(du_dx)
    zeros = np.zeros(num_elems)
    ones = np.ones(num_elems)

    # Derivatives of the strains with respect to the kinematic quantities [du, dthx, d2v, d2w, d3v]
    dtorsion_dkin = np.stack([zeros, J / (2 * spar_thickness * A_enc), zeros, zeros, zeros], axis=1)
    dvertical_dkin = np.stack([zeros, zeros, zeros, zeros, -E / G * Qz / (2 * spar_thickness)], axis=1)
    dstrains_dkin = np.empty((num_elems, NUM_CRITICAL_POINTS, NUM_STRAIN_COMPONENTS, NUM_KINEMATIC_QUANTITIES))
    dstrains_dkin[:, 0, 0] = np.stack([ones, zeros, htop, -hrear, zeros], axis=1)
    dstrains_dkin[:, 1, 0] = np.stack([ones, zeros, -hbottom, hfront, zeros], axis=1)
    dstrains_dkin[:, 2, 0] = np.stack([ones, zeros, zeros, hfront, zeros], axis=1)
    dstrains_dkin[:, 3, 0] = np.stack([ones, zeros, zeros, -hrear, zeros], axis=1)
    dstrains_dkin[:, 0, 1] = dtorsion_dkin
    dstrains_dkin[:, 1, 1] = dtorsion_dkin
    dstrains_dkin[:, 2, 1] = dtorsion_dkin - dvertical_dkin
    dstrains_dkin[:, 3, 1] = dtorsion_dkin + dvertical_dkin
    dstrains_dgeom = dstrains_dkin @ dkinematics[:, np.newaxis, :, :]

    # Derivatives of the strains with respect to the section inputs [Qz, J, A_enc, spar_t, htop, hbot, hfront, hrear]
    dtorsion_dsection = np.stack(
        [
            zeros,
            torsion_shear_strain / J,
            -torsion_shear_strain / A_enc,
            -torsion_shear_strain / spar_thickness,
            zeros,
            zeros,
            zeros,
            zeros,
        ],
        axis=1,
    )
    dvertical_dsection = np.stack(
        [
            -E / G * d3v_dx3 / (2 * spar_thickness),
            zeros,
            zeros,
            -vertical_shear_strain / spar_thickness,
            zeros,
            zeros,
            zeros,
            zeros,
        ],
        axis=1,
    )
    dstrains_dsection = np.zeros((num_elems, NUM_CRITICAL_POINTS, NUM_STRAIN_COMPONENTS, len(SECTION_INPUT_NAMES)))
    dstrains_dsection[:, 0, 0, 4] = d2v_dx2
    dstrains_dsection[:, 0, 0, 7] = -d2w_dx2
    dstrains_dsection[:, 1, 0, 5] = -d2v_dx2
    dstrains_dsection[:, 1, 0, 6] = d2w_dx2
    dstrains_dsection[:, 2, 0, 6] = d2w_dx2
    dstrains_dsection[:, 3, 0, 7] = -d2w_dx2
    dstrains_dsection[:, 0, 1] = dtorsion_dsection
    dstrains_dsection[:, 1, 1] = dtorsion_dsection
    dstrains_dsection[:, 2, 1] = dtorsion_dsection - dvertical_dsection
    dstrains_dsection[:, 3, 1] = dtorsion_dsection + dvertical_dsection

    return strains, dstrains_dgeom, dstrains_dsection


def declare_wingbox_stress_partials(comp, of_name, num_elems, outputs_per_point):
    """
    Declare the sparse partials of a per-element wingbox stress output with respect to the nodes, displacements and
    section inputs.

    Parameters
    ----------
    comp : openmdao.api.ExplicitComponent
        The component declaring the partials.
    of_name : str
        Name of the output, of shape (num_elems, NUM_CRITICAL_POINTS * outputs_per_point). Output column
        k * outputs_per_point + m must only depend on the strains at critical point k.
    num_elems : int
        Number of FEM elements.
    outputs_per_point : int
        Number of output values per critical point.
    """
    num_outputs = NUM_CRITICAL_POINTS * outputs_per_point
    output_rows = np.arange(num_elems * num_outputs).reshape(num_elems, num_outputs)
    elems = np.arange(num_elems)

    # Each element depends on its two nodes, whose coordinates and displacements are contiguous in the flattened inputs
    rows = np.repeat(output_rows.flatten(), 6)
    cols = (3 * elems[:, np.newaxis, np.newaxis] + np.arange(6)[np.newaxis, np.newaxis, :]).repeat(num_outputs, axis=1)
    comp.declare_partials(of_name, "nodes", rows=rows, cols=cols.flatten())
    rows = np.repeat(output_rows.flatten(), 12)
    cols = (6 * elems[:, np.newaxis, np.newaxis] + np.arange(12)[np.newaxis, np.newaxis, :]).repeat(num_outputs, axis=1)
    comp.declare_partials(of_name, "disp", rows=rows, cols=cols.flatten())

    output_point = np.arange(num_outputs) // outputs_per_point
    for section_index, name in enumerate(SECTION_INPUT_NAMES):
        is_dependent = SECTION_DEPENDENCY[output_point, section_index]
        rows = output_rows[:, is_dependent].flatten()
        cols = np.repeat(elems, np.count_nonzero(is_dependent))
        comp.declare_partials(of_name, name, rows=rows, cols=cols)


def set_wingbox_stress_partials(partials, of_name, doutputs_dstrains, dstrains_dgeom, dstrains_dsection):
    """
    Set the partials declared by declare_wingbox_stress_partials, given the derivatives of the outputs with respect to
    the critical point strains.

    Parameters
    ----------
    partials : Jacobian
        The partials of the component.
    of_name : str
        Name of the output.
    doutputs_dstrains : numpy array
        Derivatives of each element's outputs with respect to the strains at the critical point they belong to, shape
        (num_elems, NUM_CRITICAL_POINTS, outputs_per_point, NUM_STRAIN_COMPONENTS).
    dstrains_dgeom : numpy array
        As returned by compute_critical_point_strains.
    dstrains_dsection : numpy array
        As returned by compute_critical_point_strains.
    """
    doutputs_dgeom = np.einsum("nkmc,nkcg->nkmg", doutputs_dstrains, dstrains_dgeom)
    partials[of_name, "nodes"] = doutputs_dgeom[..., :6].flatten()
    partials[of_name, "disp"] = doutputs_dgeom[..., 6:].flatten()

    doutputs_dsection = np.einsum("nkmc,nkcs->nkms", doutputs_dstrains, dstrains_dsection)
    outputs_per_point = doutputs_dstrains.shape[2]
    output_point = np.repeat(np.arange(NUM_CRITICAL_POINTS), outputs_per_point)
    doutputs_dsection = doutputs_dsection.reshape(doutputs_dsection.shape[0], -1, len(SECTION_INPUT_NAMES))
    for section_index, name in enumerate(SECTION_INPUT_NAMES):
        is_dependent = SECTION_DEPENDENCY[output_point, section_index]
        partials[of_name, name] = doutputs_dsection[:, is_dependent, section_index].flatten()
