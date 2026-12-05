import openmdao.api as om
from openaerostruct.aerodynamics.collocation_points import CollocationPoints
from openaerostruct.aerodynamics.eval_mtx import add_eval_velocities_from_mesh, add_vlm_mtx_rhs_from_mesh
from openaerostruct.aerodynamics.convert_velocity import ConvertVelocity
from openaerostruct.aerodynamics.solve_matrix import SolveMatrix
from openaerostruct.aerodynamics.horseshoe_circulations import HorseshoeCirculations
from openaerostruct.aerodynamics.rotational_velocity import RotationalVelocity
from openaerostruct.aerodynamics.mesh_point_forces import MeshPointForces
from openaerostruct.aerodynamics.panel_forces import PanelForces
from openaerostruct.aerodynamics.panel_forces_surf import PanelForcesSurf
from openaerostruct.aerodynamics.vortex_mesh import VortexMesh


class VLMStates(om.Group):
    """
    Group that houses all components to compute the aerodynamic states.
    """

    def initialize(self):
        self.options.declare("surfaces", types=list)
        self.options.declare(
            "rotational", False, types=bool, desc="Set to True to turn on support for computing angular velocities"
        )

    def setup(self):
        surfaces = self.options["surfaces"]
        rotational = self.options["rotational"]

        # Get collocation points
        self.add_subsystem(
            "collocation_points",
            CollocationPoints(surfaces=surfaces),
            promotes_inputs=["*"],
            promotes_outputs=["coll_pts", "force_pts", "bound_vecs"],
        )

        # Compute the vortex mesh based off the deformed aerodynamic mesh
        self.add_subsystem("vortex_mesh", VortexMesh(surfaces=surfaces), promotes_inputs=["*"], promotes_outputs=["*"])

        # Convert freestream velocity to array of velocities
        if rotational:
            self.add_subsystem(
                "rotational_velocity",
                RotationalVelocity(surfaces=surfaces),
                promotes_inputs=["*"],
                promotes_outputs=["*"],
            )

        self.add_subsystem(
            "convert_velocity",
            ConvertVelocity(surfaces=surfaces, rotational=rotational),
            promotes_inputs=["*"],
            promotes_outputs=["*"],
        )

        # Construct RHS and full matrix of system, with the matrix based on rings, not horseshoes, computed from the
        # vectors from the mesh points to the collocation points
        add_vlm_mtx_rhs_from_mesh(
            self, "mtx_rhs", surfaces, promotes_inputs=["alpha", "coll_pts", "freestream_velocities", "*_normals"]
        )

        # Solve Mtx RHS to get ring circs
        self.add_subsystem(
            "solve_matrix", SolveMatrix(surfaces=surfaces), promotes_inputs=["*"], promotes_outputs=["*"]
        )

        # Convert ring circs to horseshoe circs
        self.add_subsystem(
            "horseshoe_circulations",
            HorseshoeCirculations(surfaces=surfaces),
            promotes_inputs=["*"],
            promotes_outputs=["*"],
        )

        # Get the velocities at the force points induced by the horseshoe circulations, computed from the vectors from
        # the mesh points to the force points
        add_eval_velocities_from_mesh(
            self,
            "eval_velocities",
            surfaces,
            promotes_inputs=["alpha", "force_pts", "freestream_velocities", "circulations"],
        )

        # Get sectional panel forces
        self.add_subsystem(
            "panel_forces", PanelForces(surfaces=surfaces), promotes_inputs=["*"], promotes_outputs=["*"]
        )

        # Get panel forces for each lifting surface individually
        self.add_subsystem(
            "panel_forces_surf", PanelForcesSurf(surfaces=surfaces), promotes_inputs=["*"], promotes_outputs=["*"]
        )

        # Get nodal forces for each lifting surface individually
        self.add_subsystem(
            "mesh_point_forces_surf", MeshPointForces(surfaces=surfaces), promotes_inputs=["*"], promotes_outputs=["*"]
        )
