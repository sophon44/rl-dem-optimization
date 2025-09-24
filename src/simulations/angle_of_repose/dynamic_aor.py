import numpy as np
import warp as wp
import warp.render
import warp.sim
import json
import os
import csv
import argparse
from pxr import Usd, UsdGeom, Gf

from dem_core.dem import *
from dem_core.sim import MeshImporter, MeshController
from dem_core.integrate import *

np.random.seed(42)
rng = np.random.default_rng(42)

MAX_CONTACTS_PER_PARTICLE = 25
GROUND_CONTACT_SLOT = 0
MESH_CONTACT_SLOT = 1
PARTICLE_CONTACT_START = 2


class DynamicAngleOfRepose:
    def __init__(self, config=None, config_path="dynamic_config.json", stage_path="dynamic_angle.usd", use_rayleigh_timestep=False):
        if config is None:
            # Handle both relative and absolute config paths
            if not os.path.isabs(config_path):
                # If relative path, resolve relative to current working directory (project root)
                config_path = os.path.abspath(config_path)
            with open(config_path, 'r') as f:
                config = json.load(f)
        self.config = config
        
        self._load_material_properties(self.config)
        self._load_contact_properties(self.config)
        
        drum_cfg = self.config["drum"]
        self.drum_radius = drum_cfg["radius"]
        self.drum_width = drum_cfg["width"]
        self.drum_angular_velocity = drum_cfg["angular_velocity"]
        self.periodic_width = drum_cfg["periodic_width"]
        
        fill_cfg = self.config["fill"]
        self.fill_fraction = fill_cfg["fraction"]
        
        self._setup_timestep(self.config, use_rayleigh_timestep)
        self._initialize_simulation()
        self._setup_renderer(stage_path)
        self._setup_drum()
        self._create_initial_particles()

        self.energy_log = []

    def _load_material_properties(self, config):
        mat = config["material"]
        self.material_density = mat["density"]
        self.youngs_modulus = mat["youngs_modulus"]
        self.boundary_youngs_modulus = mat["boundary_youngs_modulus"]
        self.poisson_ratio = mat["poisson_ratio"]
        self.restitution = mat["restitution"]
        self.rolling_resistance = mat["rolling_resistance_coefficient"]
        self.tangential_stiffness_ratio = mat["tangential_stiffness_ratio"]
        
        particle_cfg = config.get("particle", {})
        self.mean_radius = particle_cfg.get("mean_radius", 0.01)
        self.std_radius = particle_cfg.get("std_radius", 0.001)

        self.enable_jkr = config.get("adhesion", {}).get("enable_jkr", False)
        self.surface_energy = config.get("adhesion", {}).get("surface_energy", 0.0)
        self.use_jkr = int(self.enable_jkr)
        
        if self.enable_jkr:
            print(f"JKR adhesive model enabled with surface energy: {self.surface_energy} J/m²")

    def _load_contact_properties(self, config):
        contact = config["contact"]
        self.boundary_friction_static = contact["boundary_friction_static"]
        self.boundary_friction_dynamic = contact["boundary_friction_dynamic"]
        self.particle_friction_static = contact["particle_friction_static"]
        self.particle_friction_dynamic = contact["particle_friction_dynamic"]

    def _setup_timestep(self, config, use_rayleigh_timestep):
        if use_rayleigh_timestep:
            from dem_core.dem import calculate_rayleigh_time
            rayleigh_time = calculate_rayleigh_time(
                self.mean_radius, 
                self.material_density,
                self.youngs_modulus,
                self.poisson_ratio
            )
            self.sim_dt = np.float32(0.2 * rayleigh_time)
            print(f"Using Rayleigh-based timestep: {self.sim_dt:.6e} s")
        else:
            self.sim_dt = np.float32(config["simulation"]["timestep"])
        
        self.frame_dt = np.float32(config["simulation"]["frame_dt"])
        self.sim_substeps = int(self.frame_dt / self.sim_dt)
        self.sim_time = 0.0
        self.frame_start = 0.0
        self.damping = calculate_damping_ratio(self.restitution)

    def _initialize_simulation(self):
        self.x = wp.zeros(0, dtype=wp.vec3)
        self.v = wp.zeros(0, dtype=wp.vec3)
        self.f = wp.zeros(0, dtype=wp.vec3)
        self.particle_radii = wp.zeros(0, dtype=wp.float32)
        self.particle_mass = wp.zeros(0, dtype=wp.float32)
        self.particle_inertia = wp.zeros(0, dtype=wp.float32)
        self.omega = wp.zeros(0, dtype=wp.vec3)
        self.torque = wp.zeros(0, dtype=wp.vec3)
        
        self.grid = wp.HashGrid(128, 128, 128)
        self.grid_cell_size = self.mean_radius * 2.2
        
        self.max_contacts_per_particle = MAX_CONTACTS_PER_PARTICLE
        self.contact_states = wp.zeros(0, dtype=ContactState)
        
        self.gravity = wp.vec3(0.0, -9.81, 0.0)

    def _setup_renderer(self, stage_path):
        if stage_path:
            self.renderer = wp.render.UsdRenderer(stage_path)
            self.renderer.render_ground()
            self.add_camera(stage_path)
        else:
            self.renderer = None

    def _setup_drum(self):
        self.mesh_importer = MeshImporter()
        # Find project root and construct asset path
        project_root = os.getcwd()  # Assuming script is run from project root
        mesh_file = os.path.join(project_root, "assets", "angle_of_repose", "rotating_drum.usd")
        prim_path = "/root/rotating_drum/rotating_drum"
        
        unit_mesh = self.mesh_importer.load_mesh(mesh_file, prim_path, rot=None, scale=wp.vec3(1.0, 1.0, 1.0))
        points = unit_mesh.points.numpy()
        min_coords = np.min(points, axis=0)
        max_coords = np.max(points, axis=0)
        dimensions = max_coords - min_coords
        
        print(f"Original mesh dimensions: {dimensions}")
        
        scale_factor = 1.0

        rot = wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), -wp.pi/2)
        scale = wp.vec3(scale_factor, scale_factor, scale_factor)
        self.drum_mesh = self.mesh_importer.load_mesh(mesh_file, prim_path, rot=rot, scale=scale)

        drum_effective_radius = dimensions[0] * scale_factor / 2.0
        drum_effective_width = dimensions[1] * scale_factor

        print(f"Drum setup with scale {scale_factor}: effective_radius={drum_effective_radius:.4f}, effective_width={drum_effective_width:.4f}")

        mesh_points = self.drum_mesh.points.numpy()
        mesh_min = np.min(mesh_points, axis=0)
        mesh_max = np.max(mesh_points, axis=0)

        print(f"After rotation/scaling - mesh min: {mesh_min}, max: {mesh_max}")

        x_center = (mesh_min[0] + mesh_max[0]) / 2.0
        z_center = (mesh_min[2] + mesh_max[2]) / 2.0
        y_offset = -mesh_min[1]

        offset = np.array([-x_center, y_offset, -z_center])
        print(f"Applying offset to position drum: {offset}")

        mesh_points += offset
        self.drum_mesh.points = wp.array(mesh_points, dtype=wp.vec3)

        self.drum_controller = MeshController(
            mesh=self.drum_mesh,
            angular_velocity=wp.vec3(0.0, 0.0, self.drum_angular_velocity)
        )

        final_points = self.drum_mesh.points.numpy()
        final_min = np.min(final_points, axis=0)
        final_max = np.max(final_points, axis=0)
        final_center = [(final_min[0] + final_max[0])/2, (final_min[1] + final_max[1])/2, (final_min[2] + final_max[2])/2]

        print(f"Final drum bounds: min={final_min}, max={final_max}")
        print(f"Final drum center: {final_center} (should be ~[0, radius, 0])")
        print(f"Drum angular velocity: {self.drum_angular_velocity} rad/s")

    def _create_initial_particles(self):
        print("\nCreating initial particles inside the drum...")
        
        drum_points = self.drum_mesh.points.numpy()
        drum_min = np.min(drum_points, axis=0)
        drum_max = np.max(drum_points, axis=0)
        drum_center = (drum_min + drum_max) / 2.0

        print(f"Drum bounds for particle creation: min={drum_min}, max={drum_max}")
        print(f"Drum center for particle creation: {drum_center}")

        drum_diameter_x = drum_max[0] - drum_min[0]
        drum_diameter_y = drum_max[1] - drum_min[1]
        drum_diameter = min(drum_diameter_x, drum_diameter_y)
        drum_radius = drum_diameter / 2.0
        drum_length = drum_max[2] - drum_min[2]

        print(f"Derived Drum dimensions: diameter={drum_diameter:.4f}m, length={drum_length:.4f}m")

        particle_mean_radius = self.mean_radius
        particle_std_radius = self.std_radius
        particle_volume = (4.0/3.0) * np.pi * particle_mean_radius**3

        fill_cylinder_radius = drum_radius * 0.5
        fill_cylinder_length = drum_length * 0.95
        fill_volume = np.pi * fill_cylinder_radius**2 * fill_cylinder_length
        
        packing_fraction = self.config["fill"]["fraction"]
        effective_volume = fill_volume * packing_fraction
        
        num_particles = int(effective_volume / particle_volume)
        
        print(f"Fill cylinder dimensions: radius={fill_cylinder_radius:.4f}m, length={fill_cylinder_length:.4f}m")
        print(f"Fill volume: {fill_volume:.6f} m³, Packing fraction: {packing_fraction}")
        print(f"Particle volume: {particle_volume:.9f} m³")
        print(f"Calculated number of particles: {num_particles}")

        print(f"Creating {num_particles} particles (mean radius: {particle_mean_radius:.4f}m)")

        positions = []
        particle_radii_list = []

        attempts = 0
        max_attempts = num_particles * 100

        min_z = drum_center[2] - fill_cylinder_length / 2.0
        max_z = drum_center[2] + fill_cylinder_length / 2.0
        
        while len(positions) < num_particles and attempts < max_attempts:
            attempts += 1
            
            angle = rng.uniform(0, 2 * np.pi)
            r = np.sqrt(rng.uniform(0, 1)) * fill_cylinder_radius
            z = rng.uniform(min_z, max_z)
            
            x = drum_center[0] + r * np.cos(angle)
            y = drum_center[1] + r * np.sin(angle)
            
            pos = [x, y, z]
            positions.append(pos)
            
            radius = rng.uniform(
                particle_mean_radius - particle_std_radius,
                particle_mean_radius + particle_std_radius
            )
            particle_radii_list.append(max(radius, 1e-4))

        num_particles = len(positions)

        if num_particles > 0:
            self.x = wp.array(np.array(positions, dtype=np.float32), dtype=wp.vec3)
            self.v = wp.zeros(num_particles, dtype=wp.vec3)
            self.omega = wp.zeros(num_particles, dtype=wp.vec3)
            self.particle_radii = wp.array(np.array(particle_radii_list, dtype=np.float32), dtype=wp.float32)
            self.particle_mass = wp.zeros(num_particles, dtype=wp.float32)
            self.particle_inertia = wp.zeros(num_particles, dtype=wp.float32)
            self.f = wp.zeros(num_particles, dtype=wp.vec3)
            self.torque = wp.zeros(num_particles, dtype=wp.vec3)

            wp.launch(kernel=calculate_particle_mass, dim=num_particles,
                      inputs=[self.particle_radii, self.material_density, self.particle_mass, 0])

            wp.launch(kernel=calculate_particle_inertia, dim=num_particles,
                      inputs=[self.particle_mass, self.particle_radii, self.particle_inertia, 0])

            print(f"Successfully created {num_particles} particles")

            contact_capacity = num_particles * self.max_contacts_per_particle
            self.contact_states = wp.zeros(contact_capacity, dtype=ContactState)
            print(f"Allocated {contact_capacity} contact slots ({self.max_contacts_per_particle} per particle)")
        else:
            print("No particles created.")
            self.x = wp.zeros(0, dtype=wp.vec3)
            self.v = wp.zeros(0, dtype=wp.vec3)
            self.contact_states = wp.zeros(0, dtype=ContactState)

    def simulate(self):
        mesh_pos, mesh_rot, mesh_vel, mesh_omega = self.drum_controller.update(self.sim_time, self.sim_dt)
        
        # Print simulation time and drum info every 10000 timesteps
        if self.sim_time % (10000 * self.sim_dt) < self.sim_dt:
            print(f"\nTime: {self.sim_time:.6f}s")
            print(f"Drum angular velocity: {self.drum_angular_velocity:.3f} rad/s")
            print(f"Drum rotation angle: {self.sim_time * self.drum_angular_velocity:.3f} rad")
        
        if len(self.x) == 0:
            self.sim_time += self.sim_dt
            self.frame_start = self.sim_time
            return

        prev_total_energy = None
        log_interval_steps = 1000
        step_count = 0

        while self.sim_time < self.frame_start + self.frame_dt:
            mesh_pos, mesh_rot, mesh_vel, mesh_omega = self.drum_controller.update(self.sim_time, self.sim_dt)

            wp.launch(
                kernel=integrate_step1,
                dim=len(self.x),
                inputs=[
                    self.x, self.v, self.omega,
                    self.f, self.torque,
                    self.particle_mass, self.particle_inertia,
                    self.gravity, self.sim_dt
                ]
            )

            self.grid.build(self.x, self.grid_cell_size)
            wp.launch(kernel=reset_forces_and_torques, dim=len(self.x),
                      inputs=[self.f, self.torque, len(self.x)])

            wp.launch(
                kernel=apply_forces,
                dim=len(self.x),
                inputs=[
                    self.grid.id, self.x, self.v, self.omega,
                    self.f, self.torque,
                    self.particle_mass, self.particle_radii,
                    self.contact_states, len(self.x),
                    self.max_contacts_per_particle,
                    self.youngs_modulus, self.boundary_youngs_modulus,
                    self.poisson_ratio,
                    self.boundary_friction_static, self.boundary_friction_dynamic,
                    self.particle_friction_static, self.particle_friction_dynamic,
                    self.restitution, self.damping,
                    self.rolling_resistance, self.tangential_stiffness_ratio,
                    self.sim_dt, self.use_jkr, self.surface_energy,
                    self.periodic_width
                ]
            )

            wp.launch(
                kernel=apply_mesh_forces,
                dim=len(self.x),
                inputs=[
                    self.x, self.v, self.omega,
                    self.f, self.torque,
                    self.particle_mass, self.particle_radii,
                    self.drum_mesh.id,
                    mesh_vel, mesh_omega,
                    self.drum_controller.center,
                    self.contact_states, len(self.x),
                    self.max_contacts_per_particle,
                    self.youngs_modulus, self.boundary_youngs_modulus,
                    self.poisson_ratio,
                    self.boundary_friction_static, self.boundary_friction_dynamic,
                    self.restitution, self.damping,
                    self.rolling_resistance, self.tangential_stiffness_ratio,
                    self.sim_dt, self.use_jkr, self.surface_energy
                ]
            )

            wp.launch(
                kernel=apply_periodic_boundaries,
                dim=len(self.x),
                inputs=[self.x, self.periodic_width]
            )

            # Clear inactive contacts periodically to free up slots for reuse

            wp.launch(
                kernel=integrate_step2,
                dim=len(self.x),
                inputs=[
                    self.v, self.omega, self.f, self.torque,
                    self.particle_mass, self.particle_inertia,
                    self.gravity, self.sim_dt
                ]
            )

            wp.synchronize()

            if step_count % log_interval_steps == 0:
                self.x_cpu = self.x.numpy()
                self.v_cpu = self.v.numpy()
                if isinstance(self.particle_inertia, wp.array):
                    self.inertia_cpu = self.particle_inertia.numpy()
                else:
                    self.inertia_cpu = self.particle_inertia
                if isinstance(self.particle_mass, wp.array):
                     self.mass_cpu = self.particle_mass.numpy()
                else:
                     self.mass_cpu = self.particle_mass
                self.omega_cpu = self.omega.numpy()
                
                ke_trans = 0.5 * np.sum(self.mass_cpu * np.sum(self.v_cpu**2, axis=1))
                ke_rot = 0.5 * np.sum(self.inertia_cpu * np.sum(self.omega_cpu**2, axis=1))
                pe_grav = np.sum(self.mass_cpu * 9.81 * self.x_cpu[:, 1])
                total_energy = ke_trans + ke_rot + pe_grav
                delta_e = total_energy - prev_total_energy if prev_total_energy is not None else 0.0

                self.energy_log.append({
                    "time": self.sim_time,
                    "ke_trans": ke_trans,
                    "ke_rot": ke_rot,
                    "pe_grav": pe_grav,
                    "total_e": total_energy,
                    "delta_e": delta_e
                })

                print(f"\nTime: {self.sim_time:.6f}s (Step: {step_count})")
                print(f"KE (trans): {ke_trans:.6f} J")
                print(f"KE (rot):   {ke_rot:.6f} J")
                print(f"PE (grav):  {pe_grav:.6f} J")
                print(f"Total E:    {total_energy:.6f} J")
                if prev_total_energy is not None:
                    print(f"ΔE   = {delta_e:.6f} J")

                prev_total_energy = total_energy

                print(f"Drum angular velocity: {self.drum_angular_velocity:.3f} rad/s")
                print(f"Drum rotation angle: {self.sim_time * self.drum_angular_velocity:.3f} rad")

            self.sim_time += self.sim_dt
            step_count += 1

        self.frame_start = self.sim_time

    def render(self):
        if self.renderer is None:
            return
        
        wp.synchronize()
        
        self.renderer.begin_frame(self.sim_time)
        
        mesh_points = self.drum_mesh.points.numpy()
        mesh_indices = self.drum_mesh.indices.numpy().reshape(-1)
        
        mesh_min = np.min(mesh_points, axis=0)
        mesh_max = np.max(mesh_points, axis=0)
        mesh_center = (mesh_min + mesh_max) / 2.0
        if self.sim_time % (10000 * self.sim_dt) < self.sim_dt:
            print(f"Rendering drum bounds: min={mesh_min}, max={mesh_max}")
        
        mesh_colors = [(0.8, 0.8, 0.8) for _ in range(len(mesh_points))]
        
        self.renderer.render_mesh(
            name="drum",
            points=mesh_points,
            indices=mesh_indices,
            colors=mesh_colors
        )
        
        if len(self.x) > 0:
            particle_positions = self.x.numpy()
            particle_radii = self.particle_radii.numpy()
            
            if self.sim_time % (10000 * self.sim_dt) < self.sim_dt and len(particle_positions) > 0:
                part_min = np.min(particle_positions, axis=0) 
                part_max = np.max(particle_positions, axis=0)
                print(f"Particle bounds: min={part_min}, max={part_max}")
            
            self.renderer.render_points(
                name="particles",
                points=particle_positions,
                radius=particle_radii,
                colors=(1.0, 0.0, 0.0)
            )
        
        self.renderer.end_frame()

    def print_rayleigh_timestep(self):
        if self.sim_dt != 0:
            rayleigh_time = 0.2 * self.sim_dt / self.damping
            print(f"Rayleigh time: {rayleigh_time:.6e} s")
        else:
            print("Rayleigh time calculation not applicable (sim_dt is 0)")

    def save_energy_log(self, filename="energy_log.csv"):
        if not self.energy_log:
            print("No energy data logged.")
            return

        print(f"Saving energy log to {filename}...")
        keys = self.energy_log[0].keys()
        with open(filename, 'w', newline='') as output_file:
            dict_writer = csv.DictWriter(output_file, fieldnames=keys)
            dict_writer.writeheader()
            dict_writer.writerows(self.energy_log)
        print("Energy log saved.")

    def add_camera(self, stage_path):
        """Adds a camera to the USD stage with specific attributes."""
        stage = Usd.Stage.Open(stage_path)
        
        camera_path = "/World/Camera"
        camera = UsdGeom.Camera.Define(stage, camera_path)
        
        camera_xform = UsdGeom.Xformable(camera)
        new_cam_pos = Gf.Vec3f(0.0, 0.05, -5.0)
        camera_xform.AddTranslateOp().Set(new_cam_pos)
        camera_xform.AddRotateXYZOp().Set(Gf.Vec3f(0.0, 180.0, 0.0))
        camera_xform.AddScaleOp().Set(Gf.Vec3f(1.0, 1.0, 1.0))

        camera.GetHorizontalApertureAttr().Set(2.0)
        camera.GetVerticalApertureAttr().Set(15.3)
        camera.GetFocusDistanceAttr().Set(1.0)
        camera.GetProjectionAttr().Set(UsdGeom.Tokens.orthographic)

        stage.GetRootLayer().Save()
        
        print(f"Camera added successfully at {camera_path} with position {new_cam_pos}")    


@wp.kernel
def reset_forces_and_torques(f: wp.array(dtype=wp.vec3), torque: wp.array(dtype=wp.vec3), num_particles: int):
    tid = wp.tid()
    f[tid] = wp.vec3(0.0, 0.0, 0.0)
    torque[tid] = wp.vec3(0.0, 0.0, 0.0)


@wp.kernel
def apply_periodic_boundaries(
    x: wp.array(dtype=wp.vec3),
    periodic_width: float
):
    tid = wp.tid()
    pos = x[tid]
    
    half_width = periodic_width / 2.0
    
    if pos[2] > half_width:
        x[tid] = wp.vec3(pos[0], pos[1], pos[2] - periodic_width)
    elif pos[2] < -half_width:
        x[tid] = wp.vec3(pos[0], pos[1], pos[2] + periodic_width)


@wp.kernel
def calculate_particle_mass(
    radii: wp.array(dtype=wp.float32),
    density: float,
    mass: wp.array(dtype=wp.float32),
    offset: int = 0
):
    tid = wp.tid()
    mass[tid] = (4.0/3.0) * wp.pi * radii[tid]*radii[tid]*radii[tid] * density


@wp.kernel
def calculate_particle_inertia(
    mass: wp.array(dtype=wp.float32),
    radii: wp.array(dtype=wp.float32),
    inertia: wp.array(dtype=wp.float32),
    offset: int = 0
):
    tid = wp.tid()
    inertia[tid] = 2.0/5.0 * mass[tid] * radii[tid] * radii[tid]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--config_path", type=lambda x: None if x == "None" else str(x), default="dynamic_config.json")
    parser.add_argument("--stage_path", type=lambda x: None if x == "None" else str(x), default="dynamic_angle.usd")
    parser.add_argument("--sim_duration", type=float, default=4.0)
    parser.add_argument("--use_rayleigh_timestep", action="store_true", help="Use Rayleigh-based critical time step")
    parser.add_argument("--no_render", action="store_true", help="Disable rendering and USD output")

    args = parser.parse_args()

    wp.init()
    device = wp.get_device(args.device or "cuda:0")
    wp.set_device(device)
    wp.synchronize()

    stage_path = args.stage_path if not args.no_render else None

    with wp.ScopedDevice(args.device):
        simulation = DynamicAngleOfRepose(
            config_path=args.config_path,
            stage_path=stage_path,
            use_rayleigh_timestep=args.use_rayleigh_timestep
        )
        
        simulation.print_rayleigh_timestep()
        
        while simulation.sim_time < args.sim_duration:
            simulation.simulate()
            if simulation.renderer:
                simulation.render()
        
        if simulation.renderer:
            print(f"Saving USD stage to {stage_path}")
            simulation.renderer.save()

        log_filename = f"energy_log_{os.path.basename(args.config_path).replace('.json', '')}.csv"
        if stage_path:
             log_filename = stage_path.replace(".usd", "_energy.csv")
        simulation.save_energy_log(log_filename)

        print("Simulation finished.")
