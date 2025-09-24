import numpy as np
import warp as wp
import warp.render
import warp.sim
import json
import os
import argparse
from dem_core.dem import *
from dem_core.sim import MeshImporter, ParticleInlet, MeshController
from dem_core.integrate import *

np.random.seed(42)
rng = np.random.default_rng(42)

MAX_CONTACTS_PER_PARTICLE = 25
GROUND_CONTACT_SLOT = 0
MESH_CONTACT_SLOT = 1
PARTICLE_CONTACT_START = 2


class StaticAngleOfRepose:
    def __init__(self, config_path="config.json", stage_path="angle_of_repose.usd", use_rayleigh_timestep=False):
        # Handle both relative and absolute config paths
        if not os.path.isabs(config_path):
            # If relative path, resolve relative to current working directory (project root)
            config_path = os.path.abspath(config_path)
        
        with open(config_path, 'r') as f:
            config = json.load(f)
        
        self.material_density = config["material"]["density"]
        self.youngs_modulus = config["material"]["youngs_modulus"]
        self.boundary_youngs_modulus = config["material"]["boundary_youngs_modulus"]
        self.poisson_ratio = config["material"]["poisson_ratio"]
        self.restitution = config["material"]["restitution"]
        self.rolling_resistance = config["material"]["rolling_resistance_coefficient"]
        self.tangential_stiffness_ratio = config["material"]["tangential_stiffness_ratio"]

        self.boundary_friction_static = config["contact"]["boundary_friction_static"]
        self.boundary_friction_dynamic = config["contact"]["boundary_friction_dynamic"]
        self.particle_friction_static = config["contact"]["particle_friction_static"]
        self.particle_friction_dynamic = config["contact"]["particle_friction_dynamic"]
        self.friction = config["contact"]["boundary_friction_static"]
        
        self.enable_jkr = config.get("adhesion", {}).get("enable_jkr", False)
        self.surface_energy = config.get("adhesion", {}).get("surface_energy", 0.0)
        self.use_jkr = int(self.enable_jkr)
        
        if self.enable_jkr:
            print(f"JKR adhesive model enabled with surface energy: {self.surface_energy} J/m²")
        
        self.mean_radius = config["particle"]["mean_radius"]
        self.std_radius = config["particle"]["std_radius"]
        self.grid_size_xy = config["particle"]["grid_size_xy"]
        self.num_layers = config["particle"]["num_layers"]
        self.injection_height = config["particle"]["injection_height"]
        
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
        self.first_frame = True

        self.damping = calculate_damping_ratio(self.restitution)
        
        self.grid = wp.HashGrid(128, 128, 128)
        self.grid_cell_size = self.mean_radius * 2.2
        
        self.max_contacts_per_particle = MAX_CONTACTS_PER_PARTICLE
        
        self.initialize_arrays()
        
        if stage_path:
            self.renderer = wp.render.UsdRenderer(stage_path)
            self.renderer.render_ground()
        else:
            self.renderer = None

        max_particles = self.grid_size_xy * self.grid_size_xy * self.num_layers
        initial_contact_capacity = max_particles * self.max_contacts_per_particle
        self.contact_states = wp.zeros(initial_contact_capacity, dtype=ContactState)
        print(f"Initialized contact states with capacity for {max_particles} particles")
        print(f"Memory usage: ~{initial_contact_capacity * 128 / 1e9:.2f} GB (assuming 128 bytes per contact)")
        
        self.mesh_importer = MeshImporter()
        # Find project root and construct asset path
        project_root = os.getcwd()  # Assuming script is run from project root
        mesh_file = os.path.join(project_root, "assets", "angle_of_repose", "cylinder.usd")
        prim_path = "/root/cylinder/cylinder"
        
        rot = wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), -wp.pi / 2.0)
        scale = wp.vec3(1.0, 1.0, 1.0)
        self.mesh = self.mesh_importer.load_mesh(mesh_file, prim_path, rot=rot, scale=scale)
        
        if "mesh_movement" in config:
            mesh_cfg = config["mesh_movement"]
            self.mesh_controller = MeshController(
                mesh=self.mesh,
                start_time=mesh_cfg.get("start_time", 0.0),
                end_time=mesh_cfg.get("end_time", float('inf')),
                linear_velocity=wp.vec3(*mesh_cfg.get("linear_velocity", [0.0, 0.0, 0.0])),
                angular_velocity=wp.vec3(*mesh_cfg.get("angular_velocity", [0.0, 0.0, 0.0]))
            )
        else:
            self.mesh_controller = MeshController(
                mesh=self.mesh
            )
        
        inj_cfg = config["particle_injection"]
        part_cfg = config["particle"]
        self.inlet = ParticleInlet(
            location=inj_cfg["inlet_location"],
            radius=inj_cfg["inlet_radius"],
            mass_flow_rate_tph=inj_cfg["mass_flow_rate"],
            start_time=inj_cfg["start_time"],
            end_time=inj_cfg["end_time"],
            density=self.material_density,
            mean_radius=part_cfg["mean_radius"],
            std_radius=part_cfg["std_radius"]
        )

        self.use_rayleigh_timestep = use_rayleigh_timestep

        self.injection_interval = config.get("simulation", {}).get("injection_interval", 
                                                                   int(0.02 / self.sim_dt))
        self.timesteps_since_injection = 0
        print(f"Particle injection interval: every {self.injection_interval} timesteps ({self.injection_interval * self.sim_dt:.4f} s)")

    def initialize_arrays(self):
        self.x = wp.zeros(0, dtype=wp.vec3)
        self.v = wp.zeros(0, dtype=wp.vec3)
        self.f = wp.zeros(0, dtype=wp.vec3)
        self.particle_radii = wp.zeros(0, dtype=wp.float32)
        self.particle_mass = wp.zeros(0, dtype=wp.float32)
        self.particle_inertia = wp.zeros(0, dtype=wp.float32)
        self.omega = wp.zeros(0, dtype=wp.vec3)
        self.torque = wp.zeros(0, dtype=wp.vec3)

        self.x_cpu = np.zeros((0, 3), dtype=np.float32)
        self.v_cpu = np.zeros((0, 3), dtype=np.float32)
        self.omega_cpu = np.zeros((0, 3), dtype=np.float32)

        self.gravity = wp.vec3(0.0, -9.8, 0.0)

    def inject_particles(self, dt):
        if len(self.x) > 0:
            existing_positions = self.x.numpy()
            existing_radii = self.particle_radii.numpy()
        else:
            existing_positions = None
            existing_radii = None
        
        new_positions = self.inlet.inject(
            self.sim_time, 
            dt, 
            existing_positions, 
            existing_radii
        )
        
        if len(new_positions) == 0:
            return
        num_new = len(new_positions)

        old_count = len(self.x)
        new_count = old_count + num_new
        
        required_contacts = new_count * self.max_contacts_per_particle
        
        if required_contacts > len(self.contact_states):
            new_capacity = int(required_contacts * 1.5)
            print(f"Resizing contact states from {len(self.contact_states)} to {new_capacity}")
            print(f"New memory usage: ~{new_capacity * 128 / 1e9:.2f} GB")
            new_contact_states = wp.zeros(new_capacity, dtype=ContactState)
            
            if len(self.contact_states) > 0:
                wp.copy(new_contact_states, self.contact_states, count=len(self.contact_states))
            
            self.contact_states = new_contact_states
        
        new_x = np.concatenate((self.x.numpy(), new_positions))
        new_v = np.concatenate((self.v.numpy(), np.zeros((num_new, 3), dtype=np.float32)))
        new_omega = np.concatenate((self.omega.numpy(), np.zeros((num_new, 3), dtype=np.float32)))
        
        new_radii = np.random.uniform(
            self.mean_radius - self.std_radius,
            self.mean_radius + self.std_radius,
            num_new
        ).astype(np.float32)
        
        new_r = np.concatenate((self.particle_radii.numpy(), new_radii))

        self.x = wp.array(new_x, dtype=wp.vec3)
        self.v = wp.array(new_v, dtype=wp.vec3)
        self.omega = wp.array(new_omega, dtype=wp.vec3)
        self.particle_radii = wp.array(new_r, dtype=wp.float32)

        new_mass = wp.zeros(new_count, dtype=wp.float32)
        new_inertia = wp.zeros(new_count, dtype=wp.float32)
        self.f = wp.zeros(new_count, dtype=wp.vec3)
        self.torque = wp.zeros(new_count, dtype=wp.vec3)
        
        if old_count > 0:
            wp.copy(new_mass, self.particle_mass, count=old_count)
            wp.copy(new_inertia, self.particle_inertia, count=old_count)
        
        self.particle_mass = new_mass
        self.particle_inertia = new_inertia

        wp.launch(
            kernel=calculate_particle_mass,
            dim=num_new,
            inputs=[self.particle_radii, self.material_density, self.particle_mass, old_count]
        )
        
        wp.launch(
            kernel=calculate_particle_inertia,
            dim=num_new,
            inputs=[self.particle_mass, self.particle_radii, self.particle_inertia, old_count]
        )

        print(f"Injected {num_new} new particles (total {len(self.x)})")

    def simulate(self):
        if len(self.x) == 0 and self.sim_time < self.inlet.start_time:
            while self.sim_time < self.frame_start + self.frame_dt and self.sim_time < self.inlet.start_time:
                self.sim_time += self.sim_dt
            self.frame_start = self.sim_time
            return

        prev_total_energy = None
        while self.sim_time < self.frame_start + self.frame_dt:
            in_injection_period = (self.sim_time >= self.inlet.start_time and 
                                   self.sim_time <= self.inlet.end_time)
            
            if in_injection_period and self.timesteps_since_injection >= self.injection_interval:
                injection_dt = self.sim_dt * self.injection_interval
                self.inject_particles(injection_dt)
                self.timesteps_since_injection = 0
            elif in_injection_period:
                self.timesteps_since_injection += 1
            else:
                self.timesteps_since_injection = 0
            
            if len(self.x) == 0:
                self.sim_time += self.sim_dt
                continue
            
            mesh_pos, mesh_rot, mesh_vel, mesh_omega = self.mesh_controller.update(self.sim_time, self.sim_dt)
            
            wp.launch(kernel=integrate_step1, dim=len(self.x),
                     inputs=[self.x, self.v, self.omega, self.f, self.torque,
                            self.particle_mass, self.particle_inertia,
                            self.gravity, self.sim_dt])
            
            self.grid.build(self.x, self.grid_cell_size)
            wp.launch(kernel=reset_forces_and_torques, dim=len(self.x),
                     inputs=[self.f, self.torque, len(self.x)])
            
            wp.launch(kernel=apply_forces, dim=len(self.x),
                     inputs=[self.grid.id, self.x, self.v, self.omega, self.f, self.torque,
                            self.particle_mass, self.particle_radii, self.contact_states, len(self.x),
                            self.max_contacts_per_particle,
                            self.youngs_modulus, self.boundary_youngs_modulus, self.poisson_ratio,
                            self.boundary_friction_static, self.boundary_friction_dynamic,
                            self.particle_friction_static, self.particle_friction_dynamic,
                            self.restitution, self.damping, self.rolling_resistance,
                            self.tangential_stiffness_ratio, self.sim_dt, self.use_jkr, self.surface_energy,
                            0.0])
            
            if self.mesh is not None:
                wp.launch(
                    kernel=apply_mesh_forces,
                    dim=len(self.x),
                    inputs=[
                        self.x, self.v, self.omega, self.f, self.torque,
                        self.particle_mass, self.particle_radii,
                        self.mesh.id,
                        mesh_vel, mesh_omega,
                        self.mesh_controller.center,
                        self.contact_states, len(self.x),
                        self.max_contacts_per_particle,
                        self.youngs_modulus, self.boundary_youngs_modulus,
                        self.poisson_ratio, self.boundary_friction_static,
                        self.boundary_friction_dynamic, self.restitution,
                        self.damping, self.rolling_resistance,
                        self.tangential_stiffness_ratio, self.sim_dt,
                        self.use_jkr, self.surface_energy
                    ]
                )
            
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

            if self.sim_time % (10000 * self.sim_dt) < self.sim_dt:
                self.x_cpu = self.x.numpy()
                self.v_cpu = self.v.numpy()
                self.inertia_cpu = self.particle_inertia.numpy()
                self.mass_cpu = self.particle_mass.numpy()
                self.omega_cpu = self.omega.numpy()
                self.particle_radii_cpu = self.particle_radii.numpy()
                
                ke_trans = 0.5 * np.sum(self.mass_cpu * np.sum(self.v_cpu**2, axis=1))
                ke_rot = 0.5 * np.sum(self.inertia_cpu * np.sum(self.omega_cpu**2, axis=1))
                pe_grav = np.sum(self.mass_cpu * 9.81 * (self.x_cpu[:, 1] - self.particle_radii_cpu))
                total_energy = ke_trans + ke_rot + pe_grav

                print(f"\nTime: {self.sim_time:.6f}s")
                print(f"KE (trans): {ke_trans:.6f} J")
                print(f"KE (rot):   {ke_rot:.6f} J")
                print(f"PE (grav):  {pe_grav:.6f} J")
                print(f"Total E:    {total_energy:.6f} J")
                if prev_total_energy is not None:
                    delta = total_energy - prev_total_energy
                    if abs(delta) > 1e-6:
                        print(f"ΔE   = {delta:.6f} J")
                prev_total_energy = total_energy

            self.sim_time += self.sim_dt

        self.frame_start = self.sim_time

    def render(self):
        if self.renderer is None:
            return

        self.x_cpu = self.x.numpy()
        
        wp.synchronize()
        
        mesh_pos, mesh_rot, _, _ = self.mesh_controller.update(self.sim_time, 0.0)
        
        mesh_points = self.mesh.points.numpy()
        mesh_indices = self.mesh.indices.numpy().reshape(-1)
        
        self.renderer.render_mesh(
            name="cylinder",
            points=mesh_points,
            indices=mesh_indices
        )

        self.renderer.begin_frame(self.sim_time)
        self.renderer.render_points(
            points=self.x_cpu,
            radius=self.particle_radii.numpy(),
            name="particles",
            colors=[(1.0, 0.0, 0.0) for _ in range(len(self.x_cpu))]
        )
        self.renderer.end_frame()

    def print_rayleigh_timestep(self):
        """Calculate and print the Rayleigh time step information."""
        from dem_core.dem import calculate_rayleigh_time
        
        rayleigh_time = calculate_rayleigh_time(
            self.mean_radius, 
            self.material_density,
            self.youngs_modulus,
            self.poisson_ratio
        )
        
        dt_critical_01 = 0.1 * rayleigh_time
        dt_critical_02 = 0.2 * rayleigh_time
        dt_critical_03 = 0.3 * rayleigh_time
        
        print("\nRayleigh Time Calculation:")
        print(f"Rayleigh time (TR): {rayleigh_time:.6e} s")
        print(f"Critical time step (0.1 * TR): {dt_critical_01:.6e} s")
        print(f"Critical time step (0.2 * TR): {dt_critical_02:.6e} s")
        print(f"Critical time step (0.3 * TR): {dt_critical_03:.6e} s")
        print(f"Current simulation time step: {self.sim_dt:.6e} s")
        
        if self.sim_dt <= dt_critical_03:
            print("✓ Current time step is within the recommended range (≤ 0.3 * TR)")
        else:
            print("⚠ Warning: Current time step exceeds the recommended maximum (0.3 * TR)")


@wp.kernel
def reset_forces_and_torques(f: wp.array(dtype=wp.vec3), torque: wp.array(dtype=wp.vec3), num_particles: int):
    tid = wp.tid()
    f[tid] = wp.vec3(0.0, 0.0, 0.0)
    torque[tid] = wp.vec3(0.0, 0.0, 0.0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--config_path", type=lambda x: None if x == "None" else str(x), default="config.json")
    parser.add_argument("--stage_path", type=lambda x: None if x == "None" else str(x), default="angle_of_repose.usd")
    parser.add_argument("--sim_duration", type=float, default=6.0)
    parser.add_argument("--use_rayleigh_timestep", action="store_true", help="Use Rayleigh-based critical time step")
    
    args = parser.parse_known_args()[0]

    wp.init()
    device = wp.get_device("cuda:0")
    wp.set_device(device)
    wp.synchronize()

    with wp.ScopedDevice(args.device):
        simulation = StaticAngleOfRepose(
            config_path=args.config_path, 
            stage_path=args.stage_path,
            use_rayleigh_timestep=args.use_rayleigh_timestep
        )
        
        simulation.print_rayleigh_timestep()
        
        while simulation.sim_time < args.sim_duration:
            simulation.simulate()
            simulation.render()
        if simulation.renderer:
            simulation.renderer.save()
