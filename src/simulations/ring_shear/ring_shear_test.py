import numpy as np
import warp as wp
import warp.render
import warp.sim
import json
import os
import csv
import argparse
import sys
from pxr import Usd, UsdGeom, Gf

sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))

from dem_core.dem import *
from dem_core.sim import MeshImporter, MeshController
from dem_core.integrate import *

np.random.seed(42)
rng = np.random.default_rng(42)

MAX_CONTACTS_PER_PARTICLE = 25
GROUND_CONTACT_SLOT = 0
CELL_CONTACT_SLOT = 1
LID_CONTACT_SLOT = 2
PARTICLE_CONTACT_START = 3


class RingShearCellController:
    """Controller for ring shear cell with complex rotation profile"""
    
    def __init__(self, mesh, position_offset=wp.vec3(0.0, 0.0, 0.0)):
        self.mesh = mesh
        self.original_points = mesh.points.numpy().copy()
        self.position_offset = position_offset
        self.center = wp.vec3(0.0, 0.0, 0.0)  # Will be calculated
        self.position = wp.vec3(0.0, 0.0, 0.0)
        self.rotation = wp.quat_identity()
        self.angular_velocity = wp.vec3(0.0, 0.0, 0.0)
        self.linear_velocity = wp.vec3(0.0, 0.0, 0.0)
        
        # Track total rotation angle for stable rotation
        self.total_rotation_angle = 0.0
        
        # Apply position offset to mesh points and calculate center
        points_np = self.original_points
        offset_np = np.array([position_offset.x, position_offset.y, position_offset.z])
        points_np = points_np + offset_np
        
        # Update mesh with offset points
        self.mesh.points = wp.array(points_np, dtype=wp.vec3)
        self.original_points = points_np.copy()
        
        self.center = wp.vec3(
            np.mean(points_np[:, 0]),
            np.mean(points_np[:, 1]), 
            np.mean(points_np[:, 2])
        )
        
    def update(self, sim_time, dt):
        """Update cell rotation based on time-dependent profile"""
        # Cell Rotation Motion profile (simplified to 3s):
        # 0s - 3s: Angular velocity [0, -0.02, 0] Hz
        
        if sim_time < 3.0:
            # Continuous rotation at -0.02 Hz around Y axis
            self.angular_velocity = wp.vec3(0.0, -0.02 * 2 * np.pi, 0.0)  # Convert Hz to rad/s
            
            # Update total rotation angle
            angle_increment = wp.length(self.angular_velocity) * dt
            self.total_rotation_angle += angle_increment
        else:
            # After 3s: No rotation
            self.angular_velocity = wp.vec3(0.0, 0.0, 0.0)
        
        # Always reconstruct mesh from original points + total rotation
        # This prevents accumulation of floating-point errors
        # NOTE: original_points already includes the position offset from __init__
        points_np = self.original_points.copy()
        
        # Calculate center (offset already applied in original_points)
        center_np = np.array([
            np.mean(points_np[:, 0]),
            np.mean(points_np[:, 1]), 
            np.mean(points_np[:, 2])
        ])
        
        # Apply total rotation if any
        if abs(self.total_rotation_angle) > 1e-6:
            # Create rotation matrix for total rotation around Y axis
            cos_a = np.cos(self.total_rotation_angle)
            sin_a = np.sin(self.total_rotation_angle)
            rot_matrix = np.array([
                [cos_a,  0.0, sin_a],
                [0.0,    1.0, 0.0  ],
                [-sin_a, 0.0, cos_a]
            ])
            
            # Rotate around center
            points_centered = points_np - center_np
            points_rotated = np.dot(points_centered, rot_matrix)
            points_np = points_rotated + center_np
        
        # Update mesh with clean transformation
        self.mesh.points = wp.array(points_np, dtype=wp.vec3)
        
        # Update center
        self.center = wp.vec3(
            np.mean(points_np[:, 0]),
            np.mean(points_np[:, 1]), 
            np.mean(points_np[:, 2])
        )
        
        return self.position, self.rotation, self.linear_velocity, self.angular_velocity


class RingShearLidController:
    """Controller for ring shear lid with complex force-controlled motion"""
    
    def __init__(self, mesh, position_offset=wp.vec3(0.0, 0.0, 0.0)):
        self.mesh = mesh
        self.original_points = mesh.points.numpy().copy()
        self.position_offset = position_offset
        self.center = wp.vec3(0.0, 0.0, 0.0)  # Will be calculated
        self.position = wp.vec3(0.0, 0.0, 0.0)
        self.rotation = wp.quat_identity()
        self.velocity = wp.vec3(0.0, 0.0, 0.0)
        self.angular_velocity = wp.vec3(0.0, 0.0, 0.0)
        
        # Lid motion parameters - force-based control (Rocky DEM approach)
        self.full_applied_force = -1.4652  # N, total downward force from Rocky specification
        self.applied_force = self.full_applied_force  # Will be scaled later based on simulation type
        self.initial_y_position = None  # Will be set after offset is applied
        self.upward_force_from_particles = 0.0  # Will be calculated from particle contacts
        
        # For dynamics integration (very small mass just for numerical stability)
        self.effective_mass = 0.001  # kg, minimal mass for F=ma integration
        
        # Apply position offset to mesh points and calculate center
        points_np = self.original_points
        offset_np = np.array([position_offset.x, position_offset.y, position_offset.z])
        points_np = points_np + offset_np
        
        # Update mesh with offset points
        self.mesh.points = wp.array(points_np, dtype=wp.vec3)
        self.original_points = points_np.copy()
        
        self.center = wp.vec3(
            np.mean(points_np[:, 0]),
            np.mean(points_np[:, 1]), 
            np.mean(points_np[:, 2])
        )
        
        # Store initial position for force-based dynamics
        self.initial_y_position = self.center.y
        
        print(f"Lid force-based setup: Initial Y={self.initial_y_position:.6f}m, Applied force={self.applied_force}N")
    
    def set_force_scaling(self, use_quarter_slice=True):
        """Scale the applied force based on simulation geometry"""
        if use_quarter_slice:
            self.applied_force = self.full_applied_force * 0.25  # Quarter slice
            print(f"Lid force scaled for quarter slice: {self.applied_force:.4f}N (was {self.full_applied_force:.4f}N)")
        else:
            self.applied_force = self.full_applied_force  # Full geometry
            print(f"Lid force for full geometry: {self.applied_force:.4f}N")
        
    def update(self, sim_time, dt, upward_force_from_particles=0.0):
        """Update lid position using force-based equilibrium dynamics (Rocky approach)"""
        
        # Store the upward force from particle contacts (calculated in apply_mesh_forces)
        self.upward_force_from_particles = upward_force_from_particles
        
        # Calculate net force: Rocky's applied force + Upward force from particles
        # The applied_force (-1.4652 N) is the TOTAL downward force Rocky applies
        net_force_y = self.applied_force + self.upward_force_from_particles
        
        # Free body translation in Y-direction only: F = ma (using minimal mass for integration)
        acceleration_y = net_force_y / self.effective_mass
        
        # Update velocity using simple Euler integration
        self.velocity = wp.vec3(0.0, self.velocity.y + acceleration_y * dt, 0.0)
        
        # Apply velocity damping to prevent oscillations (very light damping)
        damping_factor = 0.99
        self.velocity = wp.vec3(0.0, self.velocity.y * damping_factor, 0.0)
        
        # Calculate displacement
        displacement_y = self.velocity.y * dt
        
        # Physical constraints: prevent lid from going below cell top level
        min_lid_y = 0.022  # Cell top is at ~0.022m, lid should not go below this
        new_center_y = self.center.y + displacement_y
        
        if new_center_y < min_lid_y:
            # Constrain lid position and stop downward motion
            displacement_y = min_lid_y - self.center.y
            self.velocity = wp.vec3(0.0, 0.0, 0.0)  # Stop downward motion
            print(f"WARNING: Lid constrained at Y={min_lid_y:.6f}m to prevent passing through cell")
        
        # Apply displacement to mesh points (Y-direction only)
        displacement = np.array([0.0, displacement_y, 0.0])
        points_np = self.mesh.points.numpy()
        points_np += displacement
        self.mesh.points = wp.array(points_np, dtype=wp.vec3)
        
        # Update center position
        self.center = wp.vec3(
            self.center.x,
            self.center.y + displacement_y,
            self.center.z
        )
        
        # Update position tracking
        self.position = wp.vec3(
            self.position.x,
            self.position.y + displacement_y,
            self.position.z
        )
        
        # Debug output every 10000 timesteps
        if int(sim_time * 1e6) % 10000 == 0:  # Every 10000 timesteps
            descent = self.initial_y_position - self.center.y
            print(f"DEBUG Lid: t={sim_time:.3f}s, Y={self.center.y:.6f}m, descent={descent*1000:.2f}mm")
            print(f"  Forces: Applied={self.applied_force:.3f}N, Particles={self.upward_force_from_particles:.3f}N, Net={net_force_y:.3f}N")
            print(f"  Motion: vel={self.velocity.y:.6f}m/s, accel={acceleration_y:.3f}m/s²")
        
        return self.position, self.rotation, self.velocity, self.angular_velocity


class RingShearTest:
    def __init__(self, config_path="ring_shear_config.json", stage_path="ring_shear.usd", use_rayleigh_timestep=False):
        # Handle both relative and absolute config paths
        if not os.path.isabs(config_path):
            config_path = os.path.abspath(config_path)
        
        with open(config_path, 'r') as f:
            config = json.load(f)
        
        self.config = config
        
        self._load_material_properties(config)
        self._load_contact_properties(config)
        self._load_test_parameters(config)
        
        self._setup_timestep(config, use_rayleigh_timestep)
        self._initialize_simulation()
        self._setup_renderer(stage_path)
        self._setup_geometry()
        self._create_initial_particles()
        
        # Initialize energy logging
        self.energy_log = []
        
        # Force accumulation arrays for mesh reaction forces (Newton's 3rd law)
        self.lid_force_accumulator = wp.zeros(3, dtype=wp.float32)  # [Fx, Fy, Fz] forces on lid from particles
        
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
        self.mean_radius = particle_cfg.get("mean_radius", 0.001)
        self.std_radius = particle_cfg.get("std_radius", 0.0001)
        
        # Enable JKR model by default for ring shear test
        self.enable_jkr = config.get("adhesion", {}).get("enable_jkr", True)
        self.surface_energy = config.get("adhesion", {}).get("surface_energy", 0.1)
        self.use_jkr = int(self.enable_jkr)
        
        if self.enable_jkr:
            print(f"JKR adhesive model enabled with surface energy: {self.surface_energy} J/m²")

    def _load_contact_properties(self, config):
        contact = config["contact"]
        self.boundary_friction_static = contact["boundary_friction_static"]
        self.boundary_friction_dynamic = contact["boundary_friction_dynamic"]
        self.particle_friction_static = contact["particle_friction_static"]
        self.particle_friction_dynamic = contact["particle_friction_dynamic"]

    def _load_test_parameters(self, config):
        test_cfg = config["ring_shear_test"]
        self.cell_radius = test_cfg["cell_radius"]
        self.cell_height = test_cfg["cell_height"]
        self.fill_height = test_cfg["fill_height"]
        self.normal_stress = test_cfg["normal_stress"]
        self.shear_rate = test_cfg["shear_rate"]  # rad/s
        
        # Cylindrical periodic boundary parameters for quarter slice
        self.use_quarter_slice = test_cfg.get("use_quarter_slice", True)
        self.angle_min = test_cfg.get("angle_min", 0.0)  # radians
        self.angle_max = test_cfg.get("angle_max", np.pi/2)  # π/2 for quarter slice
        
        # Test phases timing (simplified for Rocky replication)
        self.test_duration = test_cfg.get("test_duration", 5.2)  # Total test time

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
            # Render ground plane with larger size to ensure visibility
            self.renderer.render_ground(size=2.0)  # 2m x 2m ground plane (larger than cell)
            self.add_camera(stage_path)
        else:
            self.renderer = None

    def _setup_geometry(self):
        """Setup the ring shear test geometry: cylindrical cell and lid from USD files"""
        self.mesh_importer = MeshImporter()
        project_root = os.getcwd()
        
        # Load ring shear cell from USD file
        cell_mesh_file = os.path.join(project_root, "assets", "meshes", "rsc_cell.usd")
        # Based on debug inspection - actual mesh is at /root/rsc_cell/rsc_cell
        cell_prim_paths = ["/root/rsc_cell/rsc_cell"]
        
        self.cell_mesh = None
        for prim_path in cell_prim_paths:
            try:
                # Load cell mesh with proper scaling
                self.cell_mesh = self.mesh_importer.load_mesh(cell_mesh_file, prim_path)
                print(f"Successfully loaded cell mesh from {prim_path}")
                break
            except Exception as e:
                print(f"Failed to load cell mesh from {prim_path}: {e}")
                continue
        
        if self.cell_mesh is None:
            raise RuntimeError(f"Could not load cell mesh from {cell_mesh_file}. Tried paths: {cell_prim_paths}")
        
        # Debug: Check mesh properties (brief)
        cell_points = self.cell_mesh.points.numpy()
        print(f"Cell mesh: {len(cell_points)} vertices, bounds Y: {np.min(cell_points[:, 1]):.3f} to {np.max(cell_points[:, 1]):.3f}m")
        
        # Load ring shear lid from USD file  
        lid_mesh_file = os.path.join(project_root, "assets", "meshes", "rsc_lid.usd")
        # Based on debug inspection - actual mesh is at /root/rsc_lid/rsc_lid
        lid_prim_paths = ["/root/rsc_lid/rsc_lid"]
        
        self.lid_mesh = None
        for prim_path in lid_prim_paths:
            try:
                self.lid_mesh = self.mesh_importer.load_mesh(lid_mesh_file, prim_path)
                print(f"Successfully loaded lid mesh from {prim_path}")
                break
            except Exception as e:
                print(f"Failed to load lid mesh from {prim_path}: {e}")
                continue
                
        if self.lid_mesh is None:
            raise RuntimeError(f"Could not load lid mesh from {lid_mesh_file}. Tried paths: {lid_prim_paths}")
        
        # Create advanced mesh controllers with complex motion profiles
        # Position cell above ground level: bottom at Y=0
        # Cell original: Min [-0.046, -0.018, -0.046], needs offset +0.018 in Y
        cell_offset = wp.vec3(0.0, 0.018, 0.0)
        self.cell_controller = RingShearCellController(mesh=self.cell_mesh, position_offset=cell_offset)
        
        # Position lid above cell: lid bottom should be around Y=0.022 (top of cell)
        # Lid original: Min [-0.043, -0.0022, -0.043], needs offset to move bottom to Y=0.022
        lid_offset = wp.vec3(0.0, 0.0242, 0.0)  # 0.022 - (-0.0022) = 0.0242
        self.lid_controller = RingShearLidController(mesh=self.lid_mesh, position_offset=lid_offset)
        
        # Scale lid force for quarter slice simulation
        self.lid_controller.set_force_scaling(self.use_quarter_slice)
        
        print("Ring shear geometry setup completed successfully")
        
        # Warning about mesh rotational symmetry for periodic boundaries
        if self.use_quarter_slice:
            print("\n⚠️  IMPORTANT: Quarter slice periodic boundaries require")
            print("   that the mesh geometry is rotationally symmetric.")
            print("   If particles experience 'jumps' at boundaries (0° ↔ 90°),") 
            print("   the mesh may not be perfectly symmetric between these edges.")

    def _create_initial_particles(self):
        """Create particles inside the ring shear cell quarter slice"""
        print(f"\nCreating particles in ring shear cell quarter slice...")
        
        # Calculate volume for quarter slice - ANNULAR geometry (gear-like cell)
        # Based on cell mesh structure: inner radius 23mm, outer radius 43mm
        inner_radius = 0.023  # Inner cylinder with teeth: 20mm base + 3mm teeth
        outer_radius = 0.043  # Outer cylinder base: 43mm (teeth create inward grooves)
        
        if self.use_quarter_slice:
            angular_fraction = (self.angle_max - self.angle_min) / (2 * np.pi)
            # Annular area: π(R² - r²) 
            annular_area = np.pi * (outer_radius**2 - inner_radius**2)
            fill_volume = angular_fraction * annular_area * self.fill_height
            print(f"Quarter slice angular fraction: {angular_fraction:.3f}")
            print(f"Annular geometry - Inner: {inner_radius:.3f}m, Outer: {outer_radius:.3f}m")
        else:
            annular_area = np.pi * (outer_radius**2 - inner_radius**2)
            fill_volume = annular_area * self.fill_height
            
        particle_volume = (4.0/3.0) * np.pi * self.mean_radius**3
        packing_fraction = 0.75  # Higher packing fraction to match Rocky reference (was 0.6 = 60% height)
        num_particles = int(fill_volume * packing_fraction / particle_volume)
        
        # Calculate actual fill bounds (allow overfill - lid will compress to equilibrium) 
        cell_bottom_y = 0.0     # Cell bottom after +0.018 offset: 0.0 (not the offset value!)
        lid_initial_y = 0.022   # Lid bottom after +0.0242 offset: 0.022 (not the offset value!)
        max_fill_y = cell_bottom_y + self.fill_height  # Allow full fill height (lid will compress)
        actual_fill_height = self.fill_height
        
        print(f"Fill volume: {fill_volume:.6f} m³")
        print(f"Particle placement bounds: Y = {cell_bottom_y:.4f}m to {max_fill_y:.4f}m (height: {actual_fill_height:.4f}m)")
        print(f"Radial bounds: inner = {inner_radius:.4f}m, outer = {outer_radius:.4f}m")
        if self.use_quarter_slice:
            print(f"Angular bounds: {self.angle_min:.4f} to {self.angle_max:.4f} rad ({np.degrees(self.angle_min):.1f}° to {np.degrees(self.angle_max):.1f}°)")
        print(f"Target number of particles: {num_particles}")
        
        if num_particles == 0:
            print("No particles to create")
            return
        
        # Generate particles using dense volume filling approach (create more, remove invalid ones)
        positions = []
        particle_radii_list = []
        
        print(f"Placing particles using dense volume filling (overpopulate + remove invalid)")
        print(f"Target: {num_particles} particles")
        
        # Store radii for reference
        self.inner_radius = inner_radius
        self.outer_radius = outer_radius
        
        # Step 1: Generate WAY more particles than needed, distributed throughout the valid volume
        oversample_factor = 2.0  # Generate 2x more particles than target (more realistic)
        candidate_count = int(num_particles * oversample_factor)
        
        print(f"Generating {candidate_count} candidate particles...")
        
        def is_in_valid_geometry(x, y, z, radius):
            """Check if position is within valid annular quarter slice geometry"""
            # Check radial bounds
            r_pos = np.sqrt(x*x + z*z)
            if r_pos < inner_radius + radius or r_pos > outer_radius - radius:
                return False
            
            # Check angular bounds (quarter slice)
            if self.use_quarter_slice:
                angle = np.arctan2(z, x)
                # Normalize angle to [0, 2π] range
                if angle < 0:
                    angle += 2 * np.pi
                
                # Check if angle is in quarter slice [angle_min, angle_max] 
                if angle < self.angle_min or angle > self.angle_max:
                    return False
            
            # Check height bounds (rough check first)
            cell_bottom_y = 0.0
            max_fill_y = cell_bottom_y + self.fill_height
            if y < cell_bottom_y + radius or y > max_fill_y - radius:
                return False
            
            return True
        
        def is_above_mesh_surface(positions, radii, mesh):
            """Check if particles are above mesh surface using batch mesh collision detection"""
            if len(positions) == 0:
                return np.array([], dtype=bool)
            
            # Convert to Warp arrays for GPU processing
            pos_wp = wp.array(positions, dtype=wp.vec3)
            radii_wp = wp.array(radii, dtype=wp.float32)
            valid_wp = wp.zeros(len(positions), dtype=wp.int32)
            
            # Launch kernel to check mesh collisions
            wp.launch(
                kernel=validate_mesh_positions,
                dim=len(positions),
                inputs=[pos_wp, radii_wp, mesh.id, valid_wp]
            )
            
            # Convert back to numpy boolean array
            wp.synchronize()
            valid_np = valid_wp.numpy()
            return valid_np.astype(bool)
        
        # Generate candidate particles using hybrid grid + random approach for better packing
        candidates = []
        candidate_radii = []
        
        # Calculate approximate grid spacing for systematic coverage
        particle_diameter = 2.0 * self.mean_radius
        angular_resolution = particle_diameter / ((inner_radius + outer_radius) / 2)  # Angular spacing
        radial_resolution = particle_diameter * 0.8  # Slightly overlapping in radial direction
        height_resolution = particle_diameter * 0.8  # Slightly overlapping in height
        
        # Generate systematic grid points with random perturbations
        num_angular_steps = int((self.angle_max - self.angle_min) / angular_resolution) + 1
        num_radial_steps = int((outer_radius - inner_radius) / radial_resolution) + 1
        num_height_steps = int(self.fill_height / height_resolution) + 1
        
        print(f"Grid resolution: {num_angular_steps}×{num_radial_steps}×{num_height_steps} = {num_angular_steps*num_radial_steps*num_height_steps} grid points")
        
        grid_candidates = 0
        for i_ang in range(num_angular_steps):
            for i_rad in range(num_radial_steps):
                for i_height in range(num_height_steps):
                    # Base grid position
                    angle_base = self.angle_min + i_ang * angular_resolution
                    radius_base = inner_radius + i_rad * radial_resolution
                    height_base = i_height * height_resolution
                    
                    # Add random perturbation (±30% of grid spacing)
                    angle_pert = rng.uniform(-0.3 * angular_resolution, 0.3 * angular_resolution)
                    radius_pert = rng.uniform(-0.3 * radial_resolution, 0.3 * radial_resolution)
                    height_pert = rng.uniform(-0.3 * height_resolution, 0.3 * height_resolution)
                    
                    angle = angle_base + angle_pert
                    radius = radius_base + radius_pert
                    height = height_base + height_pert
                    
                    # Convert to Cartesian
                    x = radius * np.cos(angle)
                    z = radius * np.sin(angle)
                    y = height
                    
                    # Random particle radius
                    particle_radius = rng.uniform(
                        self.mean_radius - self.std_radius,
                        self.mean_radius + self.std_radius
                    )
                    particle_radius = max(particle_radius, 1e-5)
                    
                    # Check if in valid geometry
                    if is_in_valid_geometry(x, y, z, particle_radius):
                        candidates.append([x, y, z])
                        candidate_radii.append(particle_radius)
                        grid_candidates += 1
                        
                        if len(candidates) >= candidate_count:
                            break
                if len(candidates) >= candidate_count:
                    break
            if len(candidates) >= candidate_count:
                break
        
        print(f"Generated {grid_candidates} grid-based candidates")
        
        # Fill remaining with pure random if needed
        while len(candidates) < candidate_count:
            # Generate random position in annular quarter slice
            if self.use_quarter_slice:
                # Random angle in quarter slice
                angle = rng.uniform(self.angle_min, self.angle_max)
                # Random radius (uniform in area, not radius)
                r_sq = rng.uniform(inner_radius**2, outer_radius**2)
                r = np.sqrt(r_sq)
                x = r * np.cos(angle)
                z = r * np.sin(angle)
            else:
                # Full circle
                angle = rng.uniform(0, 2 * np.pi)
                r_sq = rng.uniform(inner_radius**2, outer_radius**2)
                r = np.sqrt(r_sq)
                x = r * np.cos(angle)
                z = r * np.sin(angle)
            
            # Random height
            cell_bottom_y = 0.0
            max_fill_y = cell_bottom_y + self.fill_height
            y = rng.uniform(cell_bottom_y, max_fill_y)
            
            # Random radius
            radius = rng.uniform(
                self.mean_radius - self.std_radius,
                self.mean_radius + self.std_radius
            )
            radius = max(radius, 1e-5)
            
            # Check if in valid geometry
            if is_in_valid_geometry(x, y, z, radius):
                candidates.append([x, y, z])
                candidate_radii.append(radius)
                
                if len(candidates) % 1000 == 0:
                    progress_pct = (len(candidates) / candidate_count) * 100
                    print(f"\rCandidates: {len(candidates)}/{candidate_count} ({progress_pct:.1f}%)", end='', flush=True)
        
        print(f"\nGenerated {len(candidates)} valid candidate particles")
        
        # Step 2: Filter out particles that are below/inside mesh surface
        print("Filtering particles below mesh surface...")
        if len(candidates) > 0:
            mesh_valid = is_above_mesh_surface(candidates, candidate_radii, self.cell_mesh)
            candidates_filtered = [candidates[i] for i in range(len(candidates)) if mesh_valid[i]]
            radii_filtered = [candidate_radii[i] for i in range(len(candidate_radii)) if mesh_valid[i]]
            
            print(f"Mesh validation: {len(candidates_filtered)}/{len(candidates)} candidates above mesh surface")
            candidates = candidates_filtered
            candidate_radii = radii_filtered
        
        # Step 3: Remove overlapping particles using collision detection
        print("Removing overlapping particles...")
        
        final_positions = []
        final_radii = []
        
        # Use a spatial grid for fast collision detection
        # Particles should just touch: center distance = radius1 + radius2 + small buffer
        cell_size = 2.2 * self.mean_radius  # Grid cell size for spatial hashing
        
        # Calculate grid bounds
        grid_min_x, grid_max_x = -outer_radius, outer_radius
        grid_min_y, grid_max_y = 0.0, self.fill_height
        grid_min_z, grid_max_z = -outer_radius, outer_radius
        
        grid_width = int(np.ceil((grid_max_x - grid_min_x) / cell_size)) + 1
        grid_height = int(np.ceil((grid_max_y - grid_min_y) / cell_size)) + 1
        grid_depth = int(np.ceil((grid_max_z - grid_min_z) / cell_size)) + 1
        
        # Grid to store lists of particle indices
        grid = {}
        
        def get_grid_cell(x, y, z):
            """Get grid cell coordinates for a position"""
            gx = int((x - grid_min_x) / cell_size)
            gy = int((y - grid_min_y) / cell_size)
            gz = int((z - grid_min_z) / cell_size)
            return (gx, gy, gz)
        
        def has_collision(x, y, z, radius, grid, final_positions, final_radii):
            """Check if particle collides with any existing particles"""
            cell = get_grid_cell(x, y, z)
            
            # Check 3x3x3 neighborhood
            for dx in range(-1, 2):
                for dy in range(-1, 2):
                    for dz in range(-1, 2):
                        neighbor_cell = (cell[0] + dx, cell[1] + dy, cell[2] + dz)
                        if neighbor_cell in grid:
                            for existing_idx in grid[neighbor_cell]:
                                ex, ey, ez = final_positions[existing_idx]
                                existing_radius = final_radii[existing_idx]
                                
                                # Check center-to-center distance
                                dist_sq = (x - ex)**2 + (y - ey)**2 + (z - ez)**2
                                min_dist = radius + existing_radius - 0.0001  # Allow slight overlap for denser packing
                                
                                if dist_sq < min_dist**2:
                                    return True
            return False
        
        # Process candidates in random order to avoid bias
        candidate_order = np.arange(len(candidates))
        rng.shuffle(candidate_order)
        
        accepted = 0
        for i, candidate_idx in enumerate(candidate_order):
            x, y, z = candidates[candidate_idx]
            radius = candidate_radii[candidate_idx]
            
            # Check for collisions
            if not has_collision(x, y, z, radius, grid, final_positions, final_radii):
                # Accept this particle
                final_idx = len(final_positions)
                final_positions.append([x, y, z])
                final_radii.append(radius)
                
                # Add to grid
                cell = get_grid_cell(x, y, z)
                if cell not in grid:
                    grid[cell] = []
                grid[cell].append(final_idx)
                
                accepted += 1
                
                # Stop when we have enough particles
                if accepted >= num_particles:
                    break
            
            # Progress update
            if (i + 1) % 1000 == 0:
                progress_pct = ((i + 1) / len(candidates)) * 100
                print(f"\rProcessed: {i+1}/{len(candidates)} ({progress_pct:.1f}%), Accepted: {accepted}", end='', flush=True)
        
        positions = final_positions
        particle_radii_list = final_radii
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
            
            contact_capacity = num_particles * self.max_contacts_per_particle
            self.contact_states = wp.zeros(contact_capacity, dtype=ContactState)
            
            print(f"\nSuccessfully created {num_particles} particles in quarter slice")
            print(f"Placement efficiency: {num_particles}/{int(fill_volume * packing_fraction / particle_volume)} = {num_particles*100/max(1,int(fill_volume * packing_fraction / particle_volume)):.1f}%")
            
            # Debug: Check minimum distances between particles (sample only first 100 particles for speed)
            if num_particles > 0:
                sample_size = min(100, num_particles)
                min_dist_found = float('inf')
                overlaps = 0
                positions_np = np.array(positions)
                radii_np = np.array(particle_radii_list)
                
                for i in range(sample_size):
                    for j in range(i+1, min(sample_size, num_particles)):
                        dist = np.linalg.norm(positions_np[i] - positions_np[j])
                        min_required = radii_np[i] + radii_np[j]
                        min_dist_found = min(min_dist_found, dist)
                        if dist < min_required:
                            overlaps += 1
                
                print(f"Debug: Minimum distance found (sample): {min_dist_found:.6f}m")
                print(f"Debug: Expected minimum: {2.0 * self.mean_radius:.6f}m")
                print(f"Debug: Overlapping pairs in sample: {overlaps}/{sample_size*(sample_size-1)//2}")
                
                if overlaps > 0:
                    print(f"WARNING: {overlaps} overlapping particle pairs detected in sample!")
                else:
                    print("✓ No overlaps detected in sample")
        else:
            print("\nNo particles created.")

    def simulate(self):
        """Main simulation loop for ring shear test with Rocky DEM motion profiles"""
        # Determine current test phase based on simplified 3s profile
        if self.sim_time < 3.0:
            self.test_phase = "shearing"
        else:
            self.test_phase = "post_test"
        
        if len(self.x) == 0:
            self.sim_time += self.sim_dt
            self.frame_start = self.sim_time
            return
        
        step_count = 0
        log_interval_steps = 1000
        prev_total_energy = None
        
        while self.sim_time < self.frame_start + self.frame_dt:
            # Update mesh controllers
            cell_pos, cell_rot, cell_vel, cell_omega = self.cell_controller.update(self.sim_time, self.sim_dt)
            
            # Integration step 1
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
            
            # Build spatial grid and reset forces
            self.grid.build(self.x, self.grid_cell_size)
            wp.launch(kernel=reset_forces_and_torques, dim=len(self.x),
                      inputs=[self.f, self.torque, len(self.x)])
            
            # Apply particle-particle and particle-ground forces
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
                    0.0  # No periodic boundaries
                ]
            )
            
            # Apply cell mesh forces
            if self.cell_mesh is not None:
                wp.launch(
                    kernel=apply_mesh_forces,
                    dim=len(self.x),
                    inputs=[
                        self.x, self.v, self.omega,
                        self.f, self.torque,
                        self.particle_mass, self.particle_radii,
                        self.cell_mesh.id,
                        cell_vel, cell_omega,
                        self.cell_controller.center,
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
            
            # Get lid motion first (needed for force calculation)
            lid_pos, lid_rot, lid_vel, lid_omega = self.lid_controller.update(self.sim_time, self.sim_dt, 0.0)  # Initial update without particle forces
            
            # Calculate upward force from particles to lid (Newton's 3rd law)
            upward_force_from_particles = 0.0
            if self.lid_mesh is not None:
                # Reset force accumulator
                wp.launch(
                    kernel=reset_force_accumulator,
                    dim=3,
                    inputs=[self.lid_force_accumulator]
                )
                
                # Accumulate reaction forces from particles to lid
                wp.launch(
                    kernel=accumulate_lid_forces,
                    dim=len(self.x),
                    inputs=[
                        self.x, self.v, self.omega,
                        self.particle_mass, self.particle_radii,
                        self.lid_mesh.id,
                        lid_vel, lid_omega,
                        self.lid_controller.center,
                        self.contact_states, len(self.x),
                        self.max_contacts_per_particle,
                        self.youngs_modulus, self.boundary_youngs_modulus,
                        self.poisson_ratio,
                        self.boundary_friction_static, self.boundary_friction_dynamic,
                        self.restitution, self.damping,
                        self.rolling_resistance, self.tangential_stiffness_ratio,
                        self.sim_dt, self.use_jkr, self.surface_energy,
                        self.lid_force_accumulator
                    ]
                )
                
                # Get accumulated Y-force (upward force from particles)
                wp.synchronize()
                lid_forces = self.lid_force_accumulator.numpy()
                upward_force_from_particles = lid_forces[1]  # Y-component (upward)
                
                # Update lid with calculated particle forces (final update)
                lid_pos, lid_rot, lid_vel, lid_omega = self.lid_controller.update(self.sim_time, self.sim_dt, upward_force_from_particles)
                
                wp.launch(
                    kernel=apply_mesh_forces,
                    dim=len(self.x),
                    inputs=[
                        self.x, self.v, self.omega,
                        self.f, self.torque,
                        self.particle_mass, self.particle_radii,
                        self.lid_mesh.id,
                        lid_vel, lid_omega,
                        self.lid_controller.center,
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
            
            # Integration step 2
            wp.launch(
                kernel=integrate_step2,
                dim=len(self.x),
                inputs=[
                    self.v, self.omega, self.f, self.torque,
                    self.particle_mass, self.particle_inertia,
                    self.gravity, self.sim_dt
                ]
            )
            
            # Apply velocity damping for stability (especially during initial settling)
            if self.sim_time < 0.2:  # Back to original damping period
                damping_factor = 0.99  # Back to original damping strength
                wp.launch(
                    kernel=apply_velocity_damping,
                    dim=len(self.x),
                    inputs=[self.v, self.omega, damping_factor]
                )
            
            # Velocity limiter to prevent explosive behavior (relaxed limits)
            max_velocity = 0.5  # m/s - restored to original value
            max_angular_velocity = 50.0  # rad/s - restored to original value
            wp.launch(
                kernel=apply_velocity_limiter,
                dim=len(self.x),
                inputs=[self.v, self.omega, max_velocity, max_angular_velocity]
            )
            
            # Apply cylindrical periodic boundaries for quarter slice (ONLY angular wrapping)
            if self.use_quarter_slice:
                wp.launch(
                    kernel=apply_cylindrical_periodic_boundaries,
                    dim=len(self.x),
                    inputs=[self.x, self.v, self.angle_min, self.angle_max]
                )
            
            wp.synchronize()
            
            # Log energy measurements periodically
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

                progress_pct = (self.sim_time / 3.0) * 100  # Assuming 3s duration
                print(f"\nProgress: {progress_pct:.1f}% (t={self.sim_time:.3f}s) - Phase: {self.test_phase}")
                print(f"KE (trans): {ke_trans:.6f} J")
                print(f"KE (rot):   {ke_rot:.6f} J")
                print(f"PE (grav):  {pe_grav:.6f} J")
                print(f"Total E:    {total_energy:.6f} J")
                if prev_total_energy is not None:
                    print(f"ΔE = {delta_e:.6f} J")

                prev_total_energy = total_energy
            
            self.sim_time += self.sim_dt
            step_count += 1
        
        self.frame_start = self.sim_time





    def render(self):
        """Render the ring shear test visualization"""
        if self.renderer is None:
            return
        
        wp.synchronize()
        
        self.renderer.begin_frame(self.sim_time)
        
        # Render cell mesh
        if self.cell_mesh is not None:
            cell_points = self.cell_mesh.points.numpy()
            cell_indices = self.cell_mesh.indices.numpy().reshape(-1)
            cell_colors = [(0.8, 0.8, 0.8) for _ in range(len(cell_points))]
            
            self.renderer.render_mesh(
                name="cell",
                points=cell_points,
                indices=cell_indices,
                colors=cell_colors
            )
        
        # Render lid mesh
        if self.lid_mesh is not None:
            lid_points = self.lid_mesh.points.numpy()
            lid_indices = self.lid_mesh.indices.numpy().reshape(-1)
            lid_colors = [(0.9, 0.9, 0.9) for _ in range(len(lid_points))]  # Light gray
            
            self.renderer.render_mesh(
                name="lid",
                points=lid_points,
                indices=lid_indices,
                colors=lid_colors
            )
        
        # Render particles
        if len(self.x) > 0:
            particle_positions = self.x.numpy()
            particle_radii = self.particle_radii.numpy()
            
            self.renderer.render_points(
                name="particles",
                points=particle_positions,
                radius=particle_radii,
                colors=(1.0, 0.0, 0.0)
            )
        
        self.renderer.end_frame()

    def save_energy_log(self, filename="ring_shear_energy.csv"):
        """Save energy log to CSV"""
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
        """Add multiple cameras to USD stage for better visualization and debugging"""
        stage = Usd.Stage.Open(stage_path)
        
        # Camera 1: Top view - Based on user's working settings
        camera_top_path = "/World/CameraTop"
        camera_top = UsdGeom.Camera.Define(stage, camera_top_path)
        camera_top_xform = UsdGeom.Xformable(camera_top)
        
        # Use user's working settings: Y=10.0, X rotation=270°
        top_pos = Gf.Vec3f(0.0, 10.0, 0.0)  # User's working Y translation
        camera_top_xform.AddTranslateOp().Set(top_pos)
        camera_top_xform.AddRotateXYZOp().Set(Gf.Vec3f(270.0, 0.0, 0.0))  # User's working X rotation
        camera_top_xform.AddScaleOp().Set(Gf.Vec3f(1.0, 1.0, 1.0))
        
        # Working camera settings
        camera_top.GetHorizontalApertureAttr().Set(2.0)
        camera_top.GetVerticalApertureAttr().Set(15.3)
        camera_top.GetFocusDistanceAttr().Set(1.0)
        camera_top.GetProjectionAttr().Set(UsdGeom.Tokens.orthographic)
        
        # Camera 2: Side view - Looking at ground level scene
        camera_side_path = "/World/CameraSide"
        camera_side = UsdGeom.Camera.Define(stage, camera_side_path)
        camera_side_xform = UsdGeom.Xformable(camera_side)
        
        # Side view: close to ground level, looking from side
        side_pos = Gf.Vec3f(0.15, 0.02, 0.0)  # 15cm to side, 2cm above ground
        camera_side_xform.AddTranslateOp().Set(side_pos)
        camera_side_xform.AddRotateXYZOp().Set(Gf.Vec3f(0.0, 270.0, 0.0))  # Look toward center (-X direction)
        camera_side_xform.AddScaleOp().Set(Gf.Vec3f(1.0, 1.0, 1.0))
        
        camera_side.GetHorizontalApertureAttr().Set(2.0)
        camera_side.GetVerticalApertureAttr().Set(15.3)
        camera_side.GetFocusDistanceAttr().Set(1.0)
        camera_side.GetProjectionAttr().Set(UsdGeom.Tokens.orthographic)
        
        # Camera 3: 45-degree view - Close to scene, angled down
        camera_45_path = "/World/Camera45"
        camera_45 = UsdGeom.Camera.Define(stage, camera_45_path)
        camera_45_xform = UsdGeom.Xformable(camera_45)
        
        # 45-degree view: close to scene
        pos_45 = Gf.Vec3f(0.1, 0.1, -0.1)  # Much closer to scene
        camera_45_xform.AddTranslateOp().Set(pos_45)
        camera_45_xform.AddRotateXYZOp().Set(Gf.Vec3f(315.0, 45.0, 0.0))  # Look toward center
        camera_45_xform.AddScaleOp().Set(Gf.Vec3f(1.0, 1.0, 1.0))
        
        camera_45.GetHorizontalApertureAttr().Set(2.0)
        camera_45.GetVerticalApertureAttr().Set(15.3)
        camera_45.GetFocusDistanceAttr().Set(1.0)
        camera_45.GetProjectionAttr().Set(UsdGeom.Tokens.perspective)

        stage.GetRootLayer().Save()
        
        print(f"Multiple cameras added successfully (based on user's working settings):")
        print(f"  - Top view: {camera_top_path} at {top_pos} with X rotation 270°")
        print(f"  - Side view: {camera_side_path} at {side_pos}")
        print(f"  - 45° view: {camera_45_path} at {pos_45}")
        print(f"Cell dimensions for reference: radius={self.cell_radius}m, height={self.cell_height}m")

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


@wp.kernel
def apply_velocity_damping(
    v: wp.array(dtype=wp.vec3),
    omega: wp.array(dtype=wp.vec3),
    damping_factor: float
):
    """Apply velocity damping to help stabilize simulation"""
    tid = wp.tid()
    v[tid] = v[tid] * damping_factor
    omega[tid] = omega[tid] * damping_factor


@wp.kernel 
def apply_velocity_limiter(
    v: wp.array(dtype=wp.vec3),
    omega: wp.array(dtype=wp.vec3),
    max_velocity: float,
    max_angular_velocity: float
):
    """Limit particle velocities to prevent explosive behavior"""
    tid = wp.tid()
    
    # Limit linear velocity
    vel = v[tid]
    vel_mag = wp.length(vel)
    if vel_mag > max_velocity:
        v[tid] = vel * (max_velocity / vel_mag)
    
    # Limit angular velocity  
    ang_vel = omega[tid]
    ang_vel_mag = wp.length(ang_vel)
    if ang_vel_mag > max_angular_velocity:
        omega[tid] = ang_vel * (max_angular_velocity / ang_vel_mag)




@wp.kernel
def reset_force_accumulator(force_accumulator: wp.array(dtype=wp.float32)):
    """Reset force accumulator to zero"""
    tid = wp.tid()
    if tid < force_accumulator.shape[0]:
        force_accumulator[tid] = 0.0


@wp.kernel
def accumulate_lid_forces(
    x: wp.array(dtype=wp.vec3),
    v: wp.array(dtype=wp.vec3),
    omega: wp.array(dtype=wp.vec3),
    particle_mass: wp.array(dtype=wp.float32),
    particle_radii: wp.array(dtype=wp.float32),
    mesh: wp.uint64,
    mesh_velocity: wp.vec3,
    mesh_omega: wp.vec3,
    mesh_center: wp.vec3,
    contact_states: wp.array(dtype=ContactState),
    num_particles: int,
    max_contacts_per_particle: int,
    youngs_modulus: float,
    boundary_youngs_modulus: float,
    poisson_ratio: float,
    boundary_friction_static: float,
    boundary_friction_dynamic: float,
    restitution: float,
    damping: float,
    rolling_resistance: float,
    tangential_stiffness_ratio: float,
    dt: float,
    use_jkr: int,
    surface_energy: float,
    force_accumulator: wp.array(dtype=wp.float32)  # [Fx, Fy, Fz] - forces on mesh from particles
):
    """Calculate and accumulate reaction forces from particles to lid mesh (Newton's 3rd law)"""
    tid = wp.tid()
    if tid >= num_particles:
        return

    pos = x[tid]
    vel = v[tid]
    radius = particle_radii[tid]
    mass = particle_mass[tid]
    omega_p = omega[tid]

    max_dist = radius * 2.0
    query = wp.mesh_query_point(mesh, pos, max_dist)

    if query.result:
        p = wp.mesh_eval_position(mesh, query.face, query.u, query.v)
        delta = pos - p
        dist = wp.length(delta)
        normal = wp.normalize(delta)
        
        if dist < radius:
            overlap = radius - dist
            contact_idx = tid * max_contacts_per_particle + 2  # LID_CONTACT_SLOT
            if contact_idx >= contact_states.shape[0]:
                return

            contact = contact_states[contact_idx]
            contact.particle_idx = -1
            contact.active = 1
            contact.normal = normal
            
            contact_point = p + (normal * 0.5 * overlap)
            relative_pos = contact_point - mesh_center
            mesh_point_vel = mesh_velocity + wp.cross(mesh_omega, relative_pos)
            R_c = radius - overlap/2.0
            v_rel = compute_relative_velocity(vel, mesh_point_vel, omega_p, mesh_omega, R_c, R_c, normal)

            fn, ft = compute_contact_forces(
                n=normal,
                s_n=overlap,
                v_rel=v_rel,
                contact=contact,
                youngs_modulus=youngs_modulus,
                boundary_youngs_modulus=boundary_youngs_modulus,
                poisson_ratio=poisson_ratio,
                mass_i=mass,
                mass_j=-1.0,
                restitution=restitution,
                boundary_friction_static=boundary_friction_static,
                boundary_friction_dynamic=boundary_friction_dynamic,
                particle_friction_static=boundary_friction_static,
                particle_friction_dynamic=boundary_friction_dynamic,
                eta=damping,
                r_i=radius,
                r_j=-1.0,
                dt=dt,
                use_jkr=use_jkr,
                surface_energy=surface_energy
            )

            # Newton's 3rd law: Force on mesh = -(force on particle)
            mesh_force = -(fn + ft)
            
            # Accumulate forces on mesh (atomic operations for thread safety)
            wp.atomic_add(force_accumulator, 0, mesh_force[0])  # Fx
            wp.atomic_add(force_accumulator, 1, mesh_force[1])  # Fy  <- This is the upward force!
            wp.atomic_add(force_accumulator, 2, mesh_force[2])  # Fz
            
            contact_states[contact_idx] = contact


@wp.kernel
def validate_mesh_positions(
    positions: wp.array(dtype=wp.vec3),
    radii: wp.array(dtype=wp.float32),
    mesh: wp.uint64,
    valid: wp.array(dtype=wp.int32)
):
    """Check if particle positions are above mesh surface using multi-point sampling for non-convex meshes"""
    tid = wp.tid()
    pos = positions[tid]
    radius = radii[tid]
    
    # Multi-point validation for non-convex mesh geometry
    max_dist = radius * 2.0
    min_clearance = radius * 0.8  # Required clearance from mesh surface
    
    # Check center point
    query_center = wp.mesh_query_point(mesh, pos, max_dist)
    if query_center.result:
        mesh_point_center = wp.mesh_eval_position(mesh, query_center.face, query_center.u, query_center.v)
        delta_center = pos - mesh_point_center
        dist_center = wp.length(delta_center)
        
        if dist_center < min_clearance:
            valid[tid] = 0  # Too close to mesh
            return
    
    # Check additional sample points around particle (4 points in cardinal directions)
    sample_offset = radius * 0.5
    
    # Check +X sample point
    sample_pos_x_pos = wp.vec3(pos[0] + sample_offset, pos[1], pos[2])
    query_sample = wp.mesh_query_point(mesh, sample_pos_x_pos, max_dist)
    if query_sample.result:
        mesh_point_sample = wp.mesh_eval_position(mesh, query_sample.face, query_sample.u, query_sample.v)
        delta_sample = sample_pos_x_pos - mesh_point_sample
        dist_sample = wp.length(delta_sample)
        sample_clearance = wp.length(sample_pos_x_pos - pos) + min_clearance * 0.5
        if dist_sample < sample_clearance:
            valid[tid] = 0
            return
    
    # Check -X sample point
    sample_pos_x_neg = wp.vec3(pos[0] - sample_offset, pos[1], pos[2])
    query_sample = wp.mesh_query_point(mesh, sample_pos_x_neg, max_dist)
    if query_sample.result:
        mesh_point_sample = wp.mesh_eval_position(mesh, query_sample.face, query_sample.u, query_sample.v)
        delta_sample = sample_pos_x_neg - mesh_point_sample
        dist_sample = wp.length(delta_sample)
        sample_clearance = wp.length(sample_pos_x_neg - pos) + min_clearance * 0.5
        if dist_sample < sample_clearance:
            valid[tid] = 0
            return
    
    # Check +Z sample point
    sample_pos_z_pos = wp.vec3(pos[0], pos[1], pos[2] + sample_offset)
    query_sample = wp.mesh_query_point(mesh, sample_pos_z_pos, max_dist)
    if query_sample.result:
        mesh_point_sample = wp.mesh_eval_position(mesh, query_sample.face, query_sample.u, query_sample.v)
        delta_sample = sample_pos_z_pos - mesh_point_sample
        dist_sample = wp.length(delta_sample)
        sample_clearance = wp.length(sample_pos_z_pos - pos) + min_clearance * 0.5
        if dist_sample < sample_clearance:
            valid[tid] = 0
            return
    
    # Check -Z sample point
    sample_pos_z_neg = wp.vec3(pos[0], pos[1], pos[2] - sample_offset)
    query_sample = wp.mesh_query_point(mesh, sample_pos_z_neg, max_dist)
    if query_sample.result:
        mesh_point_sample = wp.mesh_eval_position(mesh, query_sample.face, query_sample.u, query_sample.v)
        delta_sample = sample_pos_z_neg - mesh_point_sample
        dist_sample = wp.length(delta_sample)
        sample_clearance = wp.length(sample_pos_z_neg - pos) + min_clearance * 0.5
        if dist_sample < sample_clearance:
            valid[tid] = 0
            return
    
    # All checks passed
    valid[tid] = 1



@wp.kernel
def apply_cylindrical_periodic_boundaries(
    x: wp.array(dtype=wp.vec3),
    v: wp.array(dtype=wp.vec3),
    angle_min: float,  # Minimum angle in radians (e.g., 0)
    angle_max: float   # Maximum angle in radians (e.g., π/2 for quarter slice)
):
    """Apply cylindrical periodic boundaries for quarter slice (0° ↔ 90°)"""
    tid = wp.tid()
    pos = x[tid]
    vel = v[tid]
    
    # Convert to cylindrical coordinates
    r = wp.sqrt(pos[0] * pos[0] + pos[2] * pos[2])
    
    if r > 1e-6:  # Avoid division by zero at center
        angle = wp.atan2(pos[2], pos[0])
        
        # Normalize angle to [0, 2π] range
        if angle < 0.0:
            angle += 2.0 * wp.pi
        elif angle >= 2.0 * wp.pi:
            angle -= 2.0 * wp.pi
        
        # Quarter slice periodic wrapping: 0° ↔ 90°
        angular_span = angle_max - angle_min
        new_angle = angle
        wrapped = False
        
        # If angle is outside [angle_min, angle_max], wrap it
        if angle > angle_max:
            # Map [angle_max, 2π] → [angle_min, angle_max] cyclically
            excess = angle - angle_max
            cycles = wp.floor(excess / angular_span)
            new_angle = angle_min + (excess - cycles * angular_span)
            wrapped = True
        elif angle < angle_min:
            # Map [0, angle_min] → [angle_min, angle_max] cyclically  
            deficit = angle_min - angle
            cycles = wp.floor(deficit / angular_span)
            new_angle = angle_max - (deficit - cycles * angular_span)
            wrapped = True
        
        if wrapped:
            # Ensure wrapped angle is within bounds
            if new_angle < angle_min:
                new_angle = angle_min
            elif new_angle > angle_max:
                new_angle = angle_max
            
            # Update position with wrapped angle
            new_x = r * wp.cos(new_angle)
            new_z = r * wp.sin(new_angle)
            x[tid] = wp.vec3(new_x, pos[1], new_z)
            
            # Transform velocity: rotate by (new_angle - angle)
            angle_diff = new_angle - angle
            cos_diff = wp.cos(angle_diff)
            sin_diff = wp.sin(angle_diff)
            
            # Rotate velocity components
            new_v_x = vel[0] * cos_diff - vel[2] * sin_diff
            new_v_z = vel[0] * sin_diff + vel[2] * cos_diff
            
            v[tid] = wp.vec3(new_v_x, vel[1], new_v_z)



if __name__ == "__main__":
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--config_path", type=lambda x: None if x == "None" else str(x), default="ring_shear_config.json")
    parser.add_argument("--stage_path", type=lambda x: None if x == "None" else str(x), default="ring_shear.usd")
    parser.add_argument("--sim_duration", type=float, default=10.0)
    parser.add_argument("--use_rayleigh_timestep", action="store_true", help="Use Rayleigh-based critical time step")
    parser.add_argument("--no_render", action="store_true", help="Disable rendering and USD output")

    args = parser.parse_args()

    wp.init()
    device = wp.get_device(args.device or "cuda:0")
    wp.set_device(device)
    wp.synchronize()

    stage_path = args.stage_path if not args.no_render else None

    with wp.ScopedDevice(args.device):
        simulation = RingShearTest(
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

        energy_filename = f"ring_shear_energy_{os.path.basename(args.config_path).replace('.json', '')}.csv"
        if stage_path:
            energy_filename = stage_path.replace(".usd", "_energy.csv")
        simulation.save_energy_log(energy_filename)

        print("Ring shear test completed.")
