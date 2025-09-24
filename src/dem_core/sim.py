import numpy as np
import warp as wp
from pxr import Usd, UsdGeom

class MeshImporter:
    """Class for importing and managing triangle meshes for simulations."""
    
    def __init__(self):
        self.mesh = None
        
    def load_mesh(self, filename, path, rot=None, scale=None):
        """Import a mesh from a USD file, following example_rigid_contact.py approach.
        
        Args:
            filename (str): Path to the USD file
            path (str): Path to the mesh primitive within the USD file
            rot (wp.quat, optional): Rotation to apply to the mesh
            scale (wp.vec3, optional): Scale to apply to the mesh
            
        Returns:
            wp.sim.Mesh: The loaded mesh
        """
        if not filename or not path:
            raise ValueError("Both filename and path must be provided")
            
        try:
            asset_stage = Usd.Stage.Open(filename)
            mesh_geom = UsdGeom.Mesh(asset_stage.GetPrimAtPath(path))

            points = np.array(mesh_geom.GetPointsAttr().Get())
            
            if rot is not None:
                # Convert quaternion to rotation matrix
                w, x, y, z = rot.w, rot.x, rot.y, rot.z
                rot_matrix = np.array([
                    [1-2*y*y-2*z*z, 2*x*y-2*w*z, 2*x*z+2*w*y],
                    [2*x*y+2*w*z, 1-2*x*x-2*z*z, 2*y*z-2*w*x],
                    [2*x*z-2*w*y, 2*y*z+2*w*x, 1-2*x*x-2*y*y]
                ])
                points = points @ rot_matrix.T

            if scale is not None:
                points = points * np.array([scale.x, scale.y, scale.z])

            points = wp.array(points, dtype=wp.vec3)
            indices = wp.array(np.array(mesh_geom.GetFaceVertexIndicesAttr().Get()).flatten(), dtype=wp.int32)

            self.mesh = wp.Mesh(points, indices)
            
            print(f"Successfully loaded mesh from {filename} at {path}")
            print(f"Mesh has {len(points)} vertices and {len(indices)//3} triangles")
            
            return self.mesh
            
        except Exception as e:
            print(f"Error loading mesh from {filename} at {path}: {e}")
            import traceback
            traceback.print_exc()
            raise

class ParticleInlet:
    def __init__(self, location, radius, mass_flow_rate_tph, start_time, end_time, 
                 density, mean_radius, std_radius, max_placement_attempts=20):
        self.location = wp.vec3(*location)
        self.radius = radius
        # Convert tonnes/hour to kg/s
        self.mass_rate = mass_flow_rate_tph * 1000.0 / 3600.0
        self.start_time = start_time
        self.end_time = end_time
        self.density = density
        self.mean_radius = mean_radius
        self.std_radius = std_radius
        self.accumulated_mass = 0.0
        self.max_placement_attempts = max_placement_attempts
        
        self.cell_size = mean_radius * 3.0
        self.grid = {}

    def _get_grid_coords(self, pos):
        """Get grid coordinates for a position."""
        x = int((pos[0] - self.location[0] + self.radius) / self.cell_size)
        z = int((pos[2] - self.location[2] + self.radius) / self.cell_size)
        return (x, z)
    
    def _is_in_bounds(self, pos):
        """Check if position is within injection radius."""
        dx = pos[0] - self.location[0]
        dz = pos[2] - self.location[2]
        return dx*dx + dz*dz <= self.radius*self.radius
    
    def _check_neighbor_collision(self, pos, radius, positions, radii, grid):
        """Check collision with particles in neighboring grid cells."""
        cell = self._get_grid_coords(pos)
        
        # Check 3x3 neighborhood for grid-based collision detection
        for di in range(-1, 2):
            for dj in range(-1, 2):
                neighbor_cell = (cell[0] + di, cell[1] + dj)
                if neighbor_cell in grid:
                    # Check all particles in this cell
                    for idx in grid[neighbor_cell]:
                        if idx < len(positions):
                            dx = pos[0] - positions[idx][0]
                            dy = pos[1] - positions[idx][1]
                            dz = pos[2] - positions[idx][2]
                            dist_sq = dx*dx + dy*dy + dz*dz
                            min_dist = 1.05 * (radius + radii[idx]) + 0.001
                        if dist_sq < min_dist * min_dist:
                            return True
        
        return False
    
    def _find_empty_regions(self, grid, all_positions):
        """Find empty regions in the injection area for better uniform coverage."""
        coarse_cell_size = self.cell_size * 4
        coverage = {}
        
        # Mark cells with particles
        for pos in all_positions:
            if self._is_in_bounds(pos):
                cx = int((pos[0] - self.location[0] + self.radius) / coarse_cell_size)
                cz = int((pos[2] - self.location[2] + self.radius) / coarse_cell_size)
                coverage[(cx, cz)] = coverage.get((cx, cz), 0) + 1
        
        # Find empty or low-density cells
        empty_cells = []
        grid_radius = int(2 * self.radius / coarse_cell_size) + 1
        center_grid = grid_radius // 2
        
        for cx in range(grid_radius):
            for cz in range(grid_radius):
                # Convert grid coords back to world coords (cell center)
                world_x = self.location[0] + (cx - center_grid) * coarse_cell_size
                world_z = self.location[2] + (cz - center_grid) * coarse_cell_size
                
                # Check if this cell center is within the circular injection area
                test_pos = [world_x, self.location[1], world_z]
                if self._is_in_bounds(test_pos):
                    particle_count = coverage.get((cx, cz), 0)
                    # Consider cells with fewer particles as candidates
                    if particle_count < 2:  # Threshold for "empty" cells
                        empty_cells.append((cx, cz, particle_count))
        
        # Sort by particle count (emptiest first)
        empty_cells.sort(key=lambda x: x[2])
        
        # Convert back to world positions
        seed_positions = []
        for cx, cz, _ in empty_cells[:10]:  # Take up to 10 emptiest regions
            world_x = self.location[0] + (cx - center_grid) * coarse_cell_size
            world_z = self.location[2] + (cz - center_grid) * coarse_cell_size
            world_x += np.random.uniform(-coarse_cell_size/3, coarse_cell_size/3)
            world_z += np.random.uniform(-coarse_cell_size/3, coarse_cell_size/3)
            seed_positions.append([world_x, self.location[1], world_z])
        
        return seed_positions

    def inject(self, sim_time, dt, existing_positions=None, existing_radii=None):
        """Inject particles using improved Poisson disk sampling for uniform distribution.
        
        This is an O(n) algorithm that efficiently generates well-distributed points
        without overlaps. Based on "Fast Poisson Disk Sampling in Arbitrary Dimensions"
        by Robert Bridson (SIGGRAPH 2007), with improvements for uniform circular coverage.
        
        Args:
            sim_time: Current simulation time
            dt: Time step
            existing_positions: Array of positions of existing particles
            existing_radii: Array of radii of existing particles
            
        Returns:
            np.ndarray: Array of positions for new particles
        """
        if sim_time < self.start_time or sim_time > self.end_time:
            return np.zeros((0, 3), dtype=np.float32)

        if existing_positions is None:
            existing_positions = np.zeros((0, 3), dtype=np.float32)
            existing_radii = np.zeros(0, dtype=np.float32)

        mass_in_dt = self.mass_rate * dt
        self.accumulated_mass += mass_in_dt

        # Estimate mass per particle
        r = self.mean_radius
        volume = (4.0/3.0) * np.pi * (r**3)
        mp = self.density * volume
        num_particles = int(self.accumulated_mass // mp)
        
        if num_particles == 0:
            return np.zeros((0, 3), dtype=np.float32)

        self.accumulated_mass -= mp * num_particles

        # Build spatial grid from existing particles
        grid = {}
        all_positions = list(existing_positions)
        all_radii = list(existing_radii)
        
        # Build grid with lists to handle multiple particles per cell
        for i, pos in enumerate(existing_positions):
            cell = self._get_grid_coords(pos)
            if cell not in grid:
                grid[cell] = []
            grid[cell].append(i)
        
        # Initialize active list with seed points
        active = []
        out = []
        
        if len(existing_positions) == 0 and num_particles > 0:
            hex_spacing = self.mean_radius * 4
            seeds_added = 0
            
            for ring in range(4):
                if ring == 0:
                    first_pos = [self.location[0], self.location[1], self.location[2]]
                    if self._is_in_bounds(first_pos):
                        active.append(len(all_positions))
                        all_positions.append(first_pos)
                        all_radii.append(np.random.uniform(self.mean_radius - self.std_radius, 
                                                         self.mean_radius + self.std_radius))
                        cell = self._get_grid_coords(first_pos)
                        if cell not in grid:
                            grid[cell] = []
                        grid[cell].append(len(all_positions) - 1)
                        out.append(first_pos)
                        num_particles -= 1
                        seeds_added += 1
                else:
                    num_points = 6 * ring
                    for i in range(num_points):
                        angle = 2 * np.pi * i / num_points
                        x = self.location[0] + ring * hex_spacing * np.cos(angle)
                        z = self.location[2] + ring * hex_spacing * np.sin(angle)
                        pos = [x, self.location[1], z]
                        
                        if self._is_in_bounds(pos) and num_particles > 0:
                            active.append(len(all_positions))
                            all_positions.append(pos)
                            all_radii.append(np.random.uniform(self.mean_radius - self.std_radius, 
                                                             self.mean_radius + self.std_radius))
                            cell = self._get_grid_coords(pos)
                            if cell not in grid:
                                grid[cell] = []
                            grid[cell].append(len(all_positions) - 1)
                            out.append(pos)
                            num_particles -= 1
                            seeds_added += 1
                
                if num_particles <= 0:
                    break
                    
        elif len(existing_positions) > 0:
            empty_region_seeds = self._find_empty_regions(grid, all_positions)
            for seed_pos in empty_region_seeds:
                if self._is_in_bounds(seed_pos) and not self._check_neighbor_collision(
                    seed_pos, self.mean_radius, all_positions, all_radii, grid):
                    active.append(len(all_positions))
                    all_positions.append(seed_pos)
                    new_radius = np.random.uniform(self.mean_radius - self.std_radius,
                                                 self.mean_radius + self.std_radius)
                    all_radii.append(new_radius)
                    cell = self._get_grid_coords(seed_pos)
                    if cell not in grid:
                        grid[cell] = []
                    grid[cell].append(len(all_positions) - 1)
                    out.append(seed_pos)
                    num_particles -= 1
                    
                    if num_particles <= 0:
                        break
            
            # Also use a stratified random sample of existing particles as seeds
            # This ensures we're not just growing from the edges
            if num_particles > 0 and len(existing_positions) > 0:
                sample_size = min(max(10, len(existing_positions) // 5), 50)
                sampled_indices = np.random.choice(len(existing_positions), 
                                                 size=min(sample_size, len(existing_positions)), 
                                                 replace=False)
                for i in sampled_indices:
                    active.append(i)
        
        placed = len(out)
        attempts_without_success = 0
        max_attempts_without_success = 100
        
        while len(active) > 0 and placed < num_particles and attempts_without_success < max_attempts_without_success:
            # Pick a random active point
            idx = np.random.randint(0, len(active))
            spawn_idx = active[idx]
            spawn_pos = all_positions[spawn_idx]
            spawn_radius = all_radii[spawn_idx]
            
            # Try k times to spawn a new point
            spawned = False
            for _ in range(self.max_placement_attempts):
                # Generate new radius
                new_radius = np.random.uniform(self.mean_radius - self.std_radius,
                                             self.mean_radius + self.std_radius)
                
                # Generate point in annulus [r, 2r] around spawn point
                # Use moderate safety margin to prevent DEM instabilities
                min_dist = 1.05 * (spawn_radius + new_radius) + 0.001
                max_dist = 2.2 * (spawn_radius + new_radius)
                
                # Random point in annulus
                angle = np.random.uniform(0, 2 * np.pi)
                dist = np.random.uniform(min_dist, max_dist)
                
                new_pos = [
                    spawn_pos[0] + dist * np.cos(angle),
                    self.location[1],
                    spawn_pos[2] + dist * np.sin(angle)
                ]
                
                # Check if in bounds and no collision
                if self._is_in_bounds(new_pos) and \
                   not self._check_neighbor_collision(new_pos, new_radius, all_positions, all_radii, grid):
                    # Add the new point
                    new_idx = len(all_positions)
                    all_positions.append(new_pos)
                    all_radii.append(new_radius)
                    # Add to grid with list structure
                    cell = self._get_grid_coords(new_pos)
                    if cell not in grid:
                        grid[cell] = []
                    grid[cell].append(new_idx)
                    active.append(new_idx)
                    out.append(new_pos)
                    placed += 1
                    spawned = True
                    attempts_without_success = 0
                    
                    if placed >= num_particles:
                        break
            
            # If couldn't spawn from this point, remove from active list
            if not spawned:
                active.pop(idx)
                attempts_without_success += 1
                
                # If we're stuck, try adding new seed points in empty regions
                if attempts_without_success > 20 and len(active) < 5:
                    empty_seeds = self._find_empty_regions(grid, all_positions)
                    for seed_pos in empty_seeds[:3]:
                        if self._is_in_bounds(seed_pos):
                            dummy_idx = len(all_positions)
                            all_positions.append(seed_pos)
                            all_radii.append(self.mean_radius)
                            active.append(dummy_idx)
                    attempts_without_success = 0
        
        # Clean up any dummy seed positions that weren't used
        # (Only keep the positions that were actually added as particles)
        actual_particle_count = len(out)
        
        if placed < num_particles:
            self.accumulated_mass += mp * (num_particles - placed)
        
        if len(out) > 0:
            efficiency = placed / num_particles * 100 if num_particles > 0 else 100
            print(f"Injected {len(out)} particles (target: {num_particles}, efficiency: {efficiency:.1f}%)")
        
        return np.array(out, dtype=np.float32)

class MeshController:
    """Class for controlling mesh movement in simulations."""
    
    def __init__(self, 
                 mesh,
                 start_time=0.0, 
                 end_time=float('inf'),
                 linear_velocity=None,
                 angular_velocity=None):
        """Initialize a mesh controller with movement parameters.
        
        Args:
            mesh (wp.Mesh): The mesh object to control
            start_time (float): Time when movement begins. Defaults to 0.0.
            end_time (float): Time when movement ends. Defaults to infinity.
            linear_velocity (wp.vec3): Linear velocity of the mesh. Defaults to zero.
            angular_velocity (wp.vec3): Angular velocity of the mesh. Defaults to zero.
        """
        self.mesh = mesh
        self.original_points = mesh.points.numpy().copy()
        
        # Initialize velocities
        self.linear_velocity = wp.vec3(0.0, 0.0, 0.0) if linear_velocity is None else linear_velocity
        self.angular_velocity = wp.vec3(0.0, 0.0, 0.0) if angular_velocity is None else angular_velocity
        
        # Initialize timing
        self.start_time = start_time
        self.end_time = end_time
        
        self.position = wp.vec3(0.0, 0.0, 0.0)
        self.rotation = wp.quat_identity()
        
        # Track the last update time
        self.last_update_time = None
        
        # Calculate center of the mesh
        points_np = self.original_points
        self.center = wp.vec3(
            np.mean(points_np[:, 0]), 
            np.mean(points_np[:, 1]), 
            np.mean(points_np[:, 2])
        )

    def update(self, sim_time, dt):
        """Update the mesh position and rotation based on current simulation time."""
        # Initialize last_update_time if this is the first update
        if self.last_update_time is None:
            self.last_update_time = sim_time
            return self.position, self.rotation, wp.vec3(0.0, 0.0, 0.0), wp.vec3(0.0, 0.0, 0.0)
        
        # Check if we're in the active movement period
        if sim_time < self.start_time or sim_time > self.end_time:
            return self.position, self.rotation, wp.vec3(0.0, 0.0, 0.0), wp.vec3(0.0, 0.0, 0.0)
        
        # Calculate actual update timestep (to account for variable dt or skipped frames)
        update_dt = min(dt, sim_time - self.last_update_time)
        self.last_update_time = sim_time
        
        # Update position
        movement = wp.vec3(
            self.linear_velocity.x * update_dt,
            self.linear_velocity.y * update_dt,
            self.linear_velocity.z * update_dt
        )
        
        self.position = wp.vec3(
            self.position.x + movement.x,
            self.position.y + movement.y,
            self.position.z + movement.z
        )
        
        # Calculate rotation if we have angular velocity
        if wp.length(self.angular_velocity) > 1e-6:
            angle = wp.length(self.angular_velocity) * update_dt
            axis = wp.normalize(self.angular_velocity)
            rotation_delta = wp.quat_from_axis_angle(axis, angle)
            
            # Manual quaternion multiplication
            # q1 * q2 = [w1*w2 - v1·v2, w1*v2 + w2*v1 + v1×v2]
            q1, q2 = rotation_delta, self.rotation
            w = q1.w * q2.w - (q1.x * q2.x + q1.y * q2.y + q1.z * q2.z)
            x = q1.w * q2.x + q2.w * q1.x + (q1.y * q2.z - q1.z * q2.y)
            y = q1.w * q2.y + q2.w * q1.y + (q1.z * q2.x - q1.x * q2.z)
            z = q1.w * q2.z + q2.w * q1.z + (q1.x * q2.y - q1.y * q2.x)
            
            self.rotation = wp.quat(x, y, z, w)
        
        # Get current mesh points
        points_np = self.mesh.points.numpy()
        
        # Apply movement to all points
        points_np += np.array([movement.x, movement.y, movement.z])
        
        # Apply rotation around the mesh center if needed
        if wp.length(self.angular_velocity) > 1e-6:
            # Convert center and points to numpy
            center_np = np.array([self.center.x, self.center.y, self.center.z])
            
            # Convert quaternion to rotation matrix
            w, x, y, z = rotation_delta.w, rotation_delta.x, rotation_delta.y, rotation_delta.z
            rot_matrix = np.array([
                [1-2*y*y-2*z*z, 2*x*y-2*w*z, 2*x*z+2*w*y],
                [2*x*y+2*w*z, 1-2*x*x-2*z*z, 2*y*z-2*w*x],
                [2*x*z-2*w*y, 2*y*z+2*w*x, 1-2*x*x-2*y*y]
            ])
            
            # Translate to origin, rotate, translate back
            points_centered = points_np - center_np
            points_rotated = np.dot(points_centered, rot_matrix.T)
            points_np = points_rotated + center_np
        
        # Update mesh points
        self.mesh.points = wp.array(points_np, dtype=wp.vec3)
        
        # Update center
        self.center = wp.vec3(
            np.mean(points_np[:, 0]), 
            np.mean(points_np[:, 1]), 
            np.mean(points_np[:, 2])
        )
        
        return self.position, self.rotation, self.linear_velocity, self.angular_velocity
    
    def reset(self):
        """Reset the mesh to its original points."""
        self.mesh.points = wp.array(self.original_points.copy(), dtype=wp.vec3)
        self.position = wp.vec3(0.0, 0.0, 0.0)
        self.rotation = wp.quat_identity()
        self.last_update_time = None
