"""Wrapper for static angle of repose DEM simulation."""
import numpy as np
import os
import sys
from typing import Dict, Any, Optional
import warp as wp

from rl_calibration.wrappers.base_dem_wrapper import BaseDEMWrapper
from simulations.angle_of_repose.static_aor import StaticAngleOfRepose


class StaticAngleWrapper(BaseDEMWrapper):
    """Wrapper for static angle of repose simulation."""
    
    def __init__(self, 
                 base_config_path: str = "config.json",
                 sim_duration: float = 6.0,
                 use_rayleigh_timestep: bool = True,
                 render: bool = False,
                 device: str = "cuda:0",
                 particle_mean_radius: Optional[float] = None,
                 particle_std_radius: Optional[float] = None,
                 particle_density: Optional[float] = None,
                 bulk_density: Optional[float] = None,
                 timestep: Optional[float] = None):
        """Initialize static angle wrapper.
        
        Args:
            base_config_path: Path to base configuration file
            sim_duration: Simulation duration in seconds
            use_rayleigh_timestep: Whether to use Rayleigh-based timestep
            render: Whether to enable rendering
            device: Warp device to use
            particle_mean_radius: Optional override for particle mean radius.
            particle_std_radius: Optional override for particle std radius.
            particle_density: Optional override for particle density.
            bulk_density: Optional override for bulk density (will be converted to particle density).
            timestep: Optional override for simulation timestep (overrides config file).
        """
        super().__init__(base_config_path, sim_duration, use_rayleigh_timestep, render, device,
                         particle_mean_radius=particle_mean_radius, particle_std_radius=particle_std_radius,
                         particle_density=particle_density, bulk_density=bulk_density, timestep=timestep)
        
    def run_simulation(self) -> Dict[str, Any]:
        """Run the static angle of repose simulation.
        
        Returns:
            Dictionary containing:
            - angle_of_repose: Measured angle in degrees
            - particle_positions: Final particle positions
            - simulation_time: Total simulation time
        """
        # Create config file with current parameters
        config_path = self.create_config_file()
        
        # Set up stage path if rendering
        stage_path = None
        if self.render:
            stage_path = os.path.join(self.temp_dir, "static_aor.usd")
        
        # Create and run simulation
        with wp.ScopedDevice(self.device):
            simulation = StaticAngleOfRepose(
                config_path=config_path,
                stage_path=stage_path,
                use_rayleigh_timestep=self.use_rayleigh_timestep
            )
            
            # Run simulation
            while simulation.sim_time < self.sim_duration:
                simulation.simulate()
                if self.render:
                    simulation.render()
            
            # Extract results
            results = {
                "particle_positions": simulation.x.numpy() if len(simulation.x) > 0 else np.array([]),
                "particle_radii": simulation.particle_radii.numpy() if len(simulation.particle_radii) > 0 else np.array([]),
                "simulation_time": simulation.sim_time,
                "num_particles": len(simulation.x)
            }
            
            # Save renderer if enabled
            if self.render and simulation.renderer:
                simulation.renderer.save()
        
        # Calculate angle of repose
        results["angle_of_repose"] = self.extract_angle_of_repose(results)
        
        return results
    
    def extract_angle_of_repose(self, simulation_result: Dict[str, Any]) -> float:
        """Extract angle of repose from particle positions.
        
        This method analyzes the final particle configuration to determine
        the angle of repose by fitting lines to the heap surface.
        
        Args:
            simulation_result: Dictionary containing particle positions and radii
            
        Returns:
            Angle of repose in degrees
        """
        positions = simulation_result.get("particle_positions", np.array([]))
        radii = simulation_result.get("particle_radii", np.array([]))
        
        if len(positions) == 0:
            return 0.0
        
        # Filter particles that are part of the heap (above ground level)
        # Account for particle radius when determining ground contact
        ground_threshold = np.mean(radii) * 2.0  # Particles within 2 radii of ground
        heap_mask = positions[:, 1] > ground_threshold
        heap_positions = positions[heap_mask]
        heap_radii = radii[heap_mask]
        
        if len(heap_positions) < 10:  # Need enough particles for meaningful measurement
            return 0.0
        
        # Find surface points using top surface detection
        surface_points = []
        x_bins = np.linspace(heap_positions[:, 0].min(), heap_positions[:, 0].max(), 50)
        
        for i in range(len(x_bins) - 1):
            x_mask = (heap_positions[:, 0] >= x_bins[i]) & (heap_positions[:, 0] < x_bins[i + 1])
            if np.any(x_mask):
                bin_positions = heap_positions[x_mask]
                max_y_idx = np.argmax(bin_positions[:, 1])
                surface_points.append(bin_positions[max_y_idx])
        
        if len(surface_points) < 5:
            return 0.0
        
        surface_points = np.array(surface_points)
        
        # Find center of mass to determine left and right sides
        center_x = np.mean(heap_positions[:, 0])
        
        # Split into left and right sides
        left_points = surface_points[surface_points[:, 0] < center_x]
        right_points = surface_points[surface_points[:, 0] > center_x]
        
        angles = []
        
        # Fit line to left side (should have negative slope)
        if len(left_points) >= 3:
            try:
                slope_left, _ = np.polyfit(left_points[:, 0], left_points[:, 1], 1)
                angle_left = np.degrees(np.arctan(abs(slope_left)))
                angles.append(angle_left)
            except:
                pass
        
        # Fit line to right side (should have negative slope when viewed from right)
        if len(right_points) >= 3:
            try:
                slope_right, _ = np.polyfit(right_points[:, 0], right_points[:, 1], 1)
                angle_right = np.degrees(np.arctan(abs(slope_right)))
                angles.append(angle_right)
            except:
                pass
        
        if len(angles) == 0:
            return 0.0
        
        return np.mean(angles) 