"""Wrapper for dynamic angle of repose DEM simulation."""
import numpy as np
import os
import sys
from typing import Dict, Any, Optional
import warp as wp

from rl_calibration.wrappers.base_dem_wrapper import BaseDEMWrapper
from simulations.angle_of_repose.dynamic_aor import DynamicAngleOfRepose


class DynamicAngleWrapper(BaseDEMWrapper):
    """Wrapper for dynamic angle of repose simulation in a rotating drum."""

    def __init__(self,
                 base_config_path: str = "dynamic_config.json",
                 sim_duration: float = 10.0,
                 use_rayleigh_timestep: bool = True,
                 render: bool = False,
                 device: str = "cuda:0",
                 particle_mean_radius: Optional[float] = None,
                 particle_std_radius: Optional[float] = None,
                 particle_density: Optional[float] = None,
                 bulk_density: Optional[float] = None,
                 timestep: Optional[float] = None):
        """Initialize dynamic angle wrapper.

        Args:
            base_config_path: Path to base configuration file for the dynamic simulation.
            sim_duration: Simulation duration in seconds.
            use_rayleigh_timestep: Whether to use Rayleigh-based timestep.
            render: Whether to enable rendering.
            device: Warp device to use.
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
        """Run the dynamic angle of repose simulation.

        Returns:
            Dictionary containing simulation results.
        """
        config_path = self.create_config_file()
        stage_path = os.path.join(self.temp_dir, "dynamic_aor.usd") if self.render else None

        with wp.ScopedDevice(self.device):
            simulation = DynamicAngleOfRepose(
                config_path=config_path,
                stage_path=stage_path,
                use_rayleigh_timestep=self.use_rayleigh_timestep
            )

            # Run simulation until a stable angle is reached or duration ends
            while simulation.sim_time < self.sim_duration:
                simulation.simulate()
                if self.render:
                    simulation.render()

            # Extract final results
            results = {
                "particle_positions": simulation.x.numpy() if len(simulation.x) > 0 else np.array([]),
                "simulation_time": simulation.sim_time,
                "num_particles": len(simulation.x)
            }

            if self.render and simulation.renderer:
                simulation.renderer.save()

        results["angle_of_repose"] = self.extract_angle_of_repose(results)
        return results

    def extract_angle_of_repose(self, simulation_result: Dict[str, Any]) -> float:
        """Extract the dynamic angle of repose from the final particle positions.

        This method fits a line to the surface of the particles in the drum
        to determine the angle of the free surface.

        Args:
            simulation_result: Dictionary with final particle positions.

        Returns:
            The dynamic angle of repose in degrees.
        """
        positions = simulation_result.get("particle_positions", np.array([]))

        if len(positions) < 20:  # Need sufficient particles
            return 0.0

        # Filter particles within drum bounds (simple approximation)
        # Assume drum is centered around y=0.0425 with radius ~0.0425
        drum_center_y = 0.0425
        drum_radius = 0.04
        
        # Keep particles within drum
        distances_from_center = np.sqrt((positions[:, 0])**2 + (positions[:, 1] - drum_center_y)**2)
        in_drum = distances_from_center <= drum_radius
        drum_positions = positions[in_drum]
        
        if len(drum_positions) < 20:
            return 0.0
        
        # Find surface particles - those at the top of each x-slice
        x_min, x_max = drum_positions[:, 0].min(), drum_positions[:, 0].max()
        n_slices = 20
        slice_width = (x_max - x_min) / n_slices
        
        surface_points = []
        for i in range(n_slices):
            x_start = x_min + i * slice_width
            x_end = x_start + slice_width
            
            slice_mask = (drum_positions[:, 0] >= x_start) & (drum_positions[:, 0] < x_end)
            if np.any(slice_mask):
                slice_positions = drum_positions[slice_mask]
                # Find highest particle in this slice
                max_y_idx = np.argmax(slice_positions[:, 1])
                surface_points.append(slice_positions[max_y_idx])
        
        if len(surface_points) < 3:
            return 0.0
        
        surface_points = np.array(surface_points)
        
        # Fit line to surface points
        try:
            slope, intercept = np.polyfit(surface_points[:, 0], surface_points[:, 1], 1)
            angle_rad = np.arctan(abs(slope))
            angle_deg = np.degrees(angle_rad)
            return float(np.clip(angle_deg, 0, 90))
        except:
            return 0.0 