"""Base wrapper class for DEM simulations."""
import numpy as np
from abc import ABC, abstractmethod
from typing import Dict, Any, Tuple, Optional
import json
import os
import tempfile
import shutil
import warp as wp

from rl_calibration.utils.parameter_utils import convert_bulk_to_particle_density


def convert_to_json_serializable(obj):
    """Convert numpy types to native Python types for JSON serialization."""
    if isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, dict):
        return {key: convert_to_json_serializable(value) for key, value in obj.items()}
    elif isinstance(obj, list):
        return [convert_to_json_serializable(item) for item in obj]
    else:
        return obj


class BaseDEMWrapper(ABC):
    """Base class for wrapping DEM simulations for RL calibration.
    
    This class handles:
    - Parameter management and updates
    - Simulation execution
    - Result extraction
    """
    
    def __init__(self, 
                 base_config_path: str,
                 sim_duration: float,
                 use_rayleigh_timestep: bool = True,
                 render: bool = False,
                 device: str = "cuda:0",
                 particle_mean_radius: Optional[float] = None,
                 particle_std_radius: Optional[float] = None,
                 particle_density: Optional[float] = None,
                 bulk_density: Optional[float] = None,
                 timestep: Optional[float] = None):
        """Initialize the DEM wrapper.
        
        Args:
            base_config_path: Path to base configuration file
            sim_duration: Simulation duration in seconds
            use_rayleigh_timestep: Whether to use Rayleigh-based timestep
            render: Whether to enable rendering (disabled for training)
            device: Warp device to use
            particle_mean_radius: Optional override for particle mean radius.
            particle_std_radius: Optional override for particle std radius.
            particle_density: Optional override for particle density.
            bulk_density: Optional override for bulk density (will be converted to particle density).
            timestep: Optional override for simulation timestep (overrides config file).
        """
        self.base_config_path = base_config_path
        self.sim_duration = sim_duration
        self.use_rayleigh_timestep = use_rayleigh_timestep
        self.render = render
        self.device = device
        self.particle_mean_radius = particle_mean_radius
        self.particle_std_radius = particle_std_radius
        self.particle_density = particle_density
        self.timestep = timestep
        
        # Load base configuration
        with open(base_config_path, 'r') as f:
            self.base_config = json.load(f)
        
        # Set bulk_density: use parameter if provided, otherwise read from config
        if bulk_density is not None:
            self.bulk_density = bulk_density
        else:
            self.bulk_density = self.base_config.get("material", {}).get("bulk_density", None)
        
        # Create temporary directory for simulation outputs
        self.temp_dir = tempfile.mkdtemp(prefix="dem_rl_")
        
        # Initialize Warp
        wp.init()
        self.device = wp.get_device(device)
        wp.set_device(self.device)
        
        # Current parameters (will be updated by RL agent)
        self.current_parameters = self._extract_default_parameters()
    
    def _extract_default_parameters(self) -> Dict[str, float]:
        """Extract default material parameters from base config."""
        params = {}
        
        # Material parameters
        material = self.base_config.get("material", {})
        params["youngs_modulus"] = material.get("youngs_modulus", 5e7)
        params["poisson_ratio"] = material.get("poisson_ratio", 0.3)
        params["restitution"] = material.get("restitution", 0.3)
        params["rolling_resistance"] = material.get("rolling_resistance_coefficient", 0.3)
        params["tangential_stiffness_ratio"] = material.get("tangential_stiffness_ratio", 0.7)
        
        # Contact parameters
        contact = self.base_config.get("contact", {})
        params["boundary_friction_static"] = contact.get("boundary_friction_static", 0.6)
        params["boundary_friction_dynamic"] = contact.get("boundary_friction_dynamic", 0.5)
        params["particle_friction_static"] = contact.get("particle_friction_static", 0.6)
        params["particle_friction_dynamic"] = contact.get("particle_friction_dynamic", 0.5)
        
        return params
    
    def update_parameters(self, new_params: Dict[str, float]) -> None:
        """Update simulation parameters.
        
        Args:
            new_params: Dictionary of parameter updates
        """
        self.current_parameters.update(new_params)
    
    def create_config_file(self) -> str:
        """Create a temporary config file with current parameters.
        
        Returns:
            Path to the temporary config file
        """
        # Copy base config
        config = json.loads(json.dumps(self.base_config))
        
        # Update with current parameters
        config["material"]["youngs_modulus"] = self.current_parameters["youngs_modulus"]
        config["material"]["poisson_ratio"] = self.current_parameters["poisson_ratio"]
        config["material"]["restitution"] = self.current_parameters["restitution"]
        config["material"]["rolling_resistance_coefficient"] = self.current_parameters["rolling_resistance"]
        config["material"]["tangential_stiffness_ratio"] = self.current_parameters["tangential_stiffness_ratio"]
        
        config["contact"]["boundary_friction_static"] = self.current_parameters["boundary_friction_static"]
        config["contact"]["boundary_friction_dynamic"] = self.current_parameters["boundary_friction_dynamic"]
        config["contact"]["particle_friction_static"] = self.current_parameters["particle_friction_static"]
        config["contact"]["particle_friction_dynamic"] = self.current_parameters["particle_friction_dynamic"]
        
        # Update particle radius if provided as an override
        if self.particle_mean_radius is not None:
            config["particle"]["mean_radius"] = self.particle_mean_radius
        if self.particle_std_radius is not None:
            config["particle"]["std_radius"] = self.particle_std_radius
        if self.particle_density is not None:
            config["material"]["density"] = self.particle_density
        elif self.bulk_density is not None:
            # Convert bulk density to particle density and use it
            packing_fraction = config.get("fill", {}).get("fraction", 0.64)
            config["material"]["density"] = convert_bulk_to_particle_density(self.bulk_density, packing_fraction)
            
        # Update timestep if provided as an override
        if self.timestep is not None:
            config["simulation"]["timestep"] = self.timestep
            
        # Save to temporary file
        fd, temp_path = tempfile.mkstemp(suffix='.json')
        with os.fdopen(fd, 'w') as f:
            # Convert numpy types to JSON-serializable types
            serializable_config = convert_to_json_serializable(config)
            json.dump(serializable_config, f, indent=2)
        
        return temp_path
    
    @abstractmethod
    def run_simulation(self) -> Dict[str, Any]:
        """Run the DEM simulation and return results.
        
        Returns:
            Dictionary containing simulation results
        """
        pass
    
    @abstractmethod
    def extract_angle_of_repose(self, simulation_result: Any) -> float:
        """Extract angle of repose from simulation results.
        
        Args:
            simulation_result: Result from simulation
            
        Returns:
            Angle of repose in degrees
        """
        pass
    
    def cleanup(self):
        """Clean up temporary files."""
        if hasattr(self, 'temp_dir') and os.path.exists(self.temp_dir):
            shutil.rmtree(self.temp_dir)
    
    def __del__(self):
        """Destructor to ensure cleanup."""
        self.cleanup() 