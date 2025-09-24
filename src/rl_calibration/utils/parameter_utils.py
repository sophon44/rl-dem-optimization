"""Utilities for parameter handling in RL calibration."""
import numpy as np
from typing import Dict, List, Tuple, Union
import yaml
from gymnasium import spaces


def convert_bulk_to_particle_density(bulk_density: float, packing_fraction: float = 0.64) -> float:
    """Converts bulk density to particle density using a packing fraction.

    Args:
        bulk_density: The density of the bulk material (e.g., kg/m³).
        packing_fraction: The fraction of volume occupied by particles.
                          Default is 0.64, a typical value for random close packing of spheres.

    Returns:
        The calculated particle (true) density.
    """
    if packing_fraction <= 0 or packing_fraction > 1:
        raise ValueError("Packing fraction must be between 0 and 1.")
    return bulk_density / packing_fraction


class ParameterManager:
    """Manages material parameters for RL calibration."""
    
    def __init__(self, parameter_bounds_path: str = None):
        """Initialize parameter manager.
        
        Args:
            parameter_bounds_path: Path to YAML file containing parameter bounds
        """
        # Default parameter bounds
        self.default_bounds = {
            "youngs_modulus": (1e6, 1e8),
            "poisson_ratio": (0.1, 0.45),
            "restitution": (0.1, 0.9),
            "rolling_resistance": (0.0, 1.0),
            "tangential_stiffness_ratio": (0.1, 0.9),
            "boundary_friction_static": (0.1, 0.9),
            "boundary_friction_dynamic": (0.1, 0.9),
            "particle_friction_static": (0.1, 0.9),
            "particle_friction_dynamic": (0.1, 0.9)
        }
        
        # Load custom bounds if provided
        if parameter_bounds_path:
            with open(parameter_bounds_path, 'r') as f:
                custom_bounds = yaml.safe_load(f)
                # Convert list bounds to tuples and ensure float values
                processed_bounds = {}
                for k, v in custom_bounds.items():
                    if isinstance(v, list):
                        # Convert scientific notation strings and ensure float type
                        min_val = float(str(v[0]).replace('e', 'E'))
                        max_val = float(str(v[1]).replace('e', 'E'))
                        processed_bounds[k] = (min_val, max_val)
                    else:
                        processed_bounds[k] = v
                self.default_bounds.update(processed_bounds)
        
        # Ensure all bounds are tuples of floats
        self.bounds = {}
        for k, v in self.default_bounds.items():
            if isinstance(v, (list, tuple)):
                min_val = float(str(v[0]).replace('e', 'E'))
                max_val = float(str(v[1]).replace('e', 'E'))
                self.bounds[k] = (min_val, max_val)
            else:
                self.bounds[k] = v
                
        self.parameter_names = list(self.bounds.keys())
        self.num_parameters = len(self.parameter_names)
        
        # Validate bounds
        for name, (min_val, max_val) in self.bounds.items():
            if not isinstance(min_val, (int, float)) or not isinstance(max_val, (int, float)):
                raise ValueError(f"Invalid bounds for {name}: ({min_val}, {max_val}). Must be numeric values.")
            if min_val >= max_val:
                raise ValueError(f"Invalid bounds for {name}: min value {min_val} must be less than max value {max_val}")
    
    def normalize_parameters(self, params: Dict[str, float]) -> np.ndarray:
        """Normalize parameters to [0, 1] range.
        
        Args:
            params: Dictionary of parameter values
            
        Returns:
            Normalized parameter array
        """
        normalized = np.zeros(self.num_parameters)
        
        for i, name in enumerate(self.parameter_names):
            value = params.get(name, 0.0)
            min_val, max_val = self.bounds[name]
            normalized[i] = (value - min_val) / (max_val - min_val)
        
        return normalized
    
    def denormalize_parameters(self, normalized: np.ndarray) -> Dict[str, float]:
        """Denormalize parameters from [0, 1] range.
        
        Args:
            normalized: Normalized parameter array
            
        Returns:
            Dictionary of parameter values
        """
        params = {}
        
        for i, name in enumerate(self.parameter_names):
            min_val, max_val = self.bounds[name]
            params[name] = min_val + normalized[i] * (max_val - min_val)
        
        return params
    
    def apply_action(self, current_params: Dict[str, float], 
                     action: int, 
                     step_size: float = 0.05) -> Dict[str, float]:
        """Apply a discrete action to update parameters.
        
        Actions are encoded as:
        - 0 to num_parameters-1: Increase parameter i
        - num_parameters to 2*num_parameters-1: Decrease parameter i
        
        Args:
            current_params: Current parameter values
            action: Action index
            step_size: Step size as fraction of parameter range
            
        Returns:
            Updated parameter values
        """
        new_params = current_params.copy()
        
        if action < self.num_parameters:
            # Increase parameter
            param_idx = action
            param_name = self.parameter_names[param_idx]
            min_val, max_val = self.bounds[param_name]
            step = step_size * (max_val - min_val)
            new_params[param_name] = min(current_params[param_name] + step, max_val)
        else:
            # Decrease parameter
            param_idx = action - self.num_parameters
            param_name = self.parameter_names[param_idx]
            min_val, max_val = self.bounds[param_name]
            step = step_size * (max_val - min_val)
            new_params[param_name] = max(current_params[param_name] - step, min_val)
        
        return new_params
    
    def apply_continuous_action(self, current_params: Dict[str, float],
                               action: np.ndarray,
                               max_change: float = 0.1) -> Dict[str, float]:
        """Apply a continuous action to update parameters.
        
        Args:
            current_params: Current parameter values
            action: Continuous action array (values in [-1, 1])
            max_change: Maximum change as fraction of parameter range
            
        Returns:
            Updated parameter values
        """
        new_params = current_params.copy()
        
        for i, name in enumerate(self.parameter_names):
            if i < len(action):
                min_val, max_val = self.bounds[name]
                change = action[i] * max_change * (max_val - min_val)
                new_value = current_params[name] + change
                new_params[name] = np.clip(new_value, min_val, max_val)
        
        return new_params
    
    def sample_random_parameters(self) -> Dict[str, float]:
        """Sample random parameters within bounds.
        
        Returns:
            Dictionary of random parameter values
        """
        params = {}
        
        for name, bounds in self.bounds.items():
            min_val, max_val = bounds
            if name == "poisson_ratio":
                # Ensure Poisson's ratio is physically valid
                params[name] = float(np.random.uniform(0.1, 0.45))
            else:
                params[name] = float(np.random.uniform(min_val, max_val))
        
        return params
    
    def get_action_space_size(self) -> int:
        """Get the size of the discrete action space.
        
        Returns:
            Number of discrete actions (2 * num_parameters)
        """
        return 2 * self.num_parameters
    
    def get_action_space(self, action_type: str = "discrete"):
        """Get the Gym action space.

        Args:
            action_type: Type of action space ('discrete' or 'continuous')

        Returns:
            Gym action space object
        """
        if action_type == "discrete":
            return spaces.Discrete(self.get_action_space_size())
        elif action_type == "continuous":
            return spaces.Box(low=-1.0, high=1.0, shape=(self.num_parameters,), dtype=np.float32)
        else:
            raise ValueError(f"Unknown action type: {action_type}")

    def get_params_from_action(self, action: Union[int, np.ndarray],
                               action_type: str,
                               step_size: float = 0.05,
                               max_change: float = 0.1) -> Dict[str, float]:
        """Get updated parameters from an action.

        Args:
            action: Action from the RL agent
            action_type: Type of action space
            step_size: Step size for discrete actions
            max_change: Max change for continuous actions

        Returns:
            Updated parameter dictionary
        """
        if action_type == "discrete":
            self.current_params = self.apply_action(self.current_params, action, step_size)
        elif action_type == "continuous":
            self.current_params = self.apply_continuous_action(self.current_params, action, max_change)
        
        return self.current_params

    def reset_parameters(self):
        """Reset parameters to a random state."""
        self.current_params = self.sample_random_parameters()

    def get_action_meanings(self) -> List[str]:
        """Get human-readable descriptions of each action.
        
        Returns:
            List of action descriptions
        """
        meanings = []
        
        # Increase actions
        for name in self.parameter_names:
            meanings.append(f"Increase {name}")
        
        # Decrease actions
        for name in self.parameter_names:
            meanings.append(f"Decrease {name}")
        
        return meanings 