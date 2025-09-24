"""Gym environment for static angle of repose calibration."""
import gymnasium as gym
import numpy as np
from typing import Dict, Any, Optional, Tuple
import os
import sys

from rl_calibration.wrappers.static_wrapper import StaticAngleWrapper
from rl_calibration.utils.parameter_utils import ParameterManager
from rl_calibration.utils.reward_functions import calculate_single_objective_reward


class StaticAngleEnv(gym.Env):
    """Gym environment for calibrating static angle of repose."""
    
    def __init__(self, 
                 config_path: str = "config.json",
                 target_angle: float = 35.0,
                 sim_duration: float = 6.0,
                 use_rayleigh_timestep: bool = True,
                 render_mode: Optional[str] = None,
                 parameter_bounds_path: Optional[str] = None,
                 device: str = "cuda:0",
                 action_type: str = "discrete",
                 step_size: float = 0.05):
        """Initialize the static angle environment.
        
        Args:
            config_path: Path to base DEM configuration
            target_angle: Target angle of repose in degrees
            sim_duration: Simulation duration in seconds
            use_rayleigh_timestep: Whether to use Rayleigh timestep
            render_mode: Render mode ('human' or None)
            parameter_bounds_path: Path to parameter bounds file
            device: Warp device to use
            action_type: 'discrete' or 'continuous'
            step_size: Step size for discrete actions
        """
        super().__init__()
        
        self.target_angle = target_angle
        self.render_mode = render_mode
        self.action_type = action_type
        self.step_size = step_size
        
        # Initialize parameter manager
        self.param_manager = ParameterManager(parameter_bounds_path)
        
        # Initialize simulation wrapper
        self.sim_wrapper = StaticAngleWrapper(
            base_config_path=config_path,
            sim_duration=sim_duration,
            use_rayleigh_timestep=use_rayleigh_timestep,
            render=(render_mode == "human"),
            device=device
        )
        
        # Define observation space (normalized parameters)
        self.observation_space = gym.spaces.Box(
            low=0.0, high=1.0, 
            shape=(self.param_manager.num_parameters,),
            dtype=np.float32
        )
        
        # Define action space
        if action_type == "discrete":
            self.action_space = gym.spaces.Discrete(self.param_manager.get_action_space_size())
        else:
            self.action_space = gym.spaces.Box(
                low=-1.0, high=1.0,
                shape=(self.param_manager.num_parameters,),
                dtype=np.float32
            )
        
        # State tracking
        self.current_params = None
        self.episode_steps = 0
        self.max_episode_steps = 50
        self.episode_rewards = []
        
    def reset(self, *, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Reset the environment.
        
        Args:
            seed: Random seed
            options: Additional options (can include 'initial_params')
            
        Returns:
            Tuple of (observation, info)
        """
        super().reset(seed=seed)
        
        # Reset episode tracking
        self.episode_steps = 0
        self.episode_rewards = []
        
        # Initialize parameters
        if options and "initial_params" in options:
            self.current_params = options["initial_params"]
        else:
            # Sample random initial parameters
            self.current_params = self.param_manager.sample_random_parameters()
        
        # Update simulation wrapper
        self.sim_wrapper.update_parameters(self.current_params)
        
        # Get observation
        obs = self.param_manager.normalize_parameters(self.current_params)
        
        info = {
            "current_params": self.current_params.copy(),
            "target_angle": self.target_angle
        }
        
        return obs.astype(np.float32), info
    
    def step(self, action: Any) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """Execute one environment step.
        
        Args:
            action: Action to take
            
        Returns:
            Tuple of (observation, reward, terminated, truncated, info)
        """
        # Apply action to update parameters
        if self.action_type == "discrete":
            new_params = self.param_manager.apply_action(
                self.current_params, action, self.step_size
            )
        else:
            new_params = self.param_manager.apply_continuous_action(
                self.current_params, action
            )
        
        self.current_params = new_params
        self.sim_wrapper.update_parameters(new_params)
        
        # Run simulation
        try:
            sim_results = self.sim_wrapper.run_simulation()
            measured_angle = sim_results["angle_of_repose"]
            simulation_successful = True
        except Exception as e:
            print(f"Simulation failed: {e}")
            measured_angle = 0.0
            simulation_successful = False
        
        # Calculate reward
        if simulation_successful:
            reward = calculate_single_objective_reward(
                measured_angle, self.target_angle,
                tolerance=1.0, success_bonus=10.0
            )
        else:
            reward = -100.0  # Large penalty for failed simulation
        
        self.episode_rewards.append(reward)
        self.episode_steps += 1
        
        # Check termination conditions
        terminated = abs(measured_angle - self.target_angle) < 0.5  # Success condition
        truncated = self.episode_steps >= self.max_episode_steps
        
        # Prepare observation
        obs = self.param_manager.normalize_parameters(self.current_params)
        
        # Prepare info
        info = {
            "measured_angle": measured_angle,
            "target_angle": self.target_angle,
            "error": abs(measured_angle - self.target_angle),
            "current_params": self.current_params.copy(),
            "episode_steps": self.episode_steps,
            "simulation_successful": simulation_successful
        }
        
        if self.action_type == "discrete":
            info["action_meaning"] = self.param_manager.get_action_meanings()[action]
        
        return obs.astype(np.float32), float(reward), terminated, truncated, info
    
    def render(self):
        """Render the environment."""
        if self.render_mode == "human":
            # Rendering is handled by the simulation wrapper
            pass
    
    def close(self):
        """Clean up resources."""
        if hasattr(self.sim_wrapper, 'cleanup'):
            self.sim_wrapper.cleanup()
    
    def get_episode_summary(self) -> Dict[str, Any]:
        """Get summary statistics for the current episode.
        
        Returns:
            Dictionary with episode statistics
        """
        if len(self.episode_rewards) == 0:
            return {}
        
        return {
            "episode_length": self.episode_steps,
            "total_reward": sum(self.episode_rewards),
            "mean_reward": np.mean(self.episode_rewards),
            "min_reward": min(self.episode_rewards),
            "max_reward": max(self.episode_rewards),
            "final_params": self.current_params.copy() if self.current_params else {}
        } 