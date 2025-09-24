"""Multi-objective environment for calibrating both static and dynamic angle of repose."""
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from typing import Dict, Any, Optional

from rl_calibration.wrappers import StaticAngleWrapper, DynamicAngleWrapper
from rl_calibration.utils import ParameterManager, calculate_multi_objective_reward


class MultiAngleEnv(gym.Env):
    """Gym environment for multi-objective DEM calibration."""

    def __init__(self,
                 static_config_path: str,
                 dynamic_config_path: str,
                 target_static_angle: float,
                 target_dynamic_angle: float,
                 sim_duration_static: float = 6.0,
                 sim_duration_dynamic: float = 10.0,
                 parameter_bounds_path: str = "configs/parameter_bounds.yaml",
                 action_type: str = "direct",
                 step_size: float = 0.01,
                 device: str = "cuda:0",
                 particle_mean_radius: Optional[float] = None,
                 particle_std_radius: Optional[float] = None,
                 particle_density: Optional[float] = None,
                 bulk_density: Optional[float] = None,
                 use_rayleigh_timestep: bool = False,
                 timestep: Optional[float] = None):
        super().__init__()

        self.param_manager = ParameterManager(parameter_bounds_path)
        self.static_wrapper = StaticAngleWrapper(static_config_path, sim_duration_static, 
                                                 use_rayleigh_timestep=use_rayleigh_timestep, 
                                                 device=device,
                                                 particle_mean_radius=particle_mean_radius,
                                                 particle_std_radius=particle_std_radius,
                                                 particle_density=particle_density,
                                                 bulk_density=bulk_density,
                                                 timestep=timestep)
        self.dynamic_wrapper = DynamicAngleWrapper(dynamic_config_path, sim_duration_dynamic, 
                                                   use_rayleigh_timestep=use_rayleigh_timestep,
                                                   device=device,
                                                   particle_mean_radius=particle_mean_radius,
                                                   particle_std_radius=particle_std_radius,
                                                   particle_density=particle_density,
                                                   bulk_density=bulk_density,
                                                   timestep=timestep)
        
        self.target_static = target_static_angle
        self.target_dynamic = target_dynamic_angle
        self.action_type = action_type
        self.step_size = step_size
        self.bulk_density = bulk_density if bulk_density is not None else 1600.0  # Default bulk density
        self.particle_mean_radius = particle_mean_radius if particle_mean_radius is not None else 0.0045  # Default mean radius
        self.particle_std_radius = particle_std_radius if particle_std_radius is not None else 0.0002  # Default std radius
        
        self.action_space = self.param_manager.get_action_space(action_type)
        # Obs: [current_static_angle, current_dynamic_angle, bulk_density, particle_mean_radius, particle_std_radius]
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(5,), dtype=np.float32)

    def step(self, action):
        params = self.param_manager.get_params_from_action(action, self.action_type, self.step_size)
        self.static_wrapper.update_parameters(params)
        self.dynamic_wrapper.update_parameters(params)

        static_results = self.static_wrapper.run_simulation()
        dynamic_results = self.dynamic_wrapper.run_simulation()
        
        static_angle = static_results["angle_of_repose"]
        dynamic_angle = dynamic_results["angle_of_repose"]

        reward, reward_info = calculate_multi_objective_reward(
            static_angle, dynamic_angle, self.target_static, self.target_dynamic
        )
        
        obs = np.array([static_angle, dynamic_angle, self.bulk_density, self.particle_mean_radius, self.particle_std_radius], dtype=np.float32)
        done = True
        info = {
            **reward_info, 
            "current_params": self.param_manager.current_params,
            "static_angle": static_angle,  # Add measured angles to info
            "dynamic_angle": dynamic_angle
        }
        
        return obs, reward, done, False, info

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.param_manager.reset_parameters()
        obs = np.array([0.0, 0.0, self.bulk_density, self.particle_mean_radius, self.particle_std_radius], dtype=np.float32) # Initial observation
        info = {"current_params": self.param_manager.current_params}
        return obs, info

    def close(self):
        self.static_wrapper.cleanup()
        self.dynamic_wrapper.cleanup() 