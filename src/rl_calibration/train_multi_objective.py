"""Example training script for multi-objective DEM calibration."""
import os
import argparse
import yaml
import numpy as np
import wandb
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.env_util import make_vec_env

from rl_calibration.envs.multi_angle_env import MultiAngleEnv


class WandbLoggingCallback(BaseCallback):
    """Enhanced callback for logging all training details to Weights & Biases."""
    
    def __init__(self, log_interval: int = 10, verbose: int = 0):
        super().__init__(verbose)
        self.log_interval = log_interval
        self.episode_count = 0
        self.step_count = 0
        self.best_reward = -np.inf
        self.best_params = None
        
    def _on_step(self) -> bool:
        self.step_count += 1
        
        # Log every step data
        if len(self.locals.get("infos", [])) > 0:
            info = self.locals.get("infos")[0]
            obs = self.locals.get("new_obs")[0] if self.locals.get("new_obs") is not None else None
            actions = self.locals.get("actions")[0] if self.locals.get("actions") is not None else None
            rewards = self.locals.get("rewards")[0] if self.locals.get("rewards") is not None else None
            
            # Prepare step data
            step_data = {"step": self.step_count}
            
            # Log angles: prioritize info over observations
            if info and "static_angle" in info and "dynamic_angle" in info:
                # Use actual measured angles from simulation
                step_data.update({
                    "angles/static_measured": info["static_angle"],
                    "angles/dynamic_measured": info["dynamic_angle"]
                })
                print(f"WANDB: Logging measured angles - Static: {info['static_angle']:.2f}°, Dynamic: {info['dynamic_angle']:.2f}°")
            elif obs is not None and len(obs) >= 5:
                # Fallback to observation angles (less reliable)
                step_data.update({
                    "angles/static_obs": obs[0],
                    "angles/dynamic_obs": obs[1]
                })
                print(f"WANDB: Logging obs angles - Static: {obs[0]:.2f}°, Dynamic: {obs[1]:.2f}°")
            
            # Log context (always from observations as these are constant)
            if obs is not None and len(obs) >= 5:
                step_data.update({
                    "context/bulk_density": obs[2],
                    "context/particle_mean_radius": obs[3],
                    "context/particle_std_radius": obs[4]
                })
            
            # Log actions (DEM parameters being optimized)
            if actions is not None:
                if hasattr(actions, '__iter__'):
                    for i, action in enumerate(actions):
                        step_data[f"action/param_{i}"] = action
                else:
                    step_data["action/value"] = actions
            
            # Log reward breakdown
            if rewards is not None:
                step_data["reward/total"] = rewards
                
            # Log detailed reward components if available
            for key, value in info.items():
                if isinstance(value, (int, float)):
                    step_data[f"info/{key}"] = value
                elif key == "current_params" and isinstance(value, dict):
                    for param_name, param_value in value.items():
                        step_data[f"params/{param_name}"] = param_value
            
            # Check if episode ended
            if self.locals.get("dones")[0]:
                self.episode_count += 1
                step_data["episode"] = self.episode_count
                
                # Track best parameters
                if rewards is not None and rewards > self.best_reward:
                    self.best_reward = rewards
                    self.best_params = info.get("current_params", {}).copy()
                    step_data["best_reward"] = self.best_reward
                
                # Episode summary logging
                if self.episode_count % self.log_interval == 0:
                    print(f"\nEpisode {self.episode_count} - Step {self.step_count}")
                    if "static_reward" in info and "dynamic_reward" in info:
                        print(f"Static: {obs[0]:.1f}° (reward: {info.get('static_reward', 0):.2f})")
                        print(f"Dynamic: {obs[1]:.1f}° (reward: {info.get('dynamic_reward', 0):.2f})")
                        print(f"Total reward: {rewards:.2f}")
                        print(f"Best reward so far: {self.best_reward:.2f}")
            
            # Log to wandb
            wandb.log(step_data)
        
        return True


def train_multi_objective(config_path: str = "configs/rl_config.yaml"):
    """Train RL agent for multi-objective DEM calibration."""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    config_path = os.path.abspath(config_path)
    
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    env_config = config["environment"]
    train_config = config["training"]
    action_config = config["action"]
    log_config = config["logging"]

    print("=== Multi-Objective DEM Calibration Training ===")
    print(f"Algorithm: {train_config['algorithm']}")
    print(f"Targets: Static={env_config['static_angle_target']}°, Dynamic={env_config['dynamic_angle_target']}°")
    
    # Initialize Weights & Biases
    wandb.init(
        project="dem-calibration-multi-objective",
        config=config,
        name=f"multi_obj_target_{env_config['static_angle_target']}_{env_config['dynamic_angle_target']}",
        tags=["multi-objective", "dem", "calibration"]
    )
    
    env_kwargs = {
        "static_config_path": os.path.abspath("configs/static_aor_config.json"),
        "dynamic_config_path": os.path.abspath("configs/dynamic_aor_config.json"),
        "target_static_angle": env_config["static_angle_target"],
        "target_dynamic_angle": env_config["dynamic_angle_target"],
        "sim_duration_static": env_config["sim_duration_static"],
        "sim_duration_dynamic": env_config.get("sim_duration_dynamic", 10.0),
        "parameter_bounds_path": os.path.abspath("src/rl_calibration/configs/parameter_bounds.yaml"),
        "action_type": action_config["type"],
        "step_size": action_config["step_size"],
        "device": env_config["device"],
        "particle_mean_radius": env_config.get("particle_mean_radius"),
        "particle_std_radius": env_config.get("particle_std_radius"),
        "particle_density": env_config.get("particle_density"),
        "bulk_density": env_config.get("bulk_density"),
        "use_rayleigh_timestep": env_config.get("use_rayleigh_timestep", False),
        "timestep": env_config.get("timestep")
    }
    
    env = make_vec_env(MultiAngleEnv, n_envs=train_config["n_envs"], seed=train_config["seed"], env_kwargs=env_kwargs)

    model = PPO("MlpPolicy", env, verbose=1, **config["ppo"], seed=train_config["seed"])
    
    log_callback = WandbLoggingCallback(log_interval=log_config["log_interval"])
    save_path = os.path.abspath(log_config["save_path"])
    os.makedirs(save_path, exist_ok=True)
    checkpoint_callback = CheckpointCallback(save_freq=log_config["save_interval"], save_path=save_path, name_prefix="multi_obj_dem")
    
    model.learn(total_timesteps=train_config["total_timesteps"], callback=[log_callback, checkpoint_callback], progress_bar=True)
    
    model.save(os.path.join(save_path, "final_multi_obj_model"))
    print("\nTraining complete!")
    
    # Log final results to wandb
    if hasattr(log_callback, 'best_reward') and log_callback.best_reward > -np.inf:
        wandb.log({
            "final/best_reward": log_callback.best_reward,
            "final/total_episodes": log_callback.episode_count,
            "final/total_steps": log_callback.step_count
        })
    
    env.close()
    wandb.finish()
    
    # Print summary (still useful for console)
    if hasattr(log_callback, 'best_params') and log_callback.best_params:
        print("\n=== Best Parameters Found ===")
        print(f"Best reward: {log_callback.best_reward:.2f}")
        for param, value in log_callback.best_params.items():
            print(f"{param}: {value:.4e}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train RL agent for Multi-Objective DEM calibration")
    parser.add_argument("--config", type=str, default="configs/rl_config.yaml", help="Path to RL configuration file")
    args = parser.parse_args()
    
    train_multi_objective(args.config) 