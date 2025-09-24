"""Example training script for single-objective DEM calibration."""
import os
import argparse
import yaml
import numpy as np
from stable_baselines3 import PPO, A2C
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.env_util import make_vec_env

from rl_calibration.envs.static_aor_env import StaticAngleEnv


class LoggingCallback(BaseCallback):
    """Custom callback for logging training progress."""
    
    def __init__(self, log_interval: int = 10, verbose: int = 0):
        super().__init__(verbose)
        self.log_interval = log_interval
        self.episode_count = 0
        self.episode_rewards = []
        self.episode_lengths = []
        self.best_reward = -np.inf
        self.best_params = None
        
    def _on_step(self) -> bool:
        # Check if episode ended
        if self.locals.get("dones")[0]:
            self.episode_count += 1
            
            # Get episode info
            info = self.locals.get("infos")[0]
            episode_reward = sum(self.locals.get("episode_rewards", [0]))
            episode_length = self.locals.get("episode_lengths", [0])[0]
            
            self.episode_rewards.append(episode_reward)
            self.episode_lengths.append(episode_length)
            
            # Update best params
            if episode_reward > self.best_reward:
                self.best_reward = episode_reward
                self.best_params = info.get("current_params", {})
            
            # Log every N episodes
            if self.episode_count % self.log_interval == 0:
                mean_reward = np.mean(self.episode_rewards[-self.log_interval:])
                mean_length = np.mean(self.episode_lengths[-self.log_interval:])
                
                print(f"\nEpisode {self.episode_count}")
                print(f"Mean reward (last {self.log_interval} eps): {mean_reward:.2f}")
                print(f"Mean length (last {self.log_interval} eps): {mean_length:.1f}")
                print(f"Best reward so far: {self.best_reward:.2f}")
                
                if "measured_angle" in info:
                    print(f"Last measured angle: {info['measured_angle']:.2f}°")
                    print(f"Target angle: {info['target_angle']:.2f}°")
                    print(f"Error: {info['error']:.2f}°")
                
                if self.verbose > 0 and self.best_params:
                    print("\nBest parameters so far:")
                    for param, value in self.best_params.items():
                        print(f"  {param}: {value:.4e}")
        
        return True


def train_single_objective(config_path: str = "configs/rl_config.yaml"):
    """Train RL agent for single-objective DEM calibration.
    
    Args:
        config_path: Path to RL configuration file
    """
    # Get absolute paths
    config_path = os.path.abspath(config_path)
    # Config paths relative to project root
    base_config_path = os.path.abspath("configs/static_aor_config.json")
    parameter_bounds_path = os.path.abspath("src/rl_calibration/configs/parameter_bounds.yaml")
    
    # Load configuration
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # Extract settings
    env_config = config["environment"]
    train_config = config["training"]
    action_config = config["action"]
    log_config = config["logging"]
    
    print("=== DEM Calibration Training ===")
    print(f"Algorithm: {train_config['algorithm']}")
    print(f"Target static angle: {env_config['static_angle_target']}°")
    print(f"Action type: {action_config['type']}")
    print(f"Total timesteps: {train_config['total_timesteps']}")
    
    # Create environment
    env_kwargs = {
        "config_path": base_config_path,
        "target_angle": env_config["static_angle_target"],
        "sim_duration": env_config["sim_duration_static"],
        "use_rayleigh_timestep": env_config["use_rayleigh_timestep"],
        "device": env_config["device"],
        "action_type": action_config["type"],
        "step_size": action_config["step_size"],
        "parameter_bounds_path": parameter_bounds_path
    }
    
    # Create vectorized environment
    env = make_vec_env(
        StaticAngleEnv,
        n_envs=train_config["n_envs"],
        seed=train_config["seed"],
        env_kwargs=env_kwargs
    )
    
    # Create model
    if train_config["algorithm"] == "PPO":
        ppo_config = config["ppo"]
        model = PPO(
            "MlpPolicy",
            env,
            learning_rate=ppo_config["learning_rate"],
            n_steps=ppo_config["n_steps"],
            batch_size=ppo_config["batch_size"],
            n_epochs=ppo_config["n_epochs"],
            gamma=ppo_config["gamma"],
            gae_lambda=ppo_config["gae_lambda"],
            clip_range=ppo_config["clip_range"],
            ent_coef=ppo_config["ent_coef"],
            verbose=1,
            seed=train_config["seed"]
        )
    elif train_config["algorithm"] == "A2C":
        model = A2C(
            "MlpPolicy",
            env,
            learning_rate=3e-4,
            gamma=0.99,
            verbose=1,
            seed=train_config["seed"]
        )
    else:
        raise ValueError(f"Unknown algorithm: {train_config['algorithm']}")
    
    # Create callbacks
    callbacks = []
    
    # Logging callback
    log_callback = LoggingCallback(log_interval=log_config["log_interval"])
    callbacks.append(log_callback)
    
    # Checkpoint callback
    save_path = os.path.abspath(log_config["save_path"])
    os.makedirs(save_path, exist_ok=True)
    checkpoint_callback = CheckpointCallback(
        save_freq=log_config["save_interval"],
        save_path=save_path,
        name_prefix="dem_calibration"
    )
    callbacks.append(checkpoint_callback)
    
    # Train the model
    print("\nStarting training...")
    model.learn(
        total_timesteps=train_config["total_timesteps"],
        callback=callbacks,
        progress_bar=True
    )
    
    # Save final model
    final_path = os.path.join(save_path, "final_model")
    model.save(final_path)
    print(f"\nTraining complete! Model saved to {final_path}")
    
    # Print best parameters
    if log_callback.best_params:
        print("\n=== Best Parameters Found ===")
        print(f"Best reward: {log_callback.best_reward:.2f}")
        for param, value in log_callback.best_params.items():
            print(f"{param}: {value:.4e}")
    
    # Test the trained model
    print("\n=== Testing Trained Model ===")
    obs = env.reset()
    for i in range(5):
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, done, info = env.step(action)
        
        if done[0]:
            print(f"\nTest episode {i+1}:")
            print(f"Measured angle: {info[0]['measured_angle']:.2f}°")
            print(f"Target angle: {info[0]['target_angle']:.2f}°")
            print(f"Error: {info[0]['error']:.2f}°")
            print(f"Reward: {reward[0]:.2f}")
            obs = env.reset()
    
    env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train RL agent for DEM calibration")
    parser.add_argument("--config", type=str, default="configs/rl_config.yaml",
                        help="Path to RL configuration file")
    args = parser.parse_args()
    
    train_single_objective(args.config) 