"""Reward functions for RL-based DEM calibration."""
import numpy as np
from typing import Dict, Tuple, Optional


def squared_relative_error(predicted: float, target: float, epsilon: float = 1e-6) -> float:
    """Calculate squared relative error.
    
    Args:
        predicted: Predicted value
        target: Target value
        epsilon: Small value to avoid division by zero
        
    Returns:
        Squared relative error
    """
    return ((predicted - target) / (target + epsilon)) ** 2


def calculate_single_objective_reward(
    predicted_angle: float,
    target_angle: float,
    tolerance: float = 1.0,
    success_bonus: float = 10.0,
    penalty_unphysical: float = -50.0
) -> float:
    """Calculate reward for single angle of repose objective.
    
    Args:
        predicted_angle: Predicted angle in degrees
        target_angle: Target angle in degrees
        tolerance: Tolerance in degrees for success bonus
        success_bonus: Bonus reward for achieving target within tolerance
        penalty_unphysical: Penalty for unphysical results
        
    Returns:
        Reward value
    """
    # Check for unphysical results
    if predicted_angle <= 0 or predicted_angle > 90:
        return penalty_unphysical
    
    # Calculate base reward (negative squared relative error)
    error = squared_relative_error(predicted_angle, target_angle)
    base_reward = -error
    
    # Add success bonus if within tolerance
    if abs(predicted_angle - target_angle) <= tolerance:
        base_reward += success_bonus
    
    return base_reward


def calculate_multi_objective_reward(
    static_angle: float,
    dynamic_angle: float,
    target_static: float,
    target_dynamic: float,
    static_weight: float = 0.8,
    dynamic_weight: float = 0.2,
    tolerance: float = 1.0,
    success_bonus: float = 20.0,
    penalty_unphysical: float = -100.0,
) -> Tuple[float, Dict[str, float]]:
    """Calculate multi-objective reward combining static and dynamic angles.
    
    Args:
        static_angle: Predicted static angle in degrees
        dynamic_angle: Predicted dynamic angle in degrees
        target_static: Target static angle in degrees
        target_dynamic: Target dynamic angle in degrees
        static_weight: Weight for static objective
        dynamic_weight: Weight for dynamic objective
        tolerance: Tolerance in degrees for success bonus
        success_bonus: Bonus reward for achieving both targets
        penalty_unphysical: Penalty for unphysical results
        
    Returns:
        Tuple of (total_reward, info_dict) where info_dict contains breakdown
    """
    # Normalize weights
    total_weight = static_weight + dynamic_weight
    static_weight /= total_weight
    dynamic_weight /= total_weight
    
    # Calculate individual objective rewards
    static_reward = calculate_single_objective_reward(
        static_angle, target_static, tolerance, 0, penalty_unphysical
    )
    
    dynamic_reward = calculate_single_objective_reward(
        dynamic_angle, target_dynamic, tolerance, 0, penalty_unphysical
    )
    
    # Check if either is unphysical
    if static_reward == penalty_unphysical or dynamic_reward == penalty_unphysical:
        return penalty_unphysical, {
            "static_reward": static_reward,
            "dynamic_reward": dynamic_reward,
            "consistency_reward": 0,
            "success_reward": 0
        }
    
    # Calculate weighted combination
    weighted_reward = static_weight * static_reward + dynamic_weight * dynamic_reward
    
    # Add success bonus if both are within tolerance
    success_reward = 0
    if (abs(static_angle - target_static) <= tolerance and 
        abs(dynamic_angle - target_dynamic) <= tolerance):
        success_reward = success_bonus
    
    
    total_reward = weighted_reward + success_reward
    
    info = {
        "static_reward": static_reward,
        "dynamic_reward": dynamic_reward,
        "weighted_reward": weighted_reward,
        "success_reward": success_reward,
        "static_error": squared_relative_error(static_angle, target_static),
        "dynamic_error": squared_relative_error(dynamic_angle, target_dynamic)
    }
    
    return total_reward, info


def calculate_adaptive_reward(
    static_angle: float,
    dynamic_angle: float,
    target_static: float,
    target_dynamic: float,
    episode: int,
    max_episodes: int,
    initial_exploration_bonus: float = 5.0,
    final_precision_weight: float = 2.0
) -> Tuple[float, Dict[str, float]]:
    """Calculate reward with adaptive weighting based on training progress.
    
    Early in training, emphasize exploration and getting reasonable results.
    Later in training, emphasize precision and matching targets exactly.
    
    Args:
        static_angle: Predicted static angle
        dynamic_angle: Predicted dynamic angle
        target_static: Target static angle
        target_dynamic: Target dynamic angle
        episode: Current episode number
        max_episodes: Maximum number of episodes
        initial_exploration_bonus: Bonus for reasonable results early in training
        final_precision_weight: Weight multiplier for precision late in training
        
    Returns:
        Tuple of (reward, info_dict)
    """
    # Calculate training progress
    progress = min(episode / max_episodes, 1.0)
    
    # Adaptive tolerance (stricter as training progresses)
    tolerance = 5.0 * (1 - progress) + 0.5 * progress
    
    # Adaptive weights (equal early, can specialize later)
    static_weight = 0.5
    dynamic_weight = 0.5
    
    # Adaptive success bonus (larger early to encourage exploration)
    success_bonus = initial_exploration_bonus * (1 - progress) + 10.0 * progress
    
    # Calculate base reward
    base_reward, info = calculate_multi_objective_reward(
        static_angle, dynamic_angle,
        target_static, target_dynamic,
        static_weight, dynamic_weight,
        tolerance, success_bonus
    )
    
    # Apply precision weight for late training
    if progress > 0.7:
        precision_multiplier = 1.0 + (progress - 0.7) * (final_precision_weight - 1.0) / 0.3
        base_reward *= precision_multiplier
    
    info["progress"] = progress
    info["tolerance"] = tolerance
    
    return base_reward, info 