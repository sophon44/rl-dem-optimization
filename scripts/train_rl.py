#!/usr/bin/env python3
"""Entry point script for RL training of DEM calibration."""

import sys
import os
import argparse

# Add src directory to Python path
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), 'src'))

from rl_calibration.train_single_objective import train_single_objective
from rl_calibration.train_multi_objective import train_multi_objective


def main():
    parser = argparse.ArgumentParser(description="Train RL agent for DEM calibration")
    parser.add_argument("--config", type=str, default="src/rl_calibration/configs/rl_config.yaml",
                       help="Path to RL configuration file")
    parser.add_argument("--multi-objective", action="store_true",
                       help="Use multi-objective training instead of single-objective")
    
    args = parser.parse_args()
    
    if args.multi_objective:
        print("Starting multi-objective RL training...")
        train_multi_objective(args.config)
    else:
        print("Starting single-objective RL training...")
        train_single_objective(args.config)


if __name__ == "__main__":
    main()

