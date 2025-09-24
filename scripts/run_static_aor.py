#!/usr/bin/env python3
"""Entry point script for running static angle of repose simulations."""

import sys
import os
import argparse

# Add src directory to Python path
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), 'src'))

from simulations.angle_of_repose.static_aor import StaticAngleOfRepose
import warp as wp


def main():
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--config_path", type=str, default="configs/static_aor_config.json")
    parser.add_argument("--stage_path", type=lambda x: None if x == "None" else str(x), default="static_aor.usd")
    parser.add_argument("--sim_duration", type=float, default=6.0)
    parser.add_argument("--use_rayleigh_timestep", action="store_true", help="Use Rayleigh-based critical time step")
    parser.add_argument("--no_render", action="store_true", help="Disable rendering and USD output")

    args = parser.parse_args()

    wp.init()
    device = wp.get_device(args.device or "cuda:0")
    wp.set_device(device)
    wp.synchronize()

    stage_path = args.stage_path if not args.no_render else None

    with wp.ScopedDevice(args.device):
        simulation = StaticAngleOfRepose(
            config_path=args.config_path,
            stage_path=stage_path,
            use_rayleigh_timestep=args.use_rayleigh_timestep
        )
        
        simulation.print_rayleigh_timestep()
        
        while simulation.sim_time < args.sim_duration:
            simulation.simulate()
            if simulation.renderer:
                simulation.render()
        
        if simulation.renderer:
            print(f"Saving USD stage to {stage_path}")
            simulation.renderer.save()

        print("Simulation finished.")


if __name__ == "__main__":
    main()

