#!/usr/bin/env python3
"""
Script to run the ring shear test simulation.
"""

import sys
import os

# Add the project root to the Python path
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

from src.simulations.ring_shear.ring_shear_test import RingShearTest
import warp as wp
import argparse

def main():
    parser = argparse.ArgumentParser(description="Run ring shear test simulation")
    parser.add_argument("--device", type=str, default="cuda:0", help="Device to run on")
    parser.add_argument("--config", type=str, default="configs/ring_shear_config.json", help="Configuration file")
    parser.add_argument("--duration", type=float, default=5.2, help="Simulation duration in seconds")
    parser.add_argument("--no_render", action="store_true", help="Disable rendering")
    parser.add_argument("--use_rayleigh", action="store_true", help="Use Rayleigh timestep")
    
    args = parser.parse_args()
    
    # Initialize Warp
    wp.init()
    wp.set_device(args.device)
    
    # Set output file
    stage_path = "ring_shear_test.usd" if not args.no_render else None
    
    print("="*60)
    print("RING SHEAR TEST SIMULATION")
    print("="*60)
    print(f"Configuration: {args.config}")
    print(f"Duration: {args.duration}s")
    print(f"Device: {args.device}")
    print(f"Rendering: {'Enabled' if stage_path else 'Disabled'}")
    print(f"Rayleigh timestep: {'Enabled' if args.use_rayleigh else 'Disabled'}")
    print("="*60)
    
    try:
        # Create and run simulation
        simulation = RingShearTest(
            config_path=args.config,
            stage_path=stage_path,
            use_rayleigh_timestep=args.use_rayleigh
        )
        
        # Print Rayleigh timestep information
        simulation.print_rayleigh_timestep()
        
        print("\nStarting simulation...")
        
        while simulation.sim_time < args.duration:
            simulation.simulate()
            
            if simulation.renderer:
                simulation.render()
        
        print("\nSimulation completed successfully!")
        
        # Save results
        if simulation.renderer:
            print(f"Saving USD stage to {stage_path}")
            simulation.renderer.save()
        
        energy_file = "ring_shear_energy.csv"
        simulation.save_energy_log(energy_file)
        print(f"Energy log saved to {energy_file}")
        
        # Print summary
        if simulation.energy_log:
            last_energy = simulation.energy_log[-1]
            print("\nFinal energy state:")
            print(f"  KE (trans): {last_energy['ke_trans']:.6f} J")
            print(f"  KE (rot):   {last_energy['ke_rot']:.6f} J") 
            print(f"  PE (grav):  {last_energy['pe_grav']:.6f} J")
            print(f"  Total E:    {last_energy['total_e']:.6f} J")
        
    except Exception as e:
        print(f"\nError during simulation: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0

if __name__ == "__main__":
    sys.exit(main())
