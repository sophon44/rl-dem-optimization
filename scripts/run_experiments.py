import warp as wp
import json
import os
import itertools
import copy
import argparse
from pathlib import Path

import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), 'src'))

# Import the simulation class
from simulations.angle_of_repose.dynamic_aor import DynamicAngleOfRepose

# --- Experiment Configuration ---
BASE_CONFIG_PATH = "configs/dynamic_aor_config.json"
OUTPUT_DIR = "experiment_results_dynamic"
SIM_DURATION = 5.0 # Seconds per simulation run

# Define parameter ranges to sweep
FRICTION_VALUES = [0.1,  0.5, 0.9,] # Static/Dynamic boundary and particle friction
ROLLING_RESISTANCE_VALUES = [0.1, 0.5, 0.9]

# -----------------------------

def generate_filename(params):
    """Generates descriptive base filename from parameters."""
    fric = params['friction']
    rr = params['rolling_resistance']
    # Use 'p' instead of '.' for filenames
    return f"fric_p{str(fric).replace('.', 'p')}_rr_p{str(rr).replace('.', 'p')}"

def main(args):
    # --- Setup ---
    wp.init()
    device = wp.get_device(args.device or "cuda:0")
    wp.set_device(device)
    print(f"Using Warp device: {device}")
    wp.synchronize()

    # Load base configuration
    script_dir = Path(__file__).parent
    base_config_file = script_dir / BASE_CONFIG_PATH
    output_base_dir = script_dir / OUTPUT_DIR

    if not base_config_file.is_file():
        print(f"Error: Base config file not found at {base_config_file}")
        return

    with open(base_config_file, 'r') as f:
        base_config = json.load(f)

    # Create output directory if it doesn't exist
    output_base_dir.mkdir(parents=True, exist_ok=True)
    print(f"Saving results to: {output_base_dir}")

    # --- Parameter Sweep ---
    param_combinations = list(itertools.product(FRICTION_VALUES, ROLLING_RESISTANCE_VALUES))
    total_runs = len(param_combinations)
    print(f"Starting experiment suite: {total_runs} runs planned.")

    for i, (friction, rolling_res) in enumerate(param_combinations):
        run_num = i + 1
        print(f"\n--- Running Experiment {run_num}/{total_runs} ---")
        print(f"Parameters: Friction={friction}, Rolling Resistance={rolling_res}")

        # 1. Create specific config for this run
        current_config = copy.deepcopy(base_config) # IMPORTANT: Use deepcopy
        current_config["contact"]["particle_friction_static"] = friction
        current_config["contact"]["particle_friction_dynamic"] = friction
        current_config["material"]["rolling_resistance_coefficient"] = rolling_res

        # 2. Generate output filenames
        params_for_name = {'friction': friction, 'rolling_resistance': rolling_res}
        base_filename = generate_filename(params_for_name)
        usd_filename = output_base_dir / f"{base_filename}.usd"
        csv_filename = output_base_dir / f"{base_filename}_energy.csv"

        # Determine stage path based on no_render flag
        stage_path = str(usd_filename) if not args.no_render else None

        # 3. Instantiate and Run Simulation
        with wp.ScopedDevice(device):
            try:
                simulation = DynamicAngleOfRepose(
                    config=current_config, # Pass the modified config dict
                    stage_path=stage_path,
                    use_rayleigh_timestep=args.use_rayleigh_timestep
                )

                print("Starting simulation...")
                while simulation.sim_time < args.sim_duration:
                    simulation.simulate()
                    # Render only if stage_path is set (not --no_render)
                    if simulation.renderer:
                        simulation.render()

                print("Simulation finished.")

                # 4. Save Outputs
                if simulation.renderer:
                    print(f"Saving USD stage to {usd_filename}")
                    simulation.renderer.save()

                simulation.save_energy_log(str(csv_filename))

            except Exception as e:
                print(f"!!! Experiment {run_num} failed with error: {e}")
                # Optional: Log the error, save partial results, etc.
                continue # Move to the next experiment

    print("\n--- Experiment Suite Finished ---")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Dynamic Angle of Repose DEM experiments.")
    parser.add_argument("--device", type=str, default=None, help="Warp device (e.g., 'cuda:0' or 'cpu')")
    parser.add_argument("--sim_duration", type=float, default=SIM_DURATION, help="Simulation duration per run (seconds)")
    parser.add_argument("--use_rayleigh_timestep", action="store_true", help="Use Rayleigh-based critical time step")
    parser.add_argument("--no_render", action="store_true", help="Disable rendering and USD output for faster runs")

    args = parser.parse_args()
    SIM_DURATION = args.sim_duration # Update global duration if overridden

    main(args)
