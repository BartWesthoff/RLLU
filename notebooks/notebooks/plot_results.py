#!/usr/bin/env python3
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

def find_file(method_path: Path, prefix: str, lr, suffix: str):
    variants = [str(lr), f"{lr:.0e}"]
    for variant in variants:
        candidate = method_path / f"{prefix}_{variant}{suffix}"
        if candidate.exists():
            return candidate
    return None

def plot_all_methods(results_dir, methods_lr, curve_type="smoothed"):
    results_path = Path(results_dir)
    
    # Create one figure for all methods.
    plt.figure(figsize=(12, 8))
    
    # Determine filename prefixes based on the curve_type.
    if curve_type == "raw":
        prefix_ts = "episode_timesteps"
        prefix_rewards = "episode_rewards"
    elif curve_type == "smoothed":
        prefix_ts = "smoothed_episode_timesteps"
        prefix_rewards = "smoothed_episode_rewards"
    else:
        raise ValueError("curve_type must be either 'raw' or 'smoothed'")
    
    # Loop over each method and its associated learning rates.
    for method, lr_array in methods_lr.items():
        method_path = results_path / method
        print(f"Looking in: {method_path.resolve()}")
        
        for lr in lr_array:
            ts_file = find_file(method_path, prefix_ts, lr, ".npy")
            rewards_file = find_file(method_path, prefix_rewards, lr, ".npy")
            
            if ts_file is None or rewards_file is None:
                print(f"Files missing for method '{method}', LR {lr}:")
                if ts_file is None:
                    print(f"  Missing file: {prefix_ts}_{str(lr)}.npy or {prefix_ts}_{f'{lr:.0e}'}.npy")
                if rewards_file is None:
                    print(f"  Missing file: {prefix_rewards}_{str(lr)}.npy or {prefix_rewards}_{f'{lr:.0e}'}.npy")
                continue
            
            # Load data.
            timesteps = np.load(ts_file)
            rewards = np.load(rewards_file)
            # Plot the curve; the label shows both method and learning rate.
            plt.plot(timesteps, rewards, label=f"{method.upper()} | LR: {lr}")
    
    plt.title("Comparison of Methods with Custom Learning Rates")
    plt.xlabel("Episode Timesteps")
    plt.ylabel("Episode Rewards")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    # Determine the directory in which this script lives.
    script_path = Path(__file__).resolve().parent
    # Set the results directory relative to this script's location.
    results_dir = script_path / "results"
    
    # Define a dictionary mapping each method to its own list of learning rates.
    methods_lr = {
        "a2c": [1e-3],
        "ac": [2e-3],
        "reinforce": [2e-3],
        "dqn": [1e-3]
    }
    
    # Plot all methods together (change curve_type to "raw" if needed).
    plot_all_methods(results_dir, methods_lr, curve_type="smoothed")
