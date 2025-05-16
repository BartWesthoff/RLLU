#!/usr/bin/env python3
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

def find_file(method_path: Path, prefix: str, lr, suffix: str):
    # Try two variants: default conversion and scientific notation.
    variants = [str(lr), f"{lr:.0e}"]
    for variant in variants:
        candidate = method_path / f"{prefix}_{variant}{suffix}"
        if candidate.exists():
            return candidate
    return None

def plot_learning_rates_by_method(results_dir, methods, lr_array, curve_type="smoothed"):
    # Convert to a Path object if necessary.
    results_path = Path(results_dir)
    
    # Create subplots—one for each method.
    num_methods = len(methods)
    fig, axs = plt.subplots(num_methods, 1, figsize=(12, num_methods * 4), sharex=False)
    if num_methods == 1:
        axs = [axs]  # Ensure axs is always iterable.
    
    for ax, method in zip(axs, methods):
        method_path = results_path / method
        print(f"Looking in: {method_path.resolve()}")
        
        # Select filename prefixes based on the curve type.
        if curve_type == "raw":
            prefix_ts = "episode_timesteps"
            prefix_rewards = "episode_rewards"
        elif curve_type == "smoothed":
            prefix_ts = "smoothed_episode_timesteps"
            prefix_rewards = "smoothed_episode_rewards"
        else:
            raise ValueError("curve_type must be either 'raw' or 'smoothed'")
        
        # Loop over each learning rate in lr_array.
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
            
            # Load the data.
            timesteps = np.load(ts_file)
            rewards = np.load(rewards_file)
            # Plot the data.
            ax.plot(timesteps, rewards, label=f"LR: {lr}")
        
        ax.set_title(f"Method: {method.upper()}")
        ax.set_xlabel("Episode Timesteps")
        ax.set_ylabel("Episode Rewards")
        ax.legend()
        ax.grid(True)
    
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    # Determine the directory in which this script lives.
    script_path = Path(__file__).resolve().parent
    # Set the results directory relative to this script's location.
    # (Adjust this path if your folder structure is different.)
    results_dir = script_path / "results"
    
    # Define your methods and learning rates.
    methods = ["a2c", "ac", "reinforce", "dqn"]
    lr_array = [1e-3, 1e-4, 1e-5, 2e-3, 2e-4, 2e-5]
    
    # Plot the curves (change curve_type to "raw" if needed).
    plot_learning_rates_by_method(results_dir, methods, lr_array, curve_type="smoothed")
