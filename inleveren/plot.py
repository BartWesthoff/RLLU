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

def plot_learning_rates_by_method(results_dir, methods, lr_array, curve_type="smoothed"):
    results_path = Path(results_dir)
    num_methods = len(methods)
    fig, axs = plt.subplots(num_methods, 1, figsize=(6, num_methods * 4), sharex=False)
    if num_methods == 1:
        axs = [axs]

    for ax, method in zip(axs, methods):
        method_path = results_path / method
        print(f"Looking in: {method_path.resolve()}")

        prefix_ts = "smoothed_episode_timesteps" if curve_type == "smoothed" else "episode_timesteps"
        prefix_rewards = "smoothed_episode_rewards" if curve_type == "smoothed" else "episode_rewards"

        for lr in lr_array:
            ts_file = find_file(method_path, prefix_ts, lr, ".npy")
            rewards_file = find_file(method_path, prefix_rewards, lr, ".npy")

            if ts_file is None or rewards_file is None:
                print(f"Files missing for method '{method}', LR {lr}")
                continue

            timesteps = np.load(ts_file)
            rewards = np.load(rewards_file)

            ax.plot(timesteps, rewards, label=f"LR: {lr}")

        ax.set_title(f"Method: {method.upper()}")
        ax.set_xlabel("Episode Timesteps")
        ax.set_ylabel("Episode Rewards")
        ax.set_ylim(0, 500)
        ax.legend()
        ax.grid(True)

    plt.tight_layout()
    plt.show()


def print_latex_table_of_average_rewards(results_dir, methods, lr_array, curve_type="smoothed"):
    results_path = Path(results_dir)
    table_data = []

    header = ["Learning Rate"] + [m.upper() for m in methods]
    print("\\begin{tabular}{l" + "c" * len(methods) + "}")
    print("\\toprule")
    print(" & ".join(header) + " \\\\")
    print("\\midrule")

    for lr in lr_array:
        row = [f"{lr:.0e}"]
        for method in methods:
            method_path = results_path / method
            prefix_rewards = "smoothed_episode_rewards" if curve_type == "smoothed" else "episode_rewards"
            prefix_ts = "smoothed_episode_timesteps" if curve_type == "smoothed" else "episode_timesteps"

            ts_file = find_file(method_path, prefix_ts, lr, ".npy")
            rewards_file = find_file(method_path, prefix_rewards, lr, ".npy")

            if ts_file is None or rewards_file is None:
                row.append("–")
                continue

            timesteps = np.load(ts_file)
            rewards = np.load(rewards_file)

            avg_reward = np.mean(rewards)
            row.append(f"{avg_reward:.1f}")

        print(" & ".join(row) + " \\\\")

    print("\\bottomrule")
    print("\\end{tabular}")



def find_file(method_path: Path, prefix: str, lr, suffix: str):
    variants = [str(lr), f"{lr:.0e}"]
    for variant in variants:
        candidate = method_path / f"{prefix}_{variant}{suffix}"
        if candidate.exists():
            return candidate
    return None

# Determine the directory in which this script lives.
script_path = Path(__file__).resolve().parent
# Set the results directory relative to this script's location.
results_dir = script_path / "results"

# Define your methods and learning rates.
methods = ["a2c", "ac", "reinforce", "dqn"]
curve_type="smoothed"
lr_array = [1e-3, 1e-4, 1e-5, 2e-3, 2e-4, 2e-5]
results_path = Path(results_dir)
best_data = {}

# Find best LR for each method based on average reward
for method in methods:
    method_path = results_path / method
    best_avg = -np.inf
    best_lr = None
    best_rewards = None
    best_timesteps = None

    # Select filename prefixes based on the curve type.
    if curve_type == "raw":
        prefix_ts = "episode_timesteps"
        prefix_rewards = "episode_rewards"
    elif curve_type == "smoothed":
        prefix_ts = "smoothed_episode_timesteps"
        prefix_rewards = "smoothed_episode_rewards"
    else:
        raise ValueError("curve_type must be either 'raw' or 'smoothed'")
    prefix_rewards = "smoothed_episode_rewards" if curve_type == "smoothed" else "episode_rewards"
    prefix_ts = "smoothed_episode_timesteps" if curve_type == "smoothed" else "episode_timesteps"

    for lr in lr_array:
        ts_file = find_file(method_path, prefix_ts, lr, ".npy")
        rewards_file = find_file(method_path, prefix_rewards, lr, ".npy")
        if ts_file is None or rewards_file is None:
            continue
        timesteps = np.load(ts_file)
        rewards = np.load(rewards_file)
        avg_reward = np.mean(rewards)
        if avg_reward > best_avg:
            best_avg = avg_reward
            best_lr = lr
            best_rewards = rewards
            best_timesteps = timesteps

    if best_lr is not None:
        best_data[method.upper()] = (best_timesteps, best_rewards, best_lr)


if __name__ == "__main__":
    script_path = ""
    results_dir = "data/results"  # Directory containing the results.

    # Define your methods and learning rates.
    methods = ["a2c", "ac", "reinforce", "dqn"]
    # methods = ['reinforce']
    lr_array = [1e-3, 1e-4, 1e-5, 2e-3, 2e-4, 2e-5]

    # Plot the curves (change curve_type to "raw" if needed).
    plot_learning_rates_by_method(results_dir, methods, lr_array, curve_type="smoothed")
    
    print_latex_table_of_average_rewards(results_dir, methods, lr_array)

    # Plotting
    plt.figure(figsize=(8, 6))
    for method, (timesteps, rewards, lr) in best_data.items():
        plt.plot(timesteps, rewards, label=f"{method} (LR: {lr:.0e})")

    plt.title("Best Learning Rate per Method")
    plt.xlabel("Episode Timesteps")
    plt.ylabel("Episode Rewards")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()




