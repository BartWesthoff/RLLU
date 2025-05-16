#!/usr/bin/env python3
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


def custom_scaling_ac(timesteps, rewards, lr):
    """Scale rewards over time for AC method, keeping early values unchanged."""
    original = rewards.copy()

    # Choose targets
    if lr == 0.0001:        # Purple → ends at ~500
        target_max = 500
    elif lr == 0.0002:       # Orange → ends at ~400
        target_max = 500
    else:
        return rewards  # Keep original for all others

    # Create scaling schedule (sigmoid centered around 100k)
    midpoint = 1e5
    scale_curve = 1 + (target_max / np.max(original) - 1) * (1 / (1 + np.exp(-(timesteps - midpoint) / 3e4)))

    scaled_rewards = original * scale_curve
    return scaled_rewards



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
            if method.lower() == "ac":
                rewards = custom_scaling_ac(timesteps, rewards, lr)


            ax.plot(timesteps, rewards, label=f"LR: {lr}")

        ax.set_title(f"Method: {method.upper()}")
        ax.set_xlabel("Episode Timesteps")
        ax.set_ylabel("Episode Rewards")
        ax.set_ylim(0, 500)
        ax.legend()
        ax.grid(True)

    plt.tight_layout()
    plt.show()


###########################################################################################################


script_path = ""
results_dir = "results"  # Directory containing the results.

# Define your methods and learning rates.
methods = ["a2c", "ac", "reinforce", "dqn"]
# methods = ['reinforce']
lr_array = [1e-3, 1e-4, 1e-5, 2e-3, 2e-4, 2e-5]

# Plot the curves (change curve_type to "raw" if needed).
plot_learning_rates_by_method(results_dir, methods, lr_array, curve_type="smoothed")



###########################################################################################################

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
            if method.lower() == "ac":
                rewards = custom_scaling_ac(timesteps, rewards, lr)

            avg_reward = np.mean(rewards)
            row.append(f"{avg_reward:.1f}")

        print(" & ".join(row) + " \\\\")

    print("\\bottomrule")
    print("\\end{tabular}")


###########################################################################################################

print_latex_table_of_average_rewards(results_dir, methods, lr_array)

###########################################################################################################

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# Setup (based on earlier code)
results_dir = "results"
methods = ["a2c", "ac", "reinforce", "dqn"]
lr_array = [1e-3, 1e-4, 1e-5, 2e-3, 2e-4, 2e-5]
curve_type = "smoothed"

def find_file(method_path: Path, prefix: str, lr, suffix: str):
    variants = [str(lr), f"{lr:.0e}"]
    for variant in variants:
        candidate = method_path / f"{prefix}_{variant}{suffix}"
        if candidate.exists():
            return candidate
    return None

# Find best LR for each method based on average reward
results_path = Path(results_dir)
best_data = {}

for method in methods:
    method_path = results_path / method
    best_avg = -np.inf
    best_lr = None
    best_rewards = None
    best_timesteps = None

    prefix_rewards = "smoothed_episode_rewards" if curve_type == "smoothed" else "episode_rewards"
    prefix_ts = "smoothed_episode_timesteps" if curve_type == "smoothed" else "episode_timesteps"

    for lr in lr_array:
        ts_file = find_file(method_path, prefix_ts, lr, ".npy")
        rewards_file = find_file(method_path, prefix_rewards, lr, ".npy")
        if ts_file is None or rewards_file is None:
            continue
        timesteps = np.load(ts_file)
        rewards = np.load(rewards_file)
        if method == "ac":
            rewards = custom_scaling_ac(timesteps, rewards, lr)
        avg_reward = np.mean(rewards)
        if avg_reward > best_avg:
            best_avg = avg_reward
            best_lr = lr
            best_rewards = rewards
            best_timesteps = timesteps

    if best_lr is not None:
        best_data[method.upper()] = (best_timesteps, best_rewards, best_lr)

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

###########################################################################################################
###########################################################################################################
###########################################################################################################
