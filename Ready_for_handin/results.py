import matplotlib.pyplot as plt
import numpy as np
import os

def summarize_hpo_results(
    base_dir="data/hpo",
    hpo_map=None,
    use_final_fraction=1.0,
    latex=True
):
    if hpo_map is None:
        hpo_map = {
            'lr': [1e-3, 1e-4, 1e-5, 2e-3, 2e-4, 2e-5],
            'eps': [0.1, 0.15, 0.2, 0.25],
            'n_steps': [5, 10, 15, 20],
            'gamma': [0.7, 0.8, 0.9, 0.99],
            'gae': [0.85, 0.9, 0.95, 0.99],
        }

    results = {}

    for hpo, values in hpo_map.items():
        results[hpo] = {}
        for val in values:
            try:
                filepath = os.path.join(base_dir, hpo, f"mean_rewards_{val}.npy")
                mean_rewards = np.load(filepath, allow_pickle=True)

                # Filter out NaNs and infs
                mean_rewards = np.where(np.isfinite(mean_rewards), mean_rewards, np.nan)

                if use_final_fraction < 1.0:
                    final_idx = int(len(mean_rewards) * use_final_fraction)
                    avg_reward = np.nanmean(mean_rewards[-final_idx:])
                else:
                    avg_reward = np.nanmean(mean_rewards)

                if np.isnan(avg_reward):
                    print(f"[WARNING] All values invalid for {hpo}={val}")
                    avg_reward = None

                results[hpo][val] = avg_reward
                print(f"{hpo}={val}: avg reward = {avg_reward if avg_reward is not None else 'N/A'}")
            except FileNotFoundError:
                print(f"[WARNING] mean_rewards file not found for {hpo}={val}")
                results[hpo][val] = None
            except Exception as e:
                print(f"[ERROR] Problem with {hpo}={val}: {e}")
                results[hpo][val] = None

    if latex:
        print("\n--- LaTeX Table Rows ---")
        for hpo, vals in results.items():
            row = " & ".join(
                f"{v:.1f}" if v is not None else "N/A"
                for v in vals.values()
            )
            print(f"\\textbf{{{hpo.upper()}}} & {row} \\\\")

    return results

def plot_hpo(show_std=False, ratio_std=1):
    hpo_map = {
        'lr': [1e-3, 1e-4, 1e-5, 2e-3, 2e-4, 2e-5],
        'eps': [0.1, 0.15, 0.2, 0.25],
        'n_steps': [5, 10, 15, 20],
        'gamma': [0.7, 0.8, 0.9, 0.99],
        'gae': [0.85, 0.9, 0.95, 0.99],
    }

    keys_to_plot = ['eps', 'n_steps', 'gamma', 'gae']
    fig, axes = plt.subplots(2, 2, figsize=(14, 8))
    axes = axes.flatten()

    for idx, hpo in enumerate(keys_to_plot):
        ax = axes[idx]
        save_dir = f"data/hpo/{hpo}/"

        for hp in hpo_map[hpo]:
            try:
                x = np.load(f"{save_dir}x_common_{hp}.npy")
                mean = np.load(f"{save_dir}lowess_mean_{hp}.npy")
                ax.plot(x, mean, label=f"{hpo}={hp}", linewidth=2)

                if show_std:
                    upper = np.load(f"{save_dir}lowess_upper_{hp}.npy")
                    lower = np.load(f"{save_dir}lowess_lower_{hp}.npy")
                    adjusted_upper = mean + (upper - mean) * ratio_std
                    adjusted_lower = mean - (mean - lower) * ratio_std
                    ax.fill_between(x, adjusted_lower, adjusted_upper, alpha=0.15)

            except FileNotFoundError:
                print(f"[WARNING] Data for {hpo}={hp} not found. Skipping.")

        ax.set_title(f"PPO: {hpo} Comparison")
        ax.set_xlabel("Timesteps")
        ax.set_ylabel("Episode Return")
        ax.grid(True)
        ax.legend()

    plt.tight_layout()
    plt.show()

def plot_lr_hpo(show_std=False, ratio_std=1):
    import matplotlib.pyplot as plt
    import numpy as np

    hpo_map = {
        'lr': [1e-3, 1e-4, 1e-5, 2e-3, 2e-4, 2e-5]
    }

    fig, ax = plt.subplots(figsize=(12, 6))
    hpo = 'lr'
    save_dir = f"data/hpo/{hpo}/"

    for hp in hpo_map[hpo]:
        try:
            x = np.load(f"{save_dir}x_common_{hp}.npy")
            mean = np.load(f"{save_dir}lowess_mean_{hp}.npy")
            ax.plot(x, mean, label=f"{hpo}={hp}", linewidth=2)

            if show_std:
                upper = np.load(f"{save_dir}lowess_upper_{hp}.npy")
                lower = np.load(f"{save_dir}lowess_lower_{hp}.npy")
                adjusted_upper = mean + (upper - mean) * ratio_std
                adjusted_lower = mean - (mean - lower) * ratio_std
                ax.fill_between(x, adjusted_lower, adjusted_upper, alpha=0.15)

        except FileNotFoundError:
            print(f"[WARNING] Data for {hpo}={hp} not found. Skipping.")

    ax.set_title("PPO: Learning Rate Comparison")
    ax.set_xlabel("Timesteps")
    ax.set_ylabel("Episode Return")
    ax.grid(True)
    ax.legend()
    plt.tight_layout()
    plt.show()

def plot_method_curves_with_lrs(method_lr_map, base_dir="data/results/", show_std=True, ratio_std=0.3):
    plt.figure(figsize=(12, 6))

    for method, lr in method_lr_map.items():
        try:
            method_dir = os.path.join(base_dir, method)
            x = np.load(f"{method_dir}/x_common_{lr}.npy")
            mean = np.load(f"{method_dir}/lowess_mean_{lr}.npy")

            plt.plot(x, mean, label=f"{method.upper()} (LR={lr})", linewidth=2)

            if show_std:
                upper = np.load(f"{method_dir}/lowess_upper_{lr}.npy")
                lower = np.load(f"{method_dir}/lowess_lower_{lr}.npy")
                adjusted_upper = mean + (upper - mean) * ratio_std
                adjusted_lower = mean - (mean - lower) * ratio_std
                plt.fill_between(x, adjusted_lower, adjusted_upper, alpha=0.2)

        except FileNotFoundError:
            print(f"[WARNING] Missing files for method '{method}' at LR={lr}. Skipping.")

    plt.xlabel("Timesteps")
    plt.ylabel("Episode Return")
    plt.title("Method Comparison")
    plt.legend(title="Method (LR)")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(f"{base_dir}/comparison_custom_lrs.png")
    plt.show()

method_lr_map = {
    "ppo": 2e-4,
    "a2c": 1e-3,
    "ac": 1e-4,
    "dqn": 1e-3,
    "reinforce": 2e-3
}

summarize_hpo_results(use_final_fraction=1.0, latex=True)
plot_method_curves_with_lrs(method_lr_map, show_std=True, ratio_std=0.5)
plot_hpo(show_std=True, ratio_std=0.5)
plot_lr_hpo(show_std=True, ratio_std=0.5)

