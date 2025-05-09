import torch
import numpy as np
import matplotlib.pyplot as plt


import torch
import numpy as np
import matplotlib.pyplot as plt

class Trainer:
    def __init__(self, train_fn, config):
        """
        Initializes the Trainer with a train function and configuration.

        Args:
            train_fn (callable): A function that performs training and returns
                                 (episode_timesteps, episode_rewards, loss_timesteps, losses).
            config (dict): Configuration dictionary.
        """
        self.train_fn = train_fn
        self.config = config
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'

        self.reward_list = []
        self.reward_timesteps_list = []

        self.loss_list = []
        self.loss_timesteps_list = []

    def run(self):
        """
        Runs the training process for the specified number of runs.
        """
        for run in range(self.config["NUM_RUNS"]):
            print(f"\nStarting Run {run + 1}")
            episode_timesteps, episode_rewards, loss_timesteps, losses = self.train_fn(device=self.device, config=self.config)

            self.reward_list.append(episode_rewards)
            self.reward_timesteps_list.append(episode_timesteps)

            self.loss_list.append(losses)
            self.loss_timesteps_list.append(loss_timesteps)

    def analyze_and_plot(self):
        """
        Analyzes and plots the average rewards and losses over timesteps.
        """
        # Flatten and sort all timesteps and corresponding rewards/losses
        all_reward_points = [(t, r) for run_ts, run_rs in zip(self.reward_timesteps_list, self.reward_list)
                                       for t, r in zip(run_ts, run_rs)]
        all_loss_points = [(t, l) for run_ts, run_ls in zip(self.loss_timesteps_list, self.loss_list)
                                     for t, l in zip(run_ts, run_ls)]

        # Sort by timestep
        all_reward_points.sort(key=lambda x: x[0])
        all_loss_points.sort(key=lambda x: x[0])

        reward_timesteps, avg_rewards = zip(*all_reward_points)
        loss_timesteps, avg_losses = zip(*all_loss_points)

        plt.figure(figsize=(12, 5))

        plt.subplot(1, 2, 1)
        plt.plot(reward_timesteps, avg_rewards)
        plt.xlabel("Timesteps")
        plt.ylabel("Episode Reward")
        plt.title("Episode Rewards over Time")
        plt.grid(True)

        plt.subplot(1, 2, 2)
        plt.plot(loss_timesteps, avg_losses)
        plt.xlabel("Timesteps")
        plt.ylabel("Loss")
        plt.title("Loss over Time")
        plt.grid(True)

        plt.tight_layout()
        plt.show()