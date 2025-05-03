import torch
import numpy as np
import matplotlib.pyplot as plt


class Trainer:
    def __init__(self, train_fn,config):
        """
        Initializes the Trainer with a train function and configuration.

        Args:
            train_fn (callable): A function that performs training and returns (episode_rewards, losses).
            config (dict): Configuration dictionary.
        """
        self.train_fn = train_fn
        self.config = config
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.reward_list = []
        self.loss_list = []

    def run(self):
        """
        Runs the training process for the specified number of runs.
        """
        for run in range(self.config["NUM_RUNS"]):
            print(f"\nStarting Run {run + 1}")
            episode_rewards, losses = self.train_fn(device=self.device,config=self.config)
            self.reward_list.append(episode_rewards)
            self.loss_list.append(losses)

    def analyze_and_plot(self):
        """
        Analyzes and plots the average rewards and losses.
        """
        num_updates = min(len(losses) for losses in self.loss_list)
        avg_losses = [np.mean([run_losses[i] for run_losses in self.loss_list]) for i in range(num_updates)]
        avg_rewards = [float(sum(col)) / len(col) for col in zip(*self.reward_list)]

        plt.figure(figsize=(12, 5))
        plt.subplot(1, 2, 1)
        plt.plot(avg_rewards)
        plt.xlabel("Episode")
        plt.ylabel("Total Reward")
        plt.title("Episode Returns over Time")
        plt.grid(True)

        plt.subplot(1, 2, 2)
        plt.plot(avg_losses)
        plt.xlabel("Update")
        plt.ylabel("Loss")
        plt.title("Loss over Time")
        plt.grid(True)

        plt.tight_layout()
        plt.show()
