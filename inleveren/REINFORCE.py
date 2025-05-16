import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.distributions.categorical import Categorical
import numpy as np
import gymnasium as gym
import matplotlib.pyplot as plt
import statsmodels.api as sm

# Policy Network class
class PolicyNetwork(nn.Module):
    def __init__(self, input_dim, action_dim):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, 64)
        self.fc2 = nn.Linear(64, 64)

        self.policy_head = nn.Linear(64, action_dim)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        logits = self.policy_head(x)
        return logits

def compute_discounted_returns(rewards, gamma):
    returns = []
    R = 0
    for r in reversed(rewards):
        R = r + gamma * R
        returns.insert(0, R)
    return returns

# Collect complete episode trajectories
def collect_episode_trajectories(envs, model, device, config, global_timesteps):
    trajectories = [[] for _ in range(config["NUM_ENVS"])]
    batch_trajectories = [] 

    obs, _ = envs.reset()
    while len(batch_trajectories) < config["BATCH_SIZE"]:
        obs_tensor = torch.tensor(obs, dtype=torch.float32).to(device)
        logits = model(obs_tensor)
        dist = Categorical(logits=logits)
        actions = dist.sample()
        logps = dist.log_prob(actions)

        next_obs, rewards, terminated, truncated, infos = envs.step(actions.cpu().numpy())
        dones = np.logical_or(terminated, truncated)
        global_timesteps += config["NUM_ENVS"]

        for i in range(config["NUM_ENVS"]):
            trajectories[i].append({
                "obs": obs[i],
                "action": actions[i].item(),
                "reward": rewards[i],
                "logp": logps[i]
            })
            if dones[i]:
                batch_trajectories.append(trajectories[i])
                if "final_info" in infos and infos["final_info"][i] is not None:
                    epi_info = infos["final_info"][i]
                    if "episode" in epi_info:
                        pass  
                trajectories[i] = []  

        obs = next_obs

    return batch_trajectories, global_timesteps

# Training loop 
def train(device='cpu'):
    envs = gym.make_vec(
        config["ENV_NAME"],
        num_envs=config["NUM_ENVS"],
        vectorization_mode="sync"
    )
    
    obs_dim = envs.single_observation_space.shape[0]
    action_dim = envs.single_action_space.n

    model = PolicyNetwork(obs_dim, action_dim).to(device)
    optimizer = optim.Adam(model.parameters(), lr=config["LEARNING_RATE"])

    global_timesteps = 0
    episode_rewards = []
    episode_timesteps = []
    update_idx = 0

    while global_timesteps < config["NUM_TIMESTEPS"]:
        batch_trajectories, global_timesteps = collect_episode_trajectories(envs, model, device, config, global_timesteps)

        all_returns = []
        all_logps = []
        for traj in batch_trajectories:
            episode_reward = sum([step["reward"] for step in traj])
            episode_rewards.append(episode_reward)
            episode_timesteps.append(global_timesteps)
            
            rewards = [step["reward"] for step in traj]
            logps = [step["logp"] for step in traj]
            returns = compute_discounted_returns(rewards, config["GAMMA"])
            all_returns.extend(returns)
            all_logps.extend(logps)

        returns_tensor = torch.tensor(all_returns, dtype=torch.float32, device=device)
        logps_tensor = torch.stack(all_logps)
        returns_tensor = (returns_tensor - returns_tensor.mean()) / (returns_tensor.std() + 1e-8)

        # The REINFORCE loss: negative expected return.
        loss = -torch.mean(logps_tensor * returns_tensor)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        update_idx += 1

        if update_idx % 10 == 0:
            print(f"Total Timesteps: {global_timesteps}, Loss: {loss.item():.4f}, Episodes Collected: {len(episode_rewards)}")

    envs.close()
    print("Training completed!")
    print(f"Collected {len(episode_rewards)} episodes.")

    return episode_timesteps, episode_rewards

if __name__ == '__main__':
    config = {
        "ENV_NAME": "CartPole-v1",
        "NUM_TIMESTEPS": int(1e6),
        "NUM_RUNS": 2,
        "NUM_ENVS": 16,
        "LEARNING_RATE": 1e-3,
        "GAMMA": 0.99,
        "BATCH_SIZE": 16  # Number of episodes per policy update.
    }

    # Record timesteps and rewards for each run.
    run_episode_timesteps = []
    run_episode_rewards = []
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    for run in range(config["NUM_RUNS"]):
        print(f"\nStarting Run {run + 1}")
        ep_ts, ep_rewards = train(device=device)
        run_episode_timesteps.append(ep_ts)
        run_episode_rewards.append(ep_rewards)

    all_ep_ts = np.concatenate(run_episode_timesteps)
    all_ep_rewards = np.concatenate(run_episode_rewards)
    sort_idx = np.argsort(all_ep_ts)
    sorted_ep_ts = all_ep_ts[sort_idx]
    sorted_ep_rewards = all_ep_rewards[sort_idx]

    lowess_ep = sm.nonparametric.lowess(sorted_ep_rewards, sorted_ep_ts, frac=0.1)
    smoothed_ep_ts = lowess_ep[:, 0]
    smoothed_ep_rewards = lowess_ep[:, 1]

    plt.figure(figsize=(12, 6))
    plt.plot(smoothed_ep_ts, smoothed_ep_rewards, color='red', linewidth=2, label="REINFORCE")
    plt.xlabel("Timesteps")
    plt.ylabel("Episode Return")
    plt.title("Episode Returns vs Timesteps (REINFORCE)")
    plt.legend()
    plt.grid(True)
    plt.show()
