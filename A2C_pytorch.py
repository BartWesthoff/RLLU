import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.distributions.categorical import Categorical
import numpy as np
import gymnasium as gym
import matplotlib.pyplot as plt
import statsmodels.api as sm

# Actor-Critic Network class
class ActorCriticNetwork(nn.Module):
    def __init__(self, input_dim, action_dim):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, 64)
        self.fc2 = nn.Linear(64, 64)

        self.policy_head = nn.Linear(64, action_dim)
        self.value_head = nn.Linear(64, 1)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        logits = self.policy_head(x)
        value = self.value_head(x).squeeze(-1)
        return logits, value

# GAE computation
def compute_gae(rewards, values, dones, last_value, gamma=0.99, lam=0.95):
    advantages = torch.zeros_like(rewards)
    gae = 0
    for step in reversed(range(len(rewards))):
        delta = rewards[step] + gamma * last_value * (1 - dones[step].float()) - values[step]
        gae = delta + gamma * lam * (1 - dones[step].float()) * gae
        advantages[step] = gae
        last_value = values[step]
    returns = advantages + values
    return advantages, returns

# Collect rollout
def collect_rollout(envs, model, obs, device, n_steps=5):
    obs_buffer, actions, rewards, dones, values, logps = [], [], [], [], [], []
    episodic_rewards = []

    for _ in range(n_steps):
        obs_tensor = torch.tensor(obs, dtype=torch.float32).to(device)
        logits, value = model(obs_tensor)
        probs = Categorical(logits=logits)
        action = probs.sample()

        next_obs, reward, terminated, truncated, info = envs.step(action.cpu().numpy())
        done = np.logical_or(terminated, truncated)

        obs_buffer.append(obs)
        actions.append(action.cpu().numpy())
        rewards.append(reward)
        dones.append(done)
        values.append(value.cpu().detach().numpy())
        logps.append(probs.log_prob(action).cpu().detach().numpy())

        # Capture episode rewards from info
        for item in info.get('final_info', []):
            if item is not None and 'episode' in item:
                episodic_rewards.append(item['episode']['r'])

        obs = next_obs

    next_obs_tensor = torch.tensor(obs, dtype=torch.float32).to(device)
    _, last_value = model(next_obs_tensor)
    last_value = last_value.cpu().detach().numpy()

    rollout = {
        'obs': np.array(obs_buffer),
        'actions': np.array(actions),
        'rewards': np.array(rewards),
        'dones': np.array(dones),
        'values': np.array(values),
        'logps': np.array(logps),
        'episodic_rewards': episodic_rewards
    }

    return rollout, obs, last_value

# Training loop
def train(device='cpu'):
    envs = gym.make_vec(config['ENV_NAME'], num_envs=config['NUM_ENVS'], vectorization_mode="sync")
    obs_dim = envs.single_observation_space.shape[0]
    action_dim = envs.single_action_space.n

    model = ActorCriticNetwork(obs_dim, action_dim).to(device)
    optimizer = optim.Adam(model.parameters(), lr=config['LEARNING_RATE'])

    obs, _ = envs.reset()
    num_updates = int(config['NUM_TIMESTEPS'] // (config['N_STEPS'] * config['NUM_ENVS']))
    steps_per_update = config['N_STEPS'] * config['NUM_ENVS']
    
    episode_rewards = []
    episode_timesteps = []
    losses = []        
    loss_timesteps = []  

    running_reward = np.zeros(config['NUM_ENVS'], dtype=np.float32)

    for update in range(num_updates):
        rollout, obs, last_value = collect_rollout(envs, model, obs, device, config['N_STEPS'])

        for t in range(config['N_STEPS']):
            step_rewards = rollout["rewards"][t]
            step_dones = rollout["dones"][t]

            running_reward += step_rewards

            global_timestep = (update + 1) * steps_per_update
            for i in range(config['NUM_ENVS']):
                if step_dones[i]:
                    episode_rewards.append(running_reward[i])
                    episode_timesteps.append(global_timestep)
                    running_reward[i] = 0.0  # reset for that env

        # Compute advantages and returns using GAE.
        advantages, returns = compute_gae(
            torch.tensor(rollout['rewards'], dtype=torch.float32),
            torch.tensor(rollout['values'], dtype=torch.float32),
            torch.tensor(rollout['dones'], dtype=torch.float32),
            torch.tensor(last_value, dtype=torch.float32),
            config["GAMMA"], config["LAMBDA"]
        )

        logits, values = model(torch.tensor(rollout['obs'].reshape(-1, obs_dim), dtype=torch.float32).to(device))
        probs = Categorical(logits=logits)
        action_tensor = torch.tensor(rollout['actions'].flatten()).to(device)
        logps = probs.log_prob(action_tensor)
        entropy = probs.entropy().mean()

        values = values.view(-1)
        actor_loss = -(logps * advantages.flatten().to(device)).mean()
        critic_loss = F.mse_loss(values, returns.flatten().to(device))
        loss = actor_loss + 0.5 * critic_loss - 0.01 * entropy

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # Record loss and its corresponding global timestep.
        losses.append(loss.item())
        loss_timesteps.append((update + 1) * steps_per_update)

        if update % 100 == 0:
            print(f"Update {update}, Loss: {loss.item():.4f}, Episodes Collected: {len(episode_rewards)}")

    envs.close()
    print("Training completed!")
    print(f"Collected {len(episode_rewards)} total episodes.")

    return episode_timesteps, episode_rewards, loss_timesteps, losses

if __name__ == '__main__':
    config = {
        "ENV_NAME": "CartPole-v1",
        "NUM_TIMESTEPS": int(1e6),
        "NUM_RUNS": 5,
        "N_STEPS": 5,
        "NUM_ENVS": 16,
        "LEARNING_RATE": 1e-3,
        "GAMMA": 0.99,
        "LAMBDA": 0.95
    }

    # Record timesteps and metrics for each run.
    run_episode_timesteps = []
    run_episode_rewards = []
    run_loss_timesteps = []
    run_losses = []

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    for run in range(config["NUM_RUNS"]):
        print(f"\nStarting Run {run + 1}")
        ep_ts, ep_rewards, ls_ts, ls = train(device=device)
        run_episode_timesteps.append(ep_ts)
        run_episode_rewards.append(ep_rewards)
        run_loss_timesteps.append(ls_ts)
        run_losses.append(ls)

    avg_loss_ts = np.mean(np.stack(run_loss_timesteps), axis=0)
    avg_losses = np.mean(np.stack(run_losses), axis=0)

    all_ep_ts = np.concatenate(run_episode_timesteps)
    all_ep_rewards = np.concatenate(run_episode_rewards)
    sort_idx = np.argsort(all_ep_ts)
    sorted_ep_ts = all_ep_ts[sort_idx]
    sorted_ep_rewards = all_ep_rewards[sort_idx]

    lowess_ep = sm.nonparametric.lowess(sorted_ep_rewards, sorted_ep_ts, frac=0.1)
    smoothed_ep_ts = lowess_ep[:, 0]
    smoothed_ep_rewards = lowess_ep[:, 1]

    sorted_loss_ts = avg_loss_ts  
    sorted_losses = avg_losses   

    # Apply LOWESS smoothing to losses.
    lowess_loss = sm.nonparametric.lowess(sorted_losses, sorted_loss_ts, frac=0.1)
    smoothed_loss_ts = lowess_loss[:, 0]
    smoothed_losses = lowess_loss[:, 1]

    plt.figure(figsize=(12, 6))

    # Subfigure 1: Episode Returns vs Timesteps.
    plt.subplot(1, 2, 1)
    plt.plot(sorted_ep_ts, sorted_ep_rewards, 'o', alpha=0.4, label="Raw Episode Data")
    plt.plot(smoothed_ep_ts, smoothed_ep_rewards, color='red', linewidth=2, label="LOWESS Smoothed")
    plt.xlabel("Timesteps")
    plt.ylabel("Episode Return")
    plt.title("Episode Returns vs Timesteps")
    plt.legend()
    plt.grid(True)

    # Subfigure 2: Loss vs Timesteps.
    plt.subplot(1, 2, 2)
    plt.plot(sorted_loss_ts, sorted_losses, 'o', alpha=0.4, label="Raw Loss Data")
    plt.plot(smoothed_loss_ts, smoothed_losses, color='blue', linewidth=2, label="LOWESS Smoothed")
    plt.xlabel("Timesteps")
    plt.ylabel("Loss")
    plt.title("Loss vs Timesteps")
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.show()