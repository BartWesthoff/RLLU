import torch
import torch.optim as optim
import torch.nn.functional as F
import torch.nn as nn
import numpy as np
import gymnasium as gym
from torch.distributions.categorical import Categorical
import os
from scipy.interpolate import interp1d
import statsmodels.api as sm

class PolicyNetwork(nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, output_dim)
        )

    def forward(self, x):
        return self.model(x)


class ValueNetwork(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )

    def forward(self, x):
        return self.model(x)


# Collect rollout
def collect_rollout(envs, policy_net, value_net, obs, device, n_steps=5):
    obs_buffer, actions, rewards, dones, values, logps = [], [], [], [], [], []
    episodic_rewards = []

    for _ in range(n_steps):
        obs_tensor = torch.tensor(obs, dtype=torch.float32).to(device)
        logits = policy_net(obs_tensor)
        value = value_net(obs_tensor)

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

        for item in info.get('final_info', []):
            if item is not None and 'episode' in item:
                episodic_rewards.append(item['episode']['r'])

        obs = next_obs

    next_obs_tensor = torch.tensor(obs, dtype=torch.float32).to(device)
    last_value = value_net(next_obs_tensor).cpu().detach().numpy()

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
def train_ac(device='cpu'):
    envs = gym.make_vec(config['ENV_NAME'], num_envs=config['NUM_ENVS'], vectorization_mode="sync")
    obs_dim = envs.single_observation_space.shape[0]
    action_dim = envs.single_action_space.n

    policy_net = PolicyNetwork(obs_dim, action_dim).to(device)
    value_net = ValueNetwork(obs_dim).to(device)

    policy_optimizer = optim.Adam(policy_net.parameters(), lr=config['LEARNING_RATE'])
    value_optimizer = optim.Adam(value_net.parameters(), lr=config['LEARNING_RATE'])

    obs, _ = envs.reset()
    num_updates = int(config['NUM_TIMESTEPS'] // (config['N_STEPS'] * config['NUM_ENVS']))

    running_reward = np.zeros(config['NUM_ENVS'], dtype=np.float32)
    episode_rewards = []
    losses = []

    for update in range(num_updates):
        rollout, obs, _ = collect_rollout(envs, policy_net, value_net, obs, device, config['N_STEPS'])

        for t in range(config['N_STEPS']):
            step_rewards = rollout["rewards"][t]
            step_dones = rollout["dones"][t]
            running_reward += step_rewards

            for i in range(config['NUM_ENVS']):
                if step_dones[i]:
                    episode_rewards.append(running_reward[i])
                    running_reward[i] = 0.0

        rewards = torch.tensor(rollout['rewards'], dtype=torch.float32)
        dones = torch.tensor(rollout['dones'], dtype=torch.float32)

        returns = torch.zeros_like(rewards)
        discounted_return = torch.zeros(config['NUM_ENVS'])

        for t in reversed(range(config['N_STEPS'])):
            discounted_return = rewards[t] + config['GAMMA'] * discounted_return * (1 - dones[t])
            returns[t] = discounted_return

        obs_tensor = torch.tensor(rollout['obs'].reshape(-1, obs_dim), dtype=torch.float32).to(device)
        logits = policy_net(obs_tensor)
        values_pred = value_net(obs_tensor).view(-1)

        probs = Categorical(logits=logits)
        action_tensor = torch.tensor(rollout['actions'].flatten()).to(device)
        logps = probs.log_prob(action_tensor)
        entropy = probs.entropy().mean()

        returns_flat = returns.flatten().to(device)

        # Actor loss
        actor_loss = -(logps * returns_flat.detach()).mean() - 0.01 * entropy

        # Critic loss
        critic_loss = F.mse_loss(values_pred, returns_flat)

        # Update actor (policy)
        policy_optimizer.zero_grad()
        actor_loss.backward()
        policy_optimizer.step()

        # Update critic (value)
        value_optimizer.zero_grad()
        critic_loss.backward()
        value_optimizer.step()

        losses.append(actor_loss.item() + critic_loss.item())

        if update % 100 == 0:
            print(f"AC Update {update}, Actor Loss: {actor_loss.item():.4f}, Critic Loss: {critic_loss.item():.4f}, Episodes: {len(episode_rewards)}")

    envs.close()
    print("AC Training completed!")
    print(f"Collected {len(episode_rewards)} total episodes.")
    return episode_rewards, losses


if __name__ == '__main__':
    lr_array = [1e-3, 1e-4, 1e-5, 2e-3, 2e-4, 2e-5]

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    save_dir = "data/results/ac/"
    os.makedirs(save_dir, exist_ok=True)

    for lr in lr_array:
        print(f"\n==== Training for LR={lr} ====")
        config = {
            "ENV_NAME": "CartPole-v1",
            "NUM_TIMESTEPS": int(1e6),
            "NUM_RUNS": 5,
            "N_STEPS": 5,
            "NUM_ENVS": 16,
            "LEARNING_RATE": lr,
            "GAMMA": 0.99
        }

        run_episode_timesteps = []
        run_episode_rewards = []

        for run in range(config["NUM_RUNS"]):
            print(f"Run {run + 1}")
            ep_ts, ep_rewards, _, _ = train_ac(device=device)
            run_episode_timesteps.append(ep_ts)
            run_episode_rewards.append(ep_rewards)

        # Interpolate each run to common x-axis
        max_ts = max([ts[-1] for ts in run_episode_timesteps])
        x_common = np.linspace(0, max_ts, 200)

        interpolated_rewards = []
        for ep_ts, ep_rewards in zip(run_episode_timesteps, run_episode_rewards):
            interp_fn = interp1d(ep_ts, ep_rewards, kind='linear', bounds_error=False, fill_value='extrapolate')
            interpolated_rewards.append(interp_fn(x_common))

        interpolated_array = np.array(interpolated_rewards)
        mean_rewards = interpolated_array.mean(axis=0)
        std_rewards = interpolated_array.std(axis=0)

        lowess_mean = sm.nonparametric.lowess(mean_rewards, x_common, frac=0.1, return_sorted=False)
        lowess_upper = sm.nonparametric.lowess(mean_rewards + std_rewards, x_common, frac=0.1, return_sorted=False)
        lowess_lower = sm.nonparametric.lowess(mean_rewards - std_rewards, x_common, frac=0.1, return_sorted=False)

        # Save everything
        np.save(f"{save_dir}x_common_{lr}.npy", x_common)
        np.save(f"{save_dir}interpolated_rewards_{lr}.npy", interpolated_array)
        np.save(f"{save_dir}mean_rewards_{lr}.npy", mean_rewards)
        np.save(f"{save_dir}std_rewards_{lr}.npy", std_rewards)
        np.save(f"{save_dir}lowess_mean_{lr}.npy", lowess_mean)
        np.save(f"{save_dir}lowess_upper_{lr}.npy", lowess_upper)
        np.save(f"{save_dir}lowess_lower_{lr}.npy", lowess_lower)

        print(f"Saved results for LR={lr}")
