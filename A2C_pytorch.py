import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.distributions.categorical import Categorical
import numpy as np
import gymnasium as gym
import matplotlib.pyplot as plt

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
def train(env_name, num_envs=16, total_timesteps=1e6, n_steps=5, lr=1e-3, device='cpu'):
    envs = gym.make_vec(env_name, num_envs=num_envs, vectorization_mode="sync")
    obs_dim = envs.single_observation_space.shape[0]
    action_dim = envs.single_action_space.n

    model = ActorCriticNetwork(obs_dim, action_dim).to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)

    obs, _ = envs.reset()
    num_updates = int(total_timesteps // (n_steps * num_envs))

    running_reward = np.zeros(num_envs, dtype=np.float32)
    episode_rewards = []

    for update in range(num_updates):
        rollout, obs, last_value = collect_rollout(envs, model, obs, device, n_steps)

        for t in range(n_steps):
            step_rewards = rollout["rewards"][t]    # shape: (num_envs,)
            step_dones = rollout["dones"][t]        # shape: (num_envs,)

            running_reward += step_rewards

            for i in range(num_envs):
                if step_dones[i]:
                    episode_rewards.append(running_reward[i])
                    running_reward[i] = 0.0  # reset for that env

        advantages, returns = compute_gae(
            torch.tensor(rollout['rewards'], dtype=torch.float32),
            torch.tensor(rollout['values'], dtype=torch.float32),
            torch.tensor(rollout['dones'], dtype=torch.float32),
            torch.tensor(last_value, dtype=torch.float32)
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

        if update % 100 == 0:
            print(f"Update {update}, Loss: {loss.item():.4f}, Episodes Collected: {len(episode_rewards)}")

    envs.close()
    print("Training completed!")
    print(f"Collected {len(episode_rewards)} total episodes.")

    plt.plot(episode_rewards)
    plt.xlabel("Episode")
    plt.ylabel("Total Reward")
    plt.title("Episode Returns over Time")
    plt.grid(True)
    plt.show()

if __name__ == '__main__':
    train("CartPole-v1", device='cuda' if torch.cuda.is_available() else 'cpu')
