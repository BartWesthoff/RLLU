import torch
import torch.optim as optim
import torch.nn.functional as F
import torch.nn as nn
import numpy as np
import gymnasium as gym
from torch.distributions.categorical import Categorical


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
    config = {
        "ENV_NAME": "CartPole-v1",
        "NUM_TIMESTEPS": int(1e6),
        "NUM_RUNS": 3,
        "N_STEPS": 5,
        "NUM_ENVS": 16,
        "LEARNING_RATE": 1e-3,
        "GAMMA": 0.99
    }

    trainer = Trainer(train_fn=train_ac, config=config)
    trainer.run()
    trainer.analyze_and_plot()
