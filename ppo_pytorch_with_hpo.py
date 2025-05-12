import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import gymnasium as gym
from torch.distributions import Categorical
import statsmodels.api as sm
from ppo_trainer import Trainer
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d

class ActorCritic(nn.Module):
    def __init__(self, input_dims, n_actions):
        super().__init__()
        self.actor = nn.Sequential(
            nn.Linear(input_dims, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, n_actions),
            nn.Softmax(dim=-1)
        )
        self.critic = nn.Sequential(
            nn.Linear(input_dims, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, 1)
        )

    def forward(self, state):
        dist = Categorical(self.actor(state))
        value = self.critic(state).squeeze(-1)
        return dist, value


class PPOAgent:
    def __init__(self, input_dims, n_actions, lr, gamma, gae_lambda, clip_eps):
        self.model = ActorCritic(input_dims, n_actions)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_eps = clip_eps

    def act(self, obs):
        with torch.no_grad():
            dist, value = self.model(obs)
            action = dist.sample()
            return action, dist.log_prob(action), dist.entropy(), value

    def evaluate(self, obs, actions):
        dist, values = self.model(obs)
        log_probs = dist.log_prob(actions)
        entropy = dist.entropy()
        return log_probs, entropy, values.squeeze(-1)

    def learn(self, obs, actions, old_log_probs, returns, advantages):
        log_probs, entropy, values = self.evaluate(obs, actions)
        ratio = (log_probs - old_log_probs).exp()
        surr1 = ratio * advantages
        surr2 = torch.clamp(ratio, 1 - self.clip_eps, 1 + self.clip_eps) * advantages
        actor_loss = -torch.min(surr1, surr2).mean()
        critic_loss = F.mse_loss(values, returns)
        loss = actor_loss + 0.5 * critic_loss - 0.01 * entropy.mean()

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        return loss.item()


def collect_rollout(envs, agent, obs, device, n_steps=5):
    obs_buffer, actions, rewards, dones, values, logps = [], [], [], [], [], []
    episodic_rewards = []

    for _ in range(n_steps):
        obs_tensor = torch.tensor(np.array(obs), dtype=torch.float32).to(device)
        action, log_prob, _, value = agent.act(obs_tensor)

        next_obs, reward, terminated, truncated, info = envs.step(action.cpu().numpy())
        done = np.logical_or(terminated, truncated)

        obs_buffer.append(obs)
        actions.append(action.cpu().numpy())
        rewards.append(reward)
        dones.append(done)
        values.append(value.cpu().numpy())
        logps.append(log_prob.cpu().numpy())

        for item in info.get('final_info', []):
            if item is not None and 'episode' in item:
                episodic_rewards.append(item['episode']['r'])

        obs = next_obs

    next_obs_tensor = torch.tensor(np.array(obs), dtype=torch.float32).to(device)
    _, _, _, last_value = agent.act(next_obs_tensor)
    last_value = last_value.cpu().numpy()

    rollout = {
        'obs': np.array(obs_buffer),
        'actions': np.array(actions),
        'rewards': np.array(rewards),
        'dones': np.array(dones),
        'values': np.array(values),
        'logps': np.array(logps),
        'episodic_rewards': episodic_rewards,
        'last_value': last_value
    }

    return rollout, obs


def train_ppo(device='cpu', config=None):
    envs = gym.make_vec(config['ENV_NAME'], num_envs=config['NUM_ENVS'], vectorization_mode="sync")
    obs_dim = envs.single_observation_space.shape[0]
    action_dim = envs.single_action_space.n

    agent = PPOAgent(obs_dim, action_dim, config['LEARNING_RATE'], config['GAMMA'], config['GAE_LAMBDA'], config['CLIP_EPS'])
    agent.model.to(device)

    obs, _ = envs.reset()
    num_updates = int(config['NUM_TIMESTEPS'] // (config['N_STEPS'] * config['NUM_ENVS']))

    running_reward = np.zeros(config['NUM_ENVS'], dtype=np.float32)
    episode_rewards = []
    episode_timesteps = []

    losses = []
    loss_timesteps = []

    total_timesteps = 0

    for update in range(num_updates):
        rollout, obs = collect_rollout(envs, agent, obs, device, config['N_STEPS'])
        total_timesteps += config['N_STEPS'] * config['NUM_ENVS']

        for t in range(config['N_STEPS']):
            running_reward += rollout['rewards'][t]
            for i in range(config['NUM_ENVS']):
                if rollout['dones'][t][i]:
                    episode_rewards.append(running_reward[i])
                    episode_timesteps.append(total_timesteps)
                    running_reward[i] = 0.0

        rewards = torch.tensor(rollout['rewards'], dtype=torch.float32)
        dones = torch.tensor(rollout['dones'], dtype=torch.float32)
        values = torch.tensor(rollout['values'], dtype=torch.float32)
        last_value = torch.tensor(rollout['last_value'], dtype=torch.float32).unsqueeze(0)
        values = torch.cat((values, last_value), dim=0)

        advantages = torch.zeros_like(rewards)
        gae = torch.zeros(config['NUM_ENVS'])
        for t in reversed(range(config['N_STEPS'])):
            delta = rewards[t] + config['GAMMA'] * values[t + 1] * (1 - dones[t]) - values[t]
            gae = delta + config['GAMMA'] * config['GAE_LAMBDA'] * (1 - dones[t]) * gae
            advantages[t] = gae

        returns = advantages + values[:-1]

        obs_tensor = torch.tensor(rollout['obs'].reshape(-1, obs_dim), dtype=torch.float32).to(device)
        actions_tensor = torch.tensor(rollout['actions'].flatten()).to(device)
        old_logps_tensor = torch.tensor(rollout['logps'].flatten(), dtype=torch.float32).to(device)
        advantages = advantages.flatten().to(device)
        returns = returns.flatten().to(device)

        loss = agent.learn(obs_tensor, actions_tensor, old_logps_tensor, returns, advantages)
        losses.append(loss)
        loss_timesteps.append(total_timesteps)

        if update % 100 == 0:
            print(f"PPO Update {update}, Loss: {loss:.4f}, Episodes: {len(episode_rewards)}")

    envs.close()
    print("PPO Training completed!")
    print(f"Collected {len(episode_rewards)} total episodes.")

    return episode_timesteps, episode_rewards, loss_timesteps, losses

def plot_all_learning_rates(lrs, save_dir="data/results/ppo/", show_std=False, ratio_std=1):
    plt.figure(figsize=(14, 7))
    
    for lr in lrs:
        try:
            x = np.load(f"{save_dir}x_common_{lr}.npy")
            lowess_mean = np.load(f"{save_dir}lowess_mean_{lr}.npy")
            
            plt.plot(x, lowess_mean, label=f"LR={lr}", linewidth=2)
            
            if show_std:
                mean = np.load(f"{save_dir}lowess_mean_{lr}.npy")
                std = (np.load(f"{save_dir}lowess_upper_{lr}.npy") - mean)
                half_std = ratio_std * std
                lowess_upper = mean + half_std
                lowess_lower = mean - half_std
                plt.fill_between(x, lowess_lower, lowess_upper, alpha=0.15)
        
        except FileNotFoundError:
            print(f"[WARNING] Data for LR={lr} not found. Skipping.")
    
    plt.xlabel("Timesteps")
    plt.ylabel("Episode Return")
    plt.title("PPO: Learning Rate Comparison")
    plt.grid(True)
    plt.legend(title="Learning Rates")
    plt.tight_layout()
    plt.savefig(f"{save_dir}ppo_lr_comparison.png")
    plt.show()


if __name__ == '__main__':
    hpo_map = {
        'lr': ([4e-4], 'LEARNING_RATE'),
        'eps': ([0.1,0.15,0.2,0.25], 'CLIP_EPS'),
        'n_steps': ([5, 10, 15, 20], 'N_STEPS'),
        'gamma': ([0.7, 0.8, 0.9, 0.99], 'GAMMA'),
        'gae': ([0.85, 0.9, 0.95, 0.99], 'GAE_LAMBDA')
    }
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    for hpo in hpo_map.keys():
        save_dir = f"data/hpo/{hpo}/"
        os.makedirs(save_dir, exist_ok=True)
    
        for hp in hpo_map[hpo][0]:        
            print(f"\n==== Training for {hpo}={hp} ====")
            # Default
            config = {
                "ENV_NAME": "CartPole-v1",
                "NUM_TIMESTEPS": int(1e6),  
                "NUM_RUNS": 3,
                "N_STEPS": 15,
                "NUM_ENVS": 16,
                "LEARNING_RATE": 7e-4,
                "GAMMA": 0.99,
                "GAE_LAMBDA": 0.99,
                "CLIP_EPS": 0.1
            }
            config[hpo_map[hpo][1]] = hp

            run_episode_timesteps = []
            run_episode_rewards = []

            for run in range(config["NUM_RUNS"]):
                print(f"Run {run + 1}")
                ep_ts, ep_rewards, _, _ = train_ppo(device=device, config=config)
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
            np.save(f"{save_dir}x_common_{hp}.npy", x_common)
            np.save(f"{save_dir}interpolated_rewards_{hp}.npy", interpolated_array)
            np.save(f"{save_dir}mean_rewards_{hp}.npy", mean_rewards)
            np.save(f"{save_dir}std_rewards_{hp}.npy", std_rewards)
            np.save(f"{save_dir}lowess_mean_{hp}.npy", lowess_mean)
            np.save(f"{save_dir}lowess_upper_{hp}.npy", lowess_upper)
            np.save(f"{save_dir}lowess_lower_{hp}.npy", lowess_lower)

            print(f"Saved results for {hpo_map[hpo][1]}={hp}")


