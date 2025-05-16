
####################################################################################
#  HYPER PARAMETERS AC
####################################################################################
import torch
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
import gymnasium as gym
from torch.distributions.categorical import Categorical
import matplotlib.pyplot as plt
# Custom network class and training classes
from AC_network import ActorCriticNetwork
from AC_trainer import Trainer


# Collect rollout
def collect_rollout(envs, model, obs, device, n_steps=5):
    obs_buffer, actions, rewards, dones, values, logps = [], [], [], [], [], []
    episodic_rewards = []

    for _ in range(n_steps):
        # Get the model outputs and sample the next action
        obs_tensor = torch.tensor(obs, dtype=torch.float32).to(device)
        logits, value = model(obs_tensor)
        probs = Categorical(logits=logits)
        action = probs.sample()

        # Set a step in the env and check if done
        next_obs, reward, terminated, truncated, info = envs.step(action.cpu().numpy())
        done = np.logical_or(terminated, truncated)

        # Store values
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

    # Compute final value for last observation
    next_obs_tensor = torch.tensor(obs, dtype=torch.float32).to(device)
    _, last_value = model(next_obs_tensor)
    last_value = last_value.cpu().detach().numpy()

    # Return the collected data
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
    # Initialize the env and model
    envs = gym.make_vec(config['ENV_NAME'], num_envs=config['NUM_ENVS'], vectorization_mode="sync")
    obs_dim = envs.single_observation_space.shape[0]
    action_dim = envs.single_action_space.n

    # Initialize model and optimizer
    model = ActorCriticNetwork(obs_dim, action_dim).to(device)
    optimizer = optim.Adam(model.parameters(), lr=config['LEARNING_RATE'])

    obs, _ = envs.reset()
    num_updates = int(config['NUM_TIMESTEPS'] // (config['N_STEPS'] * config['NUM_ENVS']))

    running_reward = np.zeros(config['NUM_ENVS'], dtype=np.float32)
    episode_rewards = []
    losses = []

    for update in range(num_updates):
        '''(i) Sample data'''
        rollout, obs, _ = collect_rollout(envs, model, obs, device, config['N_STEPS'])

        # Collect rewards
        for t in range(config['N_STEPS']):
            step_rewards = rollout["rewards"][t]
            step_dones = rollout["dones"][t]
            running_reward += step_rewards

            for i in range(config['NUM_ENVS']):
                if step_dones[i]:
                    episode_rewards.append(running_reward[i])
                    running_reward[i] = 0.0

        # Compute returns (Q) for use directly in the actor loss
        rewards = torch.tensor(rollout['rewards'], dtype=torch.float32)
        dones = torch.tensor(rollout['dones'], dtype=torch.float32)
        values = torch.tensor(rollout['values'], dtype=torch.float32)

        returns = torch.zeros_like(rewards)
        discounted_return = torch.zeros(config['NUM_ENVS'])

        for t in reversed(range(config['N_STEPS'])):
            discounted_return = rewards[t] + config['GAMMA'] * discounted_return * (1 - dones[t])
            returns[t] = discounted_return

        # Calculate model predictions
        obs_tensor = torch.tensor(rollout['obs'].reshape(-1, obs_dim), dtype=torch.float32).to(device)
        logits, values_pred = model(obs_tensor)
        probs = Categorical(logits=logits)
        action_tensor = torch.tensor(rollout['actions'].flatten()).to(device)
        logps = probs.log_prob(action_tensor)
        entropy = probs.entropy().mean()

        values_pred = values_pred.view(-1)
        returns_flat = returns.flatten().to(device)

        '''(ii) Update policy network (actor) via gradient descent with policy loss'''
        # Actor loss: log π(a|s) * (return)
        actor_loss = -(logps * returns_flat.detach()).mean()

        '''(iii) Update value network (critic) via gradient descent with value loss'''
        # Critic loss: (V(s) - return)^2
        critic_loss = F.mse_loss(values_pred, returns_flat)

        loss = actor_loss + 0.5 * critic_loss - 0.01 * entropy

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        losses.append(loss.item())

        if update % 100 == 0:
            print(f"AC Update {update}, Loss: {loss.item():.4f}, Episodes: {len(episode_rewards)}")

    envs.close()
    print("AC Training completed!")
    print(f"Collected {len(episode_rewards)} total episodes.")

    return episode_rewards, losses

#######################################################################

def train_ac2(device='cpu'):
    # Initialize the env and model
    envs = gym.make_vec(config['ENV_NAME'], num_envs=config['NUM_ENVS'], vectorization_mode="sync")
    obs_dim = envs.single_observation_space.shape[0]
    action_dim = envs.single_action_space.n

    model = ActorCriticNetwork(obs_dim, action_dim).to(device)
    optimizer = optim.Adam(model.parameters(), lr=config['LEARNING_RATE'])

    obs, _ = envs.reset()
    num_updates = int(config['NUM_TIMESTEPS'] // (config['N_STEPS'] * config['NUM_ENVS']))
    steps_per_update = config['N_STEPS'] * config['NUM_ENVS']

    running_reward = np.zeros(config['NUM_ENVS'], dtype=np.float32)
    episode_rewards = []
    episode_timesteps = []
    losses = []
    loss_timesteps = []

    for update in range(num_updates):
        '''(i) Sample data'''
        rollout, obs, _ = collect_rollout(envs, model, obs, device, config['N_STEPS'])

        global_timestep = (update + 1) * steps_per_update

        # Collect rewards
        for t in range(config['N_STEPS']):
            step_rewards = rollout["rewards"][t]
            step_dones = rollout["dones"][t]
            running_reward += step_rewards

            for i in range(config['NUM_ENVS']):
                if step_dones[i]:
                    episode_rewards.append(running_reward[i])
                    episode_timesteps.append(global_timestep)
                    running_reward[i] = 0.0

        # Compute returns (Q)
        rewards = torch.tensor(rollout['rewards'], dtype=torch.float32)
        dones = torch.tensor(rollout['dones'], dtype=torch.float32)
        values = torch.tensor(rollout['values'], dtype=torch.float32)

        returns = torch.zeros_like(rewards)
        discounted_return = torch.zeros(config['NUM_ENVS'])

        for t in reversed(range(config['N_STEPS'])):
            discounted_return = rewards[t] + config['GAMMA'] * discounted_return * (1 - dones[t])
            returns[t] = discounted_return

        obs_tensor = torch.tensor(rollout['obs'].reshape(-1, obs_dim), dtype=torch.float32).to(device)
        logits, values_pred = model(obs_tensor)
        probs = Categorical(logits=logits)
        action_tensor = torch.tensor(rollout['actions'].flatten()).to(device)
        logps = probs.log_prob(action_tensor)
        entropy = probs.entropy().mean()

        values_pred = values_pred.view(-1)
        returns_flat = returns.flatten().to(device)

        # Actor loss
        actor_loss = -(logps * returns_flat.detach()).mean()

        # Critic loss
        critic_loss = F.mse_loss(values_pred, returns_flat)

        loss = actor_loss + 0.5 * critic_loss - 0.01 * entropy

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        losses.append(loss.item())
        loss_timesteps.append(global_timestep)

        if update % 100 == 0:
            print(f"AC Update {update}, Loss: {loss.item():.4f}, Episodes: {len(episode_rewards)}")

    envs.close()
    print("AC Training completed!")
    print(f"Collected {len(episode_rewards)} total episodes.")

    return episode_timesteps, episode_rewards, loss_timesteps, losses

#######################################################################
lr_array = [1e-3, 1e-4, 1e-5,2e-3, 2e-4, 2e-5]
import statsmodels.api as sm
import os

for lr in lr_array[:]:
    config = {
        "ENV_NAME": "CartPole-v1",
        "NUM_TIMESTEPS": int(1e6),
        "NUM_RUNS": 10,
        "N_STEPS": 5,
        "NUM_ENVS": 16,
        "LEARNING_RATE": lr,
        "GAMMA": 0.99
    }
    run_episode_timesteps = []
    run_episode_rewards = []

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    for run in range(config["NUM_RUNS"]):
        print(f"\nStarting Run {run + 1}")
        ep_ts, ep_rewards, ls_ts, ls = train_ac2(device=device)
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
    save_dir = "data/results/ac/"
    os.makedirs("data/results/ac", exist_ok=True)
    np.save(f"{save_dir}episode_timesteps_{lr}.npy", sorted_ep_ts)
    np.save(f"{save_dir}episode_rewards_{lr}.npy", sorted_ep_rewards)
    # save as npy
    np.save(f"{save_dir}smoothed_episode_timesteps_{lr}.npy", smoothed_ep_ts)
    np.save(f"{save_dir}smoothed_episode_rewards_{lr}.npy", smoothed_ep_rewards)



####################################################################################
#  HYPER PARAMETERS A2C
####################################################################################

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
lr_array = [1e-3, 1e-4, 1e-5,2e-3, 2e-4, 2e-5]
for lr in lr_array[1:]:
    config = {
        "ENV_NAME": "CartPole-v1",
        "NUM_TIMESTEPS": int(1e6),
        "NUM_RUNS": 5,
        "N_STEPS": 5,
        "NUM_ENVS": 16,
        "LEARNING_RATE": lr,
        "GAMMA": 0.99,
        "LAMBDA": 0.95
    }

    # Record timesteps and metrics for each run.
    run_episode_timesteps = []
    run_episode_rewards = []

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    for run in range(config["NUM_RUNS"]):
        print(f"\nStarting Run {run + 1} with Learning Rate: {lr}")
        ep_ts, ep_rewards, ls_ts, ls = train(device=device)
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
    # save as npy
    save_dir = "data/results/a2c"
    np.save(f"{save_dir}episode_timesteps_{lr}.npy", sorted_ep_ts)
    np.save(f"{save_dir}episode_rewards_{lr}.npy", sorted_ep_rewards)
    # save as npy
    np.save(f"{save_dir}smoothed_episode_timesteps_{lr}.npy", smoothed_ep_ts)
    np.save(f"{save_dir}smoothed_episode_rewards_{lr}.npy", smoothed_ep_rewards)


#######################################################################

np.save(f"{save_dir}episode_timesteps_{lr}.npy", sorted_ep_ts)
np.save(f"{save_dir}episode_rewards_{lr}.npy", sorted_ep_rewards)
# save as npy
np.save(f"{save_dir}smoothed_episode_timesteps_{lr}.npy", smoothed_ep_ts)
np.save(f"{save_dir}smoothed_episode_rewards_{lr}.npy", smoothed_ep_rewards)


####################################################################################
#  HYPER PARAMETERS REINFORCE
####################################################################################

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
        batch_trajectories, global_timesteps = collect_episode_trajectories(envs, model, device, config,
                                                                            global_timesteps)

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
            print(
                f"Total Timesteps: {global_timesteps}, Loss: {loss.item():.4f}, Episodes Collected: {len(episode_rewards)}")

    envs.close()
    print("Training completed!")
    print(f"Collected {len(episode_rewards)} episodes.")

    return episode_timesteps, episode_rewards

#######################################################################

lr_array = [1e-3, 1e-4, 1e-5,2e-3, 2e-4, 2e-5]
import statsmodels.api as sm
import os
for lr in lr_array[:]:
    config = {
        "ENV_NAME": "CartPole-v1",
        "NUM_TIMESTEPS": int(1e6),
        "NUM_RUNS": 10,
        "NUM_ENVS": 16,
        "LEARNING_RATE": lr,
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

    save_dir = "data/results/reinforce/"
    os.makedirs(save_dir, exist_ok=True)
    np.save(f"{save_dir}episode_timesteps_{lr}.npy", sorted_ep_ts)
    np.save(f"{save_dir}episode_rewards_{lr}.npy", sorted_ep_rewards)
    # save as npy
    np.save(f"{save_dir}smoothed_episode_timesteps_{lr}.npy", smoothed_ep_ts)
    np.save(f"{save_dir}smoothed_episode_rewards_{lr}.npy", smoothed_ep_rewards)

#######################################################################
#######################################################################



