import torch
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
import gymnasium as gym
from torch.distributions.categorical import Categorical

from ppo_trainer import Trainer
from ppo import Agent  # PPO agent defined externally

# PPO rollout collection

def collect_ppo_rollout(envs, agent, obs, n_steps):
    episodic_rewards = []
    num_envs = len(obs)
    running_rewards = np.zeros(num_envs)

    for _ in range(n_steps):
        actions = []
        logps = []
        vals = []

        for i in range(num_envs):
            action, prob, val = agent.choose_action(obs[i])
            actions.append(action)
            logps.append(prob)
            vals.append(val)

        next_obs, reward, terminated, truncated, info = envs.step(actions)
        done = np.logical_or(terminated, truncated)

        for i in range(num_envs):
            agent.remember(obs[i], actions[i], logps[i], vals[i], reward[i], done[i])
            running_rewards[i] += reward[i]
            if done[i]:
                episodic_rewards.append(running_rewards[i])
                running_rewards[i] = 0

        obs = next_obs

    return obs, episodic_rewards

def train_ppo(device='cpu', config=None):
    if config is None:
        print("No config provided, using default values.")
        # Default configuration
        config = {
            "ENV_NAME": "CartPole-v1",
            "NUM_TIMESTEPS": int(1e6),
            "NUM_ENVS": 4,
            "N_STEPS": 5,
            "LEARNING_RATE": 3e-4,
            "GAMMA": 0.99,
            "LAMBDA": 0.95,
            "POLICY_CLIP": 0.2,
            "BATCH_SIZE": 64,
            "EPOCHS": 4
        }

    envs = gym.make_vec(config['ENV_NAME'], num_envs=config['NUM_ENVS'], vectorization_mode="sync")
    obs_dim = envs.single_observation_space.shape[0]
    action_dim = envs.single_action_space.n

    agent = Agent(
        n_actions=action_dim,
        input_dims=(obs_dim,),
        gamma=config['GAMMA'],
        alpha=config['LEARNING_RATE'],
        gae_lambda=config['LAMBDA'],
        policy_clip=config['POLICY_CLIP'],
        batch_size=config['BATCH_SIZE'],
        n_epochs=config['EPOCHS'],
        device=device
    )

    obs, _ = envs.reset()
    num_updates = int(config['NUM_TIMESTEPS'] // (config['N_STEPS'] * config['NUM_ENVS']))

    episode_rewards = []
    losses = []  # Optional: You can track losses inside Agent.learn()

    for update in range(num_updates):
        obs, rewards = collect_ppo_rollout(envs, agent, obs, config['N_STEPS'])
        agent.learn()

        episode_rewards.extend(rewards)

        if update % 100 == 0:
            print(f"PPO Update {update}, Episodes: {len(episode_rewards)}")

    envs.close()
    print("PPO Training completed!")
    print(f"Collected {len(episode_rewards)} total episodes.")

    return episode_rewards, losses


if __name__ == '__main__':
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = {
        "ENV_NAME": "CartPole-v1",
        "NUM_TIMESTEPS": int(1e6),
        "NUM_RUNS": 1,
        "N_STEPS": 5,
        "NUM_ENVS": 4,
        "LEARNING_RATE": 3e-4,
        "GAMMA": 0.99,
        "LAMBDA": 0.95,
        "POLICY_CLIP": 0.2,
        "BATCH_SIZE": 64,
        "EPOCHS": 2,
        "DEVICE": device
    }

    trainer = Trainer(train_fn=train_ppo, config=config)
    trainer.run()
    trainer.analyze_and_plot()