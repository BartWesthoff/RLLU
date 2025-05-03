import os
import gc
import torch
import warnings
import numpy as np
import torch.nn as nn
import gymnasium as gym
# Clear any existing CUDA cache
gc.collect()
torch.cuda.empty_cache()
os.environ['CUDA_LAUNCH_BLOCKING'] = '1'
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Setting seed
seed = 2024
np.random.seed(seed)
torch.manual_seed(seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

weights_path = './final_weights.pt'
num_train_episodes = 400
num_test_episodes = 3
discount_factor = 0.99 # gamma
learning_rate = 1e-3
patience = 50
solved_threshold = 475
NUM_ENVS = 2
max_episode_reward = 500


env = gym.make_vec("CartPole-v1", num_envs=NUM_ENVS, vectorization_mode="async")
env.action_space.seed(seed)
warnings.filterwarnings("ignore", category=UserWarning)

class PolicyNetwork(nn.Module):
    def __init__(self, input_size, output_size):
        super().__init__()
        self.FC = nn.Sequential(
            nn.Linear(input_size, 64),
            nn.ReLU(),
            nn.Linear(64, 64), # 32,64 werkte niet helemaal lekker de rewards waren best wel laag
            nn.ReLU(),
            nn.Linear(64, output_size),
            nn.Softmax(dim=-1)
        )

    def forward(self, x):
        return self.FC(x)

def preprocess_state(state):
    return torch.tensor(state, dtype=torch.float32, device=device)

def compute_returns(rewards):
    t_steps = np.arange(len(rewards))
    r = rewards * discount_factor ** t_steps
    # https://stats.stackexchange.com/questions/619739/reinforce-implementation-should-we-multiply-g-t-by-gammat for het report
    returns = np.cumsum(r[::-1])[::-1] / discount_factor ** t_steps
    n_returns = (returns - np.mean(returns)) / (np.std(returns) + 1e-8) # normalization hielp erg
    return n_returns

def compute_loss(log_probs, returns):
    return torch.stack([-log_prob * R for log_prob, R in zip(log_probs, returns)]).sum()

policy = PolicyNetwork(input_size=4, output_size=2).to(device)
# adam werd in de les genoemd, ik weet alleen niet meer of dat specifiek voor deze assignment was (les 28 maart)
optimizer = torch.optim.Adam(policy.parameters(), lr=learning_rate)
moving_avg_rewards = []

for episode in range(1, num_train_episodes + 1):
    states, _ = env.reset(seed=seed)
    # init
    log_probs_per_env = [[] for _ in range(NUM_ENVS)]
    rewards_per_env = [[] for _ in range(NUM_ENVS)]
    dones = np.array([False] * NUM_ENVS)
    truncs = np.array([False] * NUM_ENVS)
    episode_rewards = np.zeros(NUM_ENVS)

    while not np.all(dones | truncs):
        state_tensor = preprocess_state(states)
        action_probs = policy(state_tensor)
        dist = torch.distributions.Categorical(action_probs)
        actions = dist.sample()
        log_probs = dist.log_prob(actions)

        next_states, rewards, dones, truncs, _ = env.step(actions.cpu().numpy())

        for i in range(NUM_ENVS):
            if not (dones[i] or truncs[i]):
                # Adjust reward to avoid going over 500
                remaining = max_episode_reward - episode_rewards[i]
                adjusted_reward = min(rewards[i], remaining)
                episode_rewards[i] += adjusted_reward

                if episode_rewards[i] >= max_episode_reward:
                    dones[i] = True

                log_probs_per_env[i].append(log_probs[i])
                rewards_per_env[i].append(adjusted_reward)

        states = next_states

    # After all envs finish
    total_loss = 0
    for i in range(NUM_ENVS):
        if len(rewards_per_env[i]) == 0:
            continue

        returns = compute_returns(np.array(rewards_per_env[i]))
        loss = compute_loss(log_probs_per_env[i], returns)
        total_loss += loss

        total_reward = sum(rewards_per_env[i])
        moving_avg_rewards.append(total_reward)

        if len(moving_avg_rewards) >= patience:
            avg_reward = np.mean(moving_avg_rewards[-patience:])
            print(f"Episode {episode}, Env {i}, Reward: {total_reward}, Moving Avg: {avg_reward:.2f}")
            if avg_reward >= solved_threshold:
                print("Environment solved! Stopping early.")
                torch.save(policy.state_dict(), weights_path)
                break
        else:
            print(f"Episode {episode}, Env {i}, Reward: {total_reward}")

    if total_loss != 0:
        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step()

torch.save(policy.state_dict(), weights_path)


policy.eval()
with torch.no_grad():
    for episode in range(1, num_test_episodes + 1):
        states, _ = env.reset(seed=seed)
        episode_rewards = np.zeros(NUM_ENVS)
        dones = np.array([False] * NUM_ENVS)
        truncs = np.array([False] * NUM_ENVS)

        while not np.all(dones | truncs):
            state_tensor = preprocess_state(states)
            action_probs = policy(state_tensor)
            actions = torch.argmax(action_probs, dim=-1)
            states, rewards, dones, truncs, _ = env.step(actions.cpu().numpy())

            for i in range(NUM_ENVS):
                if not (dones[i] or truncs[i]):
                    remaining = max_episode_reward - episode_rewards[i]
                    adjusted_reward = min(rewards[i], remaining)
                    episode_rewards[i] += adjusted_reward

                    if episode_rewards[i] >= max_episode_reward:
                        dones[i] = True

        for i in range(NUM_ENVS):
            print(f"[TEST] Episode {episode}, Env {i}, Reward: {episode_rewards[i]}")