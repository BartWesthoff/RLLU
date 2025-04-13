import jax
import jax.numpy as jnp
import numpy as np
import matplotlib.pyplot as plt
import warnings

import flax.linen as nn
import flax
import optax
import gymnax
import flashbax as fbx
from flax.training.train_state import TrainState
from gymnax.wrappers.purerl import FlattenObservationWrapper, LogWrapper
import statsmodels.api as sm

warnings.filterwarnings("ignore", message="Setting max_size dynamically sets")

# Q-network definition with different hidden sizes and names.
class QAgent(nn.Module):
    num_actions: int
    network_size: int

    def setup(self):
        self.dense1 = nn.Dense(self.network_size * 2)
        self.dense2 = nn.Dense(self.network_size)
        self.out = nn.Dense(self.num_actions)

    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        x = self.dense1(x)
        x = nn.relu(x)
        x = self.dense2(x)
        x = nn.relu(x)
        return self.out(x)

# Custom training state with extra fields.
class AgentState(TrainState):
    target_params: flax.core.FrozenDict
    steps: int
    updates: int

# Data structure for one experience (transition).
@flax.struct.dataclass
class Transition:
    observation: jnp.ndarray
    action: jnp.ndarray
    reward: jnp.ndarray
    done: jnp.ndarray

# Initialize the environment with batched reset and step functions.
def initialize_environment(env_name: str, num_agents: int):
    base_env, env_cfg = gymnax.make(env_name)
    wrapped_env = LogWrapper(FlattenObservationWrapper(base_env))

    def batched_reset(key_key):
        keys = jax.random.split(key_key, num_agents)
        return jax.vmap(wrapped_env.reset, in_axes=(0, None))(keys, env_cfg)

    def batched_step(key_key, state, actions):
        keys = jax.random.split(key_key, num_agents)
        return jax.vmap(wrapped_env.step, in_axes=(0, 0, 0, None))(
            keys, state, actions, env_cfg
        )

    return wrapped_env, env_cfg, batched_reset, batched_step

# Set up and initialize the replay buffer.
def init_replay_buffer(config, init_obs, num_agents):
    buffer_obj = fbx.make_flat_buffer(
        max_length=config["BUFFER_SIZE"],
        min_length=config["BUFFER_BATCH_SIZE"],
        sample_batch_size=config["BUFFER_BATCH_SIZE"],
        add_sequences=True,
        add_batch_size=num_agents,
    )
    buffer_obj = buffer_obj.replace(
        init=jax.jit(buffer_obj.init),
        add=jax.jit(buffer_obj.add, donate_argnums=0),
        sample=jax.jit(buffer_obj.sample),
        can_sample=jax.jit(buffer_obj.can_sample),
    )
    dummy_entry = Transition(
        observation=init_obs[:, None, :],
        action=jnp.zeros((num_agents, 1), dtype=jnp.int32),
        reward=jnp.zeros((num_agents, 1), dtype=jnp.float32),
        done=jnp.zeros((num_agents, 1), dtype=jnp.bool_),
    )
    return buffer_obj, buffer_obj.init(dummy_entry)

# Epsilon-greedy action selection.
def select_action(key, model, params, observation, epsilon):
    q_vals = model.apply(params, observation)
    greedy = jnp.argmax(q_vals, axis=-1)
    key, key_rand, key_uniform = jax.random.split(key, 3)
    random_act = jax.random.randint(key_rand, shape=greedy.shape, minval=0, maxval=q_vals.shape[-1])
    use_random = jax.random.uniform(key_uniform, shape=greedy.shape) < epsilon
    chosen = jnp.where(use_random, random_act, greedy)
    return chosen, key

# Perform a learning update using a sampled batch from the replay buffer.
def perform_learning(agent_state, buf_state, buffer_obj, model, config, key):
    # Sample a batch from the replay buffer.
    batch = buffer_obj.sample(buf_state, key).experience
    next_q = model.apply(agent_state.target_params, batch.second.observation)
    best_next = jnp.max(next_q, axis=-1)
    target = batch.first.reward + config["GAMMA"] * (1.0 - batch.first.done.astype(jnp.float32)) * best_next

    def loss_fn(params):
        pred_q = model.apply(params, batch.first.observation)
        pred_selected = jnp.take_along_axis(
            pred_q, jnp.expand_dims(batch.first.action, axis=-1), axis=-1
        )
        pred_selected = jnp.squeeze(pred_selected, axis=-1)
        return jnp.mean((pred_selected - target) ** 2)

    loss, grad = jax.value_and_grad(loss_fn)(agent_state.params)
    agent_state = agent_state.apply_gradients(grads=grad)
    agent_state = agent_state.replace(updates=agent_state.updates + 1)
    return agent_state, loss

# Helper: Update the target network parameters.
def update_target_network(agent_state, config):
    new_target = optax.incremental_update(agent_state.params, agent_state.target_params, config["TAU"])
    return agent_state.replace(target_params=new_target)

# Single training iteration combining environment step, learning, and target update.
def train_iteration(carry, step_idx,
                    config, model, batched_step, num_agents, buffer_obj):
    agent_state, buf_state, env_state, last_obs, key, accum_reward = carry

    # Select actions using epsilon-greedy policy.
    actions, key = select_action(key, model, agent_state.params, last_obs, config["EPSILON"])
    key, step_key = jax.random.split(key)
    next_obs, new_env_state, reward, done, _ = batched_step(step_key, env_state, actions)
    
    # Accumulate rewards for ongoing episode.
    accum_reward += reward

    # Record the transition.
    new_record = Transition(
        observation=last_obs[:, None, :],
        action=actions[:, None],
        reward=reward[:, None],
        done=done[:, None],
    )
    buf_state = buffer_obj.add(buf_state, new_record)
    agent_state = agent_state.replace(steps=agent_state.steps + num_agents)

    logged_episode_rewards = jnp.where(done, accum_reward, 0.0)
    logged_episode_timesteps = jnp.where(done, agent_state.steps, 0)

    # Reset rewards for finished episodes.
    accum_reward = jnp.where(done, 0.0, accum_reward)

    # Learning update if conditions are met.
    key, learn_key = jax.random.split(key)
    should_learn = (buffer_obj.can_sample(buf_state) & 
                    (agent_state.steps > config["LEARNING_STARTS"]) & 
                    (agent_state.steps % config["TRAINING_INTERVAL"] == 0))
    agent_state, loss_val = jax.lax.cond(
        should_learn,
        lambda _: perform_learning(agent_state, buf_state, buffer_obj, model, config, learn_key),
        lambda _: (agent_state, 0.0),
        operand=None
    )

    # Periodically update the target network.
    agent_state = jax.lax.cond(
        agent_state.steps % config["TARGET_UPDATE_INTERVAL"] == 0,
        lambda s: update_target_network(s, config),
        lambda s: s,
        operand=agent_state
    )

    new_carry = (agent_state, buf_state, new_env_state, next_obs, key, accum_reward)
    outputs = {"reward": reward,
               "loss": loss_val,
               "episode_reward": logged_episode_rewards,
               "episode_timestep": logged_episode_timesteps}
    return new_carry, outputs

# Training loop for a single run.
def execute_training(config, seed: int = 0):
    num_agents = config["NUM_ENVS"]
    env, env_cfg, batched_reset, batched_step = initialize_environment(config["ENV_NAME"], num_agents)
    key = jax.random.PRNGKey(seed)
    key, reset_key = jax.random.split(key)
    init_obs, env_state = batched_reset(reset_key)

    buffer_obj, buf_state = init_replay_buffer(config, init_obs, num_agents)

    # Initialize QAgent model and training state.
    q_model = QAgent(num_actions=2, network_size=config["NETWORK_SIZE"]) 
    key, model_key = jax.random.split(key)
    dummy_input = jnp.zeros(init_obs.shape[1:])
    model_params = q_model.init(model_key, dummy_input)
    optimizer = optax.adam(config["LEARNING_RATE"])
    agent_state = AgentState.create(
        apply_fn=q_model.apply,
        params=model_params,
        target_params=model_params,
        tx=optimizer,
        steps=0,
        updates=0
    )

    total_iters = int((config["TOTAL_TIMESTEPS"] // num_agents))
    init_reward = jnp.zeros(num_agents)
    init_carry = (agent_state, buf_state, env_state, init_obs, key, init_reward)

    final_carry, log_data = jax.lax.scan(
        lambda carry, step_idx: train_iteration(carry, step_idx,
                                                config, q_model, batched_step,
                                                num_agents, buffer_obj),
        init_carry,
        jnp.arange(total_iters),
        None,
    )
    return final_carry, log_data

# Run multiple experiments and collect episode rewards and timesteps.
def run_experiments(config):
    if config is None:
        config = {
            "NUM_RUNS": 10,
            "NUM_ENVS": 50,
            "NETWORK_SIZE": 64,
            "BUFFER_SIZE": 2560,
            "BUFFER_BATCH_SIZE": 128,
            "TOTAL_TIMESTEPS": 100000,
            "EPSILON": 0.2,
            "LEARNING_STARTS": 1000,
            "TRAINING_INTERVAL": 10,
            "TARGET_UPDATE_INTERVAL": 500,
            "LEARNING_RATE": 1e-3,
            "GAMMA": 0.99,
            "TAU": 1.0,
            "ENV_NAME": "CartPole-v1",
        }

    all_episode_rewards = []
    all_episode_timesteps = []

    for run in range(config["NUM_RUNS"]):
        _, outputs = execute_training(config, seed=run)
        episode_rewards_np = np.asarray(outputs["episode_reward"]).flatten()
        episode_timesteps_np = np.asarray(outputs["episode_timestep"]).flatten()
        
        # Filter out zeros (non-terminal steps).
        valid_indices = episode_rewards_np != 0.0
        valid_rewards = episode_rewards_np[valid_indices]
        valid_timesteps = episode_timesteps_np[valid_indices]
        
        print(f"Run {run+1} completed with {len(valid_rewards)} episodes.")
        all_episode_rewards.append(valid_rewards)
        all_episode_timesteps.append(valid_timesteps)
    return all_episode_rewards, all_episode_timesteps

# Plot the smoothed results using LOWESS smoothing.
def plot_results(all_episode_rewards, all_episode_timesteps):
    # Concatenate episode timesteps and rewards across runs.
    all_timesteps = np.concatenate(all_episode_timesteps)
    all_rewards = np.concatenate(all_episode_rewards)
    # Sort by timesteps.
    sort_idx = np.argsort(all_timesteps)
    sorted_timesteps = all_timesteps[sort_idx]
    sorted_rewards = all_rewards[sort_idx]

    # Apply LOWESS smoothing.
    lowess_result = sm.nonparametric.lowess(sorted_rewards, sorted_timesteps, frac=0.1)
    smooth_timesteps = lowess_result[:, 0]
    smooth_rewards = lowess_result[:, 1]

    plt.figure(figsize=(8, 6))
    # plt.plot(sorted_timesteps, sorted_rewards, 'o', alpha=0.3, label="Raw Episode Data")
    plt.plot(smooth_timesteps, smooth_rewards, 'r-', linewidth=2, label="LOWESS Smoothed")
    plt.xlabel("Timesteps")
    plt.ylabel("Episode Reward")
    plt.title("Training Performance: Episode Rewards vs. Timesteps")
    plt.legend()
    plt.grid(True)
    plt.show()

def main():
    all_episode_rewards, all_episode_timesteps = run_experiments(None)
    plot_results(all_episode_rewards, all_episode_timesteps)

if __name__ == "__main__":
    main()
