import jax
import jax.numpy as jnp
import numpy as np
import matplotlib.pyplot as plt

import flax.linen as nn
from flax.core import FrozenDict
import optax
import gymnax
from gymnax.wrappers.purerl import FlattenObservationWrapper, LogWrapper


class ActorCriticNetwork(nn.Module):
    input_size: int
    action_dim: int

    @nn.compact
    def __call__(self, x):
        x = nn.Dense(64)(x)
        x = nn.relu(x)
        x = nn.Dense(64)(x)
        x = nn.relu(x)

        logits = nn.Dense(self.action_dim)(x)  # policy head
        value = nn.Dense(1)(x)                 # value head
        return logits, jnp.squeeze(value, axis=-1)

# Initialize the environment with batched reset and step functions.
def initialize_environment(config):
    base_env, env_cfg = gymnax.make(config["ENV_NAME"])
    wrapped_env = LogWrapper(FlattenObservationWrapper(base_env))

    def batched_reset(key_key):
        keys = jax.random.split(key_key, config["NUM_ENVS"])
        return jax.vmap(wrapped_env.reset, in_axes=(0, None))(keys, env_cfg)

    def batched_step(key_key, state, actions):
        keys = jax.random.split(key_key, config["NUM_ENVS"])
        return jax.vmap(wrapped_env.step, in_axes=(0, 0, 0, None))(
            keys, state, actions, env_cfg
        )

    return wrapped_env, env_cfg, batched_reset, batched_step

### ==== Sample Action from Logits ====
def sample_action(logits, key):
    action = jax.random.categorical(key, logits)
    log_probs = jax.nn.log_softmax(logits)
    logp = jax.vmap(lambda lp, a: lp[a])(log_probs, action)
    return action, logp

### ==== Categorical Entropy ====
def categorical_entropy(logits):
    probs = jax.nn.softmax(logits)
    log_probs = jax.nn.log_softmax(logits)
    return -jnp.sum(probs * log_probs, axis=-1)

### ==== GAE Advantage Calculation ====
def compute_gae_advantages(rewards, values, dones, last_value, gamma=0.99, lambda_=0.95):
    n_steps, num_envs = rewards.shape
    values_t_plus_1 = jnp.concatenate([values[1:], last_value[None]], axis=0)
    deltas = rewards + gamma * values_t_plus_1 * (1 - dones) - values

    def scan_fn(gae, t):
        rev_t = n_steps - 1 - t
        delta = deltas[rev_t]
        done = dones[rev_t]
        gae = delta + gamma * lambda_ * (1 - done) * gae
        return gae, gae

    _, advantages = jax.lax.scan(scan_fn, init=jnp.zeros_like(last_value), xs=jnp.arange(n_steps))
    advantages = jnp.flip(advantages, axis=0)
    returns = advantages + values
    return advantages, returns

### ==== Compute Loss ====
def compute_loss(logp, values, advantages, returns, entropy, value_coeff=0.5, entropy_coeff=0.01):
    logp = logp.reshape(-1)
    values = values.reshape(-1)
    advantages = advantages.reshape(-1)
    returns = returns.reshape(-1)
    entropy = entropy.reshape(-1)

    actor_loss = -jnp.mean(logp * advantages)
    critic_loss = jnp.mean((returns - values) ** 2)
    entropy_loss = -jnp.mean(entropy)

    return actor_loss + value_coeff * critic_loss + entropy_coeff * entropy_loss

### ==== Loss Wrapper ====
def loss_fn(params, rollout, last_value, gamma=0.99, lambda_=0.95, value_coeff=0.5, entropy_coeff=0.01):
    advantages, returns = compute_gae_advantages(
        rollout["reward"], rollout["value"], rollout["done"], last_value, gamma, lambda_
    )
    entropy = categorical_entropy(rollout["logits"])
    return compute_loss(
        rollout["logp"], rollout["value"], advantages, returns, entropy,
        value_coeff=value_coeff, entropy_coeff=entropy_coeff
    )

### ==== Collect Rollout With lax.scan ====
def collect_rollout_with_scan(actor_critic_apply, params, obs, env_state, key, n_steps, batched_step, batched_reset):
    def rollout_step(carry, _):
        obs, env_state, key = carry
        key, policy_key, step_key, reset_key = jax.random.split(key, 4)

        logits, value = actor_critic_apply(params, obs)
        action, logp = sample_action(logits, policy_key)
        next_obs, next_state, reward, done, info = batched_step(step_key, env_state, action)
        reset_obs, reset_state = batched_reset(reset_key)

        next_obs = jnp.where(done[:, None], reset_obs, next_obs)
        
        def select(new, reset):
            # Reshape done to have shape (num_envs, 1, 1, ..., 1) where the number of trailing ones equals new.ndim - 1.
            new_shape = new.shape
            # This will be just `done` if new is 1D, or add an extra dimension if new is 2D, etc.
            cond = jnp.reshape(done, (done.shape[0],) + (1,) * (new.ndim - 1))
            return jnp.where(cond, reset, new)
            
        next_state = jax.tree_map(select, next_state, reset_state)
        
        jax.debug.print(str(done))
        

        next_carry = (next_obs, next_state, key)
        rollout_data = {
            "obs": obs, "action": action, "reward": reward, "done": done,
            "value": value, "logp": logp, "logits": logits, "ep_return": info.get("episode_return", 0)
        }
        return next_carry, rollout_data

    init_carry = (obs, env_state, key)
    _, rollout = jax.lax.scan(rollout_step, init_carry, xs=None, length=n_steps)
    return rollout, key



def train_step(params, opt_state, rollout, last_value, optimizer):
    loss_value, grads = jax.value_and_grad(loss_fn)(params, rollout, last_value)
    updates, opt_state = optimizer.update(grads, opt_state, params)
    params = optax.apply_updates(params, updates)
    return params, opt_state, loss_value



def full_training_loop(config):
    # === Init Env and Model ===
    wrapped_env, env_cfg, batched_reset, batched_step = initialize_environment(config)
    obs_dim = wrapped_env.observation_space(env_cfg).shape[0]
    num_actions = wrapped_env.action_space(env_cfg).n

    model = ActorCriticNetwork(input_size=obs_dim, action_dim=num_actions)
    key = jax.random.PRNGKey(0)
    key, init_key, reset_key = jax.random.split(key, 3)

    dummy_obs = jnp.zeros((config["NUM_ENVS"], obs_dim))
    params = model.init(init_key, dummy_obs)
    optimizer = optax.adam(config["LEARNING_RATE"])
    opt_state = optimizer.init(params)

    obs, env_state = batched_reset(reset_key)

    total_updates = config["NUM_TIMESTEPS"] // (config["N_STEPS"] * config["NUM_ENVS"])

    jax.jit(train_step, static_argnames=["optimizer"])

    def train_loop_step(carry, _):
        params, opt_state, obs, env_state, key = carry
        key, rollout_key = jax.random.split(key)

        # Collect rollout
        rollout, key = collect_rollout_with_scan(
            model.apply, params, obs, env_state, rollout_key,
            config["N_STEPS"], batched_step, batched_reset
        )

        final_obs = rollout["obs"][-1]
        _, last_value = model.apply(params, final_obs)

        # Train step        
        params, opt_state, loss = train_step(params, opt_state, rollout, last_value, optimizer)

        # Carry forward last obs/state
        obs = rollout["obs"][-1]
        carry = (params, opt_state, obs, env_state, key)
        metrics = {"loss": loss}
        return carry, metrics

    # === Run Training with Scan ===
    init_carry = (params, opt_state, obs, env_state, key)
    (final_params, _, _, _, _), metrics = jax.lax.scan(train_loop_step, init_carry, xs=None, length=total_updates)

    return final_params, metrics


if __name__ == "__main__":
    config = {
        "ENV_NAME": "CartPole-v1",
        "NUM_TIMESTEPS": int(1e6),
        "N_STEPS": 5,
        "NUM_ENVS": 16,
        "LEARNING_RATE": 1e-3
    }

    params, metrics = full_training_loop(config)

    print("Training finished!")
    print("Final loss (last update):", metrics["loss"][-1])