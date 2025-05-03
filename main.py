import gymnasium as gym
import numpy as np
import torch
from ppo import Agent


def main():
    env = gym.make("CartPole-v1")
    obs_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n

    agent = Agent(
        n_actions=action_dim,
        input_dims=(obs_dim,),
        gamma=0.99,
        alpha=3e-4,
        gae_lambda=0.95,
        policy_clip=0.2,
        batch_size=1024,
        n_epochs=4
    )

    n_episodes = 2000
    N = 20 
    scores = []
    obs = env.reset()[0]
    score = 0
    step = 0

    for episode in range(n_episodes):
        done = False
        obs = env.reset()[0]
        score = 0

        while not done:
            action, prob, val = agent.choose_action(obs)
            obs_, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            agent.remember(obs, action, prob, val, reward, done)
            score += reward
            obs = obs_
            step += 1

            if step % N == 0:
                agent.learn()

        scores.append(score)
        avg_score = np.mean(scores[-100:])
        if episode % 100 == 0:
            print(f"Episode {episode}, Score: {score:.2f}, AvgScore: {avg_score:.2f}")
    env.close()

if __name__ == "__main__":
    main()