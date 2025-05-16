# Policy Gradient Reinforcement Learning Algorithms (PyTorch)

This repository contains implementations of three core policy gradient reinforcement learning algorithms using PyTorch:

- **REINFORCE (Vanilla Policy Gradient)**
- **Actor-Critic (AC)**
- **Advantage Actor-Critic (A2C)**

Each script is runnable as a standalone experiment with a single command.

---

## 📜 Algorithm Summaries

### 🧠 REINFORCE (Vanilla Policy Gradient)

REINFORCE directly optimizes the expected return by estimating the policy gradient using Monte Carlo rollouts. It does **not use a value function**.

**Loss Function:**
\[
\mathcal{L}(\theta) = - \sum_t \log \pi_\theta(a_t | s_t) \cdot G_t
\]

**Pseudocode Summary:**
1. Sample trajectory using current policy  
2. Compute returns \( G_t \)  
3. Update policy using log-probabilities weighted by returns

---

### 🧠 Actor-Critic (AC)

Actor-Critic methods combine a policy network (actor) with a value function (critic). The critic estimates state values to help reduce the variance of the policy gradient.

**Actor Loss:**
\[
\mathcal{L}_{\text{actor}} = -\log \pi_\theta(a_t | s_t) \cdot G_t
\]

**Critic Loss:**
\[
\mathcal{L}_{\text{critic}} = (V_\phi(s_t) - G_t)^2
\]

**Total Loss:**
\[
\mathcal{L} = \mathcal{L}_{\text{actor}} + 0.5 \cdot \mathcal{L}_{\text{critic}} - \beta \mathcal{H}(\pi_\theta)
\]

📁 **File structure for AC**:
- `AC_pytorch.py`: main script to run Actor-Critic  
- `AC_trainer.py`: contains the training loop  
- `AC_network.py`: defines the policy and value networks

---

### 🧠 Advantage Actor-Critic (A2C)

A2C improves on AC by using the **advantage function** to reduce variance further.

**Advantage Estimate:**
\[
A_t = G_t - V_\phi(s_t)
\]

**Actor Loss:**
\[
\mathcal{L}_{\text{actor}} = -\log \pi_\theta(a_t | s_t) \cdot A_t
\]

**Critic Loss:**
\[
\mathcal{L}_{\text{critic}} = (V_\phi(s_t) - G_t)^2
\]

**Total Loss:**
\[
\mathcal{L} = \mathcal{L}_{\text{actor}} + 0.5 \cdot \mathcal{L}_{\text{critic}} - \beta \mathcal{H}(\pi_\theta)
\]

---

## 🚀 Quickstart

### 🧪 Run Each Algorithm

Make sure you have the necessary packages installed (see below). Then, you can run any of the following commands:
Be sure to run the hpo.py hyperparameter optimisation before running plot.py


```bash
# Run REINFORCE
python REINFORCE.py

# Run Actor-Critic
python AC_pytorch.py

# Run Advantage Actor-Critic
python A2C_pytorch.py

# Run DQN baseline (for comparison)
python DQN_baseline.py

# Run hyperparameter experiments for all three algorithms
python hpo.py

# Plot learning curve and learning rate comparisons
python plot.py
```
