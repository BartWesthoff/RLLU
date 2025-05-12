# Reinforcement Learning with Hyperparameter Optimization

This project implements several reinforcement learning algorithms using PyTorch, along with hyperparameter optimization (HPO) over the learning rate (and more for PPO).

## Files Overview

| File                           | Description                                                                 |
|-------------------------------|-----------------------------------------------------------------------------|
| `A2C_pytorch_with_hpo.py`     | Trains A2C with hyperparameter optimization over learning rate.             |
| `AC_pytorch_with_hpo.py`      | Trains Advantage Actor-Critic (AC) with HPO on learning rate.               |
| `DQN_baseline_with_hpo.py`    | Trains DQN with HPO on learning rate.                                       |
| `PPO_pytorch_with_hpo.py`     | Trains PPO with HPO on learning rate, epsilon (`eps`), `n_steps`, `gamma`, and `gae_lambda`. |
| `REINFORCE_with_hpo.py`       | Trains REINFORCE with HPO on learning rate.                                 |
| `results.py`                  | Plots HPO results, compares methods, and prints mean episode rewards.       |
| `requirements.txt`            | Lists Python packages required to run the code.                             |

## How to Run

1. **Set up a virtual environment (recommended):**
```bash
   python -m venv venv
   source venv/bin/activate  # Windows: venv\Scripts\activate
```

2. **Install dependencies:**
```bash
    pip install -r requirements.txt
```

3. **Run a method with HPO**
Example (PPO):
```bash
    python PPO_pytorch_with_hpo.py
```

4. **Visualize and compare results**
```bash
    python results.py
```    
