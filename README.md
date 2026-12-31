# Reinforcement Learning

Coursework from a graduate course on **Reinforcement Learning** (M.Sc., 2027 A).

| # | Project | Methods | Highlights |
|---|---------|---------|------------|
| 1 | [Imitation Learning on LunarLander](hw1-imitation-learning/) | PPO expert, behavioral cloning, dataset selection (k-means medoids, decision-boundary margins) | An agent trained on only **100 state-action pairs** averages a return of **282** and solves 99% of 200 unseen episodes; **ranked 4th of 27** in the course competition |
| 2 | [Tabular RL on MiniGrid](hw2-tabular-rl/) | Monte Carlo, SARSA and Q-learning from scratch, state abstraction, reward shaping | A Q-table with **9,567 states** solves a three-room puzzle that has about 25 billion, in **99.97%** of 10,000 unseen episodes |

<p align="center">
  <img src="hw1-imitation-learning/assets/policies.gif" width="100%"><br>
  <em>HW1: one episode each of a random policy, the PPO expert, a network that imitates it, and the agent trained on 100 pairs.</em>
</p>

<p align="center">
  <img src="hw2-tabular-rl/assets/complex_env_agent.gif" width="70%"><br>
  <em>HW2: a Q-learning agent opens two doors with one key, puts the ball in the box and reaches the goal.</em>
</p>

## Repository structure

```
.
├── hw1-imitation-learning/
│   ├── imitation_learning_lunar_lander.ipynb   # expert, imitation, data study and final agent
│   ├── expert_vs_imitation.py                  # follow-up: why the imitation matches the expert
│   └── assets/                                 # result figures used in the README
├── hw2-tabular-rl/
│   ├── tabular_rl_minigrid.ipynb               # algorithms, studies and final agent
│   ├── state.py                                # state abstraction of the final agent
│   └── assets/
└── requirements.txt
```

Notebooks are committed **fully executed**, so the plots and metrics can be viewed on GitHub without re-running anything.

## Running the notebooks

The notebooks run on Google Colab or locally with Python 3.11 to 3.13. A GPU is optional.

```bash
pip install -r requirements.txt
jupyter notebook
```

## Credits

The assignments were done in pairs. The notebook templates, the environments and helper functions in them, and the demonstration pool of HW1 were provided by the course staff.

**AI usage:** the course allowed AI tools with disclosure.
- **HW1:** Google Antigravity (Gemini), for implementation and debugging, for structuring the ablation experiments, and for editing the report. Claude, for the follow-up analysis in `expert_vs_imitation.py`.
- **HW2:** Claude and Gemini. Claude for implementation, debugging, iterating on the reward shaping and hyperparameters, and drafting text; Gemini for reviewing the work and polishing the wording.
