# Reinforcement Learning

Coursework from a graduate course on **Reinforcement Learning** (M.Sc., 2027 A).

| # | Project | Methods | Highlights |
|---|---------|---------|------------|
| 1 | [Imitation Learning on LunarLander](hw1-imitation-learning/) | PPO expert, behavioral cloning, dataset selection (k-means medoids, decision-boundary margins) | An agent trained on only **100 state-action pairs** averages a return of **282** and solves 99% of 200 unseen episodes; **ranked 4th of 27** in the course competition |

<p align="center">
  <img src="hw1-imitation-learning/assets/policies.gif" width="100%"><br>
  <em>HW1: one episode each of a random policy, the PPO expert, a network that imitates it, and the agent trained on 100 pairs.</em>
</p>

## Repository structure

```
.
├── hw1-imitation-learning/
│   ├── imitation_learning_lunar_lander.ipynb   # expert, imitation, data study and final agent
│   └── assets/                                 # result figures used in the README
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

HW1 was done in pairs. The notebook template, its helper functions and the demonstration pool were provided by the course staff.

**AI usage:** the course allowed AI tools with disclosure. For HW1 we used Google Antigravity (Gemini) for implementation and debugging, for structuring the ablation experiments, and for editing the report.
