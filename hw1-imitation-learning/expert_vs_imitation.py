"""Why does the imitation model match the expert so closely?

A follow-up to the notebook: plays the PPO expert and its imitation on the same 100 episodes
(seeds 1000-1099) and compares them episode by episode.
Run the notebook's Part A first: it saves expert_ppo.zip next to this file.
"""
import random

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from stable_baselines3 import PPO

torch.set_num_threads(1)
expert_model = PPO.load("expert_ppo", device="cpu")


def expert_probs(obs):
    """The expert's probability of each action, for a batch of states."""
    with torch.no_grad():
        return expert_model.policy.get_distribution(torch.as_tensor(obs)).distribution.probs.numpy()


def expert(obs):
    return int(expert_model.predict(obs, deterministic=True)[0])


def play(policy, seed, first_actions=()):
    """One episode. first_actions are replayed before the policy takes over."""
    env = gym.make("LunarLander-v3", max_episode_steps=1000)
    obs, _ = env.reset(seed=seed)
    states, actions, rewards, done = [], [], [], False
    while not done:
        t = len(actions)
        action = first_actions[t] if t < len(first_actions) else policy(obs)
        states.append(obs)
        actions.append(action)
        obs, reward, terminated, truncated, _ = env.step(action)
        rewards.append(reward)
        done = terminated or truncated
    return {"states": np.array(states), "actions": np.array(actions), "return": sum(rewards), "timeout": not terminated}


# 1. The same imitation model as in the notebook (parts B1 and B2)
demos = [play(expert, 2000 + i) for i in range(100)]
val_episodes = np.random.default_rng(42).permutation(100)[:20]
train = [demos[i] for i in range(100) if i not in val_episodes]
val = [demos[i] for i in val_episodes]
X, y = (torch.from_numpy(np.concatenate([d[k] for d in train])) for k in ("states", "actions"))
X_val, y_val = (torch.from_numpy(np.concatenate([d[k] for d in val])) for k in ("states", "actions"))
mean, std = torch.from_numpy(X.numpy().mean(axis=0)), torch.from_numpy(X.numpy().std(axis=0))

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
net = nn.Sequential(nn.Linear(8, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 4))
optimizer = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
loss_fn = nn.CrossEntropyLoss()
best_loss = float("inf")
for epoch in range(40):
    order = torch.randperm(len(X))
    for i in range(0, len(X), 256):
        batch = order[i:i + 256]
        optimizer.zero_grad()
        loss_fn(net((X[batch] - mean) / std), y[batch]).backward()
        optimizer.step()
    with torch.no_grad():
        val_loss = loss_fn(net((X_val - mean) / std), y_val).item()
    if val_loss < best_loss:
        best_loss, best_weights = val_loss, {k: v.clone() for k, v in net.state_dict().items()}
net.load_state_dict(best_weights)


def imitation(obs):
    with torch.no_grad():
        return int(net((torch.as_tensor(obs) - mean) / std).argmax())


# 2. The same 100 episodes for both policies
seeds = np.arange(1000, 1100)
E = [play(expert, int(s)) for s in seeds]
B = [play(imitation, int(s)) for s in seeds]
ret_e, ret_b = np.array([e["return"] for e in E]), np.array([b["return"] for b in B])
diff = ret_b - ret_e
print(f"mean return: expert {ret_e.mean():.1f}, imitation {ret_b.mean():.1f}, difference {diff.mean():+.2f}")
print(f"median difference {np.median(diff):+.2f}; within 5 points in {(abs(diff) <= 5).sum()} of 100 episodes")
big = abs(diff) > 50
print(f"episodes that differ by more than 50: {[(int(s), round(float(d), 1)) for s, d in zip(seeds[big], diff[big])]}")
print(f"without them: expert {ret_e[~big].mean():.1f}, imitation {ret_b[~big].mean():.1f}, difference {diff[~big].mean():+.2f}")
print(f"timeouts: expert {[int(s) for s, e in zip(seeds, E) if e['timeout']]}, "
      f"imitation {[int(s) for s, b in zip(seeds, B) if b['timeout']]}")

# 3. Where do they disagree? On the states the imitation visits, ask the expert what it would do
states = np.concatenate([b["states"] for b in B])
actions = np.concatenate([b["actions"] for b in B])
probs = expert_probs(states)
agree = probs.argmax(axis=1) == actions
top2 = np.sort(probs, axis=1)[:, -2:]
gap = top2[:, 1] - top2[:, 0]      # how much the expert prefers its first choice over its second
print(f"\nagreement on the imitation's own states: {agree.mean():.1%} of {len(states):,}")
print(f"expert's median gap between its two best actions: {np.median(gap[agree]):.3f} when they agree, "
      f"{np.median(gap[~agree]):.3f} when they disagree")
print(f"states with a gap below 0.02: {(gap < 0.02).mean():.0%} of all, {(gap[~agree] < 0.02).mean():.0%} of the disagreements")
contact = states[:, 6] + states[:, 7] > 0
print(f"agreement in the air {agree[~contact].mean():.1%}, touching the ground {agree[contact].mean():.1%}")

# 4. The timeouts: replay the expert until it is stuck, then let the imitation take over
print("\nthe expert's timeouts, at step 600:")
for s, e in zip(seeds, E):
    if e["timeout"]:
        x, tilt = e["states"][600][[0, 4]]
        p = expert_probs(e["states"][600:601])[0]
        handover = play(imitation, int(s), first_actions=e["actions"][:600])
        print(f"  seed {s}: x = {x:.2f}, tilt = {tilt:.3f}, P(nothing) = {p[0]:.3f}, P(right engine) = {p[3]:.3f}; "
              f"imitation takes over: {'also stuck' if handover['timeout'] else 'finishes'}")

# 5. Figure
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
axes[0].plot([120, 310], [120, 310], color="gray", linestyle="--", label="equal return")
axes[0].scatter(ret_e[~big], ret_b[~big], s=22, alpha=0.7)
axes[0].scatter(ret_e[big], ret_b[big], s=40, color="crimson", label="expert stuck, imitation not")
axes[0].set_xlabel("expert's return")
axes[0].set_ylabel("imitation's return")
axes[0].set_title("The same 100 episodes")
axes[0].legend()
bins = np.linspace(0, 0.3, 31)
for mask, label in [(agree, "agree"), (~agree, "disagree")]:
    axes[1].hist(gap[mask], bins=bins, weights=np.full(mask.sum(), 1 / mask.sum()), alpha=0.6, label=label)
axes[1].set_xlabel("expert's preference for its first choice over its second")
axes[1].set_ylabel("share of states")
axes[1].set_title("They disagree where the expert barely has a preference")
axes[1].legend()
plt.tight_layout()
plt.savefig("assets/expert_vs_imitation.png", dpi=130)
