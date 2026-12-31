# HW1: Imitation Learning on LunarLander

Train an expert with reinforcement learning, imitate it with supervised learning, and then ask: **how little data does imitation need, and which examples matter?**

📓 **Notebook:** [imitation_learning_lunar_lander.ipynb](imitation_learning_lunar_lander.ipynb)

<p align="center"><img src="assets/policies.gif" width="100%"></p>

| Part | What it does |
|------|--------------|
| A | Trains a **PPO** expert (Stable-Baselines3, 1M steps) |
| B1–B3 | Records 100 expert episodes and trains a network to imitate them (**behavioral cloning**) |
| B4 | Compares four ways of choosing training examples, at four dataset sizes |
| B5 | Trains the best possible agent on at most **100 state-action pairs** |

## Results

A return of 200 or more counts as solved. All policies play their most probable action.

| Policy | Training data | Mean return | Solved | Test episodes |
|--------|---------------|------------:|-------:|--------------:|
| PPO expert | 1M environment steps | 252.9 ± 27.0 | 97% | 100 |
| Imitation of our expert | 28,216 pairs | 255.5 ± 22.5 | 99% | 100 |
| **Final agent** | **100 pairs** | **282.0 ± 30.3** | **99%** | 200 |
| Reference: network trained on the full pool | 41,208 pairs | 284.9 ± 18.7 | 100% | 200 |

The last two rows learn from a pool recorded by the course staff's expert, which is stronger than ours (mean return 284.9). They were also tested on different seeds from the first two, so compare within each pair of rows. The ± is the standard deviation over episodes.

**Course competition:** the final agent ranked **4th of 27**, with a mean return of **283.8** on private seeds that we never saw.

## Why does the imitation match the expert?

The imitation scored 2.6 points higher than the expert it learned from. To see why, we compared them episode by episode on the same 100 seeds ([expert_vs_imitation.py](expert_vs_imitation.py), written after the submission).

<p align="center"><img src="assets/expert_vs_imitation.png" width="90%"></p>

- **They fly almost the same episodes.** The returns are within 5 points of each other in 86 of the 100 episodes, with a median difference of 0.2.
- **They disagree only where it hardly matters to the expert.** On the states the imitation visits, it picks the expert's action 97.8% of the time. In 97% of the disagreements, the expert's two best actions are less than 0.02 apart in probability; this is true of only 14% of all states.
- **Two episodes explain the higher score.** In seeds 1071 and 1096 the expert lands, then keeps switching between "do nothing" and the right engine until time runs out. The imitation finishes both, which gains about 120 points each. Without these two episodes the averages are 255.0 and 255.3.
- **The imitation did not fix this flaw, it copied it.** It gets stuck in the same way in seed 1094. When it takes over from the expert in the stuck position, it stays stuck in all three of the expert's timeouts. In the two episodes it finished, it had landed in a slightly different position.

So the imitation is as good as the expert, not better: the small advantage comes from two landings.

## Which examples matter?

The pool is very unbalanced: the two side engines are only 4.9% and 5.0% of the actions, and 29% of the rows are recorded when the lander already touches the ground.

We trained the same network with the same settings on examples chosen in four ways:

- **Random:** uniform rows.
- **Balanced random:** the same number of rows for each action.
- **Balanced k-means:** the same number for each action, spread over the state space with k-means medoids.
- **Balanced boundary:** like k-means, but only among rows close to the decision boundary of a network trained on the full training pool.

<p align="center"><img src="assets/dataset_size_vs_return.png" width="100%"></p>

With **100 pairs** (3 training runs, 100 episodes each; ± is over the runs):

| Selection | Mean return | Solved | Validation accuracy |
|-----------|------------:|-------:|--------------------:|
| Random | 87.8 ± 137.1 | 49.0% | 0.819 |
| Balanced random | 205.4 ± 49.1 | 65.7% | 0.759 |
| **Balanced k-means** | **279.9 ± 1.3** | **97.3%** | 0.870 |
| Balanced boundary | 279.7 ± 4.7 | 97.3% | 0.929 |

- **Selection matters when data is scarce.** At 100 pairs, balanced and diverse examples nearly match models trained on 2,000 pairs. At 2,000 pairs all four methods are equal.
- **Higher accuracy does not mean a better policy.** Balanced random has lower accuracy than random, but a much higher return. Random selection scores well on the common actions and misses the rare ones: it recognizes only 46% of the left-engine and 25% of the right-engine actions, and crashes in 43% of the episodes.

<p align="center"><img src="assets/per_action_recall.png" width="65%"></p>

## The final agent: 100 pairs

1. **Start** from boundary and k-means examples, with a quota for each action.
2. **Improve** the set by swapping in examples that a small network gets wrong, in place of redundant ones.
3. **Choose** among 9 candidate sets by flying them for 150 episodes on separate selection seeds.
4. **Train** an ensemble of 25 small networks (8 → 48 → 48 → 4, Tanh) from scratch on the 100 chosen pairs only.

What we learned on the selection seeds:

- **Flying the candidates was necessary.** One set scored higher on the pool than the chosen set, yet crashed in 26% of its episodes. The chosen set did not crash.
- **The activation function mattered most.** Tanh reached 283.1, ReLU 207.8 and SiLU 218.2. A possible reason is that Tanh is bounded and extrapolates less wildly outside the 100 points; we did not test this directly.
- **The ensemble added little.** A single network scored 282.6, against 283.1 for 25.

## Limitations

- The data study uses 3 training runs per point, so small differences between methods are not conclusive.
- The agent **trains** on 100 pairs, but **choosing** them used the whole pool and test flights in the simulator. The result shows how little data is enough to train on, not how little is enough overall.

## Running

The notebook needs two files from the course staff that are not in this repository: `pool.npz` (parts B4 and B5) and `self_eval.py` (the last cell). Parts A to B3 run without them. `expert_vs_imitation.py` needs only `expert_ppo.zip`, which Part A saves. Training the expert takes about 20 minutes on Colab.
