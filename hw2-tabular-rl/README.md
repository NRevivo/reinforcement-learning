# HW2: Tabular RL on MiniGrid

Monte Carlo, SARSA and Q-learning written **from scratch** in Python and NumPy, and used to solve a puzzle whose full state space is far too large for a table.

📓 **Notebook:** [tabular_rl_minigrid.ipynb](tabular_rl_minigrid.ipynb)

<p align="center"><img src="assets/complex_env_agent.gif" width="80%"></p>

| Environment | Task | Possible states |
|-------------|------|----------------:|
| **KeyDoorEnv** | Pick up a key, open a door, reach the goal | 43,968 |
| **ComplexEnv** | Open two doors with one key, move a box out of the way, put a ball in it, reach the goal. The agent carries one object at a time | about 25 billion |

## Results

Success rate of the greedy policy on unseen episodes (3 training runs; ± is over the runs):

| Algorithm | KeyDoorEnv (2.5M steps) | ComplexEnv (3M steps) |
|-----------|------------------------:|----------------------:|
| Monte Carlo | 38.1% ± 1.7 | 0.0% |
| SARSA | 89.7% ± 1.3 | 87.0% ± 5.3 |
| **Q-learning** | **91.7% ± 0.9** | **94.2% ± 0.9** |

**Final agent:** one Q-learning run of up to 5M steps, chosen among 32 seeds. It solves **99.97%** of 10,000 validation episodes and 100% of the 1,000 public test episodes, in 65 steps on average. For comparison, the shortest solutions found by an A* search average 52.8 steps (on 50 episodes).

- **Monte Carlo** learns only from complete episodes. In ComplexEnv, the penalties of long failed episodes hide the small early rewards.
- **SARSA** learns the value of its own exploring policy, including its mistakes. That costs little in KeyDoorEnv and more in ComplexEnv.

## How a small table solves a huge puzzle

The state function ([state.py](state.py)) keeps only what the current subtask needs:

- **The current subtask**, and the one object or door it is about.
- **Where that target is, from the agent's point of view:** how far ahead and how far to the side, clipped to 2 or 3 cells.
- **What is directly around the agent**, so it does not walk into things.

This reduces about 25 billion states to 9,567. The agent's point of view turned out to be essential: with ordinary grid directions, success fell from 95.4% to 4.6%.

## What we learned

### The initial Q-value decides whether anything is learned

After one change to the rewards, success collapsed from about 99% to 0%. The agent was repeating an action that does nothing, such as picking up a wall, until the episode ended.

The reason: repeating a useless action forever is worth `-c / (1 - γ)`, where `c` is the penalty per step. Here that is −60. Q-learning lowers the value of such an action very slowly, so if it starts **above** the useful actions, the agent stays stuck on it. If everything starts **at** −60, the agent cannot tell the actions apart. The initial value has to lie in between:

| Initial Q-value | Success |
|----------------:|--------:|
| +10 | 0.0% |
| 0 | 27.0% ± 31.8 |
| **−15** | **95.4% ± 0.7** |
| −60 | 0.0% |

<p align="center"><img src="assets/initial_q_value.png" width="80%"></p>

### Rewards can teach the wrong thing

The course's example shaping for KeyDoorEnv paid a bonus each time the door opened. Trained with it, the agent never reached the goal: in one episode it opened and closed the door 193 times in 200 steps. Paying only for events that cannot be undone fixed this.

### One missing fact caused all the failures

Our best agent before the final version failed in 109 of 10,000 episodes. In **all 109**, it had dropped the key in front of the second door and blocked its own way back, and in none of the successful ones. Its state could not express this. Adding one value for it raised the average success over 8 training runs from 90.2% to 97.0%.

<p align="center"><img src="assets/final_agent.png" width="100%"></p>

## Limitations

- **The final agent is a selected run.** With the same settings, success over the 32 seeds averaged 96.4% and ranged from 81.0% to 99.95% (on 2,000 separate episodes). The 10,000 validation episodes include those used to select it.
- **The state is hand-designed** for this puzzle, so the result does not carry over to other tasks.
- The studies use 3 training runs per setting, and some settings vary a lot between runs.

## Running

The notebook is written for Google Colab (CPU) and takes about 80 minutes in full. The competition section also needs `self_eval.py` from the course staff, which is not in this repository.
