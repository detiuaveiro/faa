---
title: "Lab 13 — Reinforcement Learning, Built from Scratch"
---

# Overview

**Class 13 · Topic 10.** Lecture: `slides/13_reinforcement_learning.pdf`. Demo notebooks in `notebooks/13-reinforcement-learning/`: `01_tabular.ipynb`, `02_mixed_spaces.ipynb`, `03_deep_rl.ipynb`, `04_neuroevolution.ipynb` and `05_continuous.ipynb`.

**Notebook for this lab:** `notebooks/13-reinforcement-learning/lab13_reinforcement_learning.ipynb`, with helpers in `lab13_utils.py` (same folder, do not edit). Replace every `raise NotImplementedError`.

**Solution:** `solutions/lab13_reinforcement_learning_solution.ipynb`. Try every task yourself first.

**In class (60 minutes): Parts A to D.** **At home: Part E.**

| Part | Task | Compare with | Time |
|:--|:--|:--|:-:|
| A | Q-learning and SARSA updates | value iteration | 15 min |
| B | tile coding and the TD update | `faa.rl.tiles` | 20 min |
| C | DQN targets, discounted returns | a linear filter | 10 min |
| D | policy network, fitness, evolution | new starting states | 15 min |
| E | few or many training starts | test starts | home |

## Setup

```bash
cd faa
source venv/bin/activate        # see README: make venv, or pip install .
jupyter lab notebooks/13-reinforcement-learning/lab13_reinforcement_learning.ipynb
```

All worlds are simulated by the course package (`faa.rl`): no data files and no extra environment library.

# Part A — Q-Learning and SARSA

Implement `q_update` and `sarsa_update`: each returns the new value of one table entry.

1. Which of the two finds the shortest path, and which collects more reward while learning? Why?

# Part B — Tile Coding

Implement `features` (one active cell in each of 8 shifted grids) and `td_update`.

1. What can the car not learn with a single grid?

# Part C — Two Targets of Deep RL

Implement `dqn_target` and `discounted_returns`.

1. Why does the second transition of the example have a smaller target?

# Part D — Neuroevolution

Implement `policy` and `fitness` for the 49 weights, then run the search from an OBLESA population.

1. Why is the return on new starting states the number to report?

# Part E — Few or Many Starts, at Home

Evolve with 1 and with 10 training starts and test both on 50 new ones.

1. Is there a gap? Compare with the pendulum of `04_neuroevolution.ipynb`.
