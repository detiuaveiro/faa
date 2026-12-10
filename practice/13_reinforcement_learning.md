---
title: "Lab 13 — Reinforcement Learning, Built from Scratch"
---

# Overview

**Class 13 · Topic 10.** Lecture: `slides/13_reinforcement_learning.pdf`. Demo notebooks in `notebooks/13-reinforcement-learning/`: `01_tabular.ipynb`, `02_games_discrete.ipynb`, `03_mixed_spaces.ipynb`, `04_deep_rl.ipynb`, `05_neuroevolution.ipynb` and `06_continuous.ipynb`.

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

# Part D — Neuroevolution of a Tic-tac-toe Player

Implement `scores` (the 11-6-1 cell network, 79 weights) and `fitness` (the share of positions without an optimal move), then run the search.

1. Why is the exact lost share of the game tree a better number than the games played?

# Part E — Fitness Against Opponents, at Home

Evolve with the games lost against the tactician as fitness, then with `ttt_evo.Perfect` (the whole game tree), and judge both champions with `ttt.judge`.

1. Which positions does the first fitness never show to the agent?
