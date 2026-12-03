---
title: Fundamentos de Aprendizagem Automática
subtitle: "Class 13 — Reinforcement Learning: Discrete and Continuous Worlds"
bibliography: "references.bib"
suppress-bibliography: true
toc: true
toc-depth: 1
section-titles: false
themeoptions:
  - sectionpage=none
  - numbering=fraction
  - progressbar=frametitle
---

# The Problem

## Roadmap of the Class

```{=latex}
\begin{center}
\begin{tikzpicture}[font=\scriptsize]
  \node[fillbox=cblue, text width=2.9cm] (a) at (0,1.3) {1. the problem: MDP, return};
  \node[fillbox=cblue, text width=2.9cm] (b) at (3.5,1.3) {2. tables: value iteration, Q, SARSA};
  \node[fillbox=cgreen, text width=2.9cm] (c) at (7,1.3) {3. one continuous space: bins, tiles};
  \node[fillbox=corange, text width=2.9cm] (d) at (7,0) {4. networks: DQN, policy gradient, actor-critic};
  \node[fillbox=cred, text width=2.9cm] (e) at (3.5,0) {5. neuroevolution};
  \node[fillbox=cgray, text width=2.9cm] (f) at (0,0) {6. choosing and reporting};
  \draw[flow] (a)--(b); \draw[flow] (b)--(c); \draw[flow] (c)--(d); \draw[flow] (d)--(e); \draw[flow] (e)--(f);
\end{tikzpicture}
\end{center}
```

* Each step removes one assumption of the previous one

## Learning from Consequences

So far every example came with its answer (supervised) or with no answer at all (unsupervised).

```{=latex}
\begin{center}
\begin{tikzpicture}[font=\scriptsize, node distance=4mm]
  \node[fillbox=cblue, text width=3.0cm] (a) {\textbf{supervised}\\ a teacher says the right answer};
  \node[fillbox=cgray, text width=3.0cm, right=of a] (b) {\textbf{unsupervised}\\ nobody says anything};
  \node[fillbox=corange, text width=3.0cm, right=of b] (c) {\textbf{reinforcement}\\ a critic gives a score, later};
\end{tikzpicture}
\end{center}
```

* **Analogy**: training a dog: no muscle-by-muscle instructions, only treats
* Three new difficulties: delayed score, own data, exploration

## Terminology

| term | meaning | cart-pole example |
|:--------------|:------------------------------------|:-----------------------------------|
| state $s$ | what the agent observes | position, angle and their speeds |
| action $a$ | what it can do | push left or right |
| reward $r$ | the score of one step | $+1$ while the pole is up |
| policy $\pi$ | rule from state to action | push towards the fall |
| return $G$ | discounted sum of rewards | steps survived |
| value $V$, $Q$ | expected return | from here; from here with $a$ |

<!-- defines: state, action, reward, policy, return, value -->

## The Interaction Loop

```{=latex}
\begin{center}
\begin{tikzpicture}[font=\scriptsize]
  \node[fillbox=cblue, text width=2.4cm] (a) at (0,0) {\textbf{agent}\\ policy $\pi$};
  \node[fillbox=cgreen, text width=2.4cm] (e) at (5,0) {\textbf{environment}};
  \draw[flow] (a.north) to[bend left=25] node[above] {action $a_t$} (e.north);
  \draw[flow] (e.south) to[bend left=25] node[below] {state $s_{t+1}$, reward $r_{t+1}$} (a.south);
\end{tikzpicture}
\end{center}
```

* An **episode** is one run, from a start to an end
* The agent's actions decide which data it sees

## Notation N13: the Critical Symbols

| symbol | meaning |
|:-------------------|:------------------------------------------|
| $s, a, r$ | state, action, reward |
| $s', a'$ | next state, next action |
| $\gamma \in [0, 1]$ | discount |
| $\pi(a \mid s)$ | probability of $a$ in $s$ |
| $Q(s, a)$, $V(s)$ | action value, state value |
| $\alpha$, $\varepsilon$ | step size, exploration probability |
| $\theta$ | weights of a network |

## Notation N13b: Inside the Methods

| symbol | meaning |
|:----------------|:---------------------------------------------|
| $V_k$ | value estimate after $k$ sweeps |
| $Q^*$, $V^*$ | values of the best policy |
| $\delta$ | temporal-difference error |
| $\theta^-$ | frozen copy of the weights |
| $\mu(s; \theta)$ | deterministic actor |
| $w$ | weights of the critic or of the tiles |
| $F$ | scale of a differential-evolution step |

```{=latex}
\begin{center}
\begin{tikzpicture}[font=\scriptsize, node distance=5mm]
  \node[fillbox=cblue] (a) {tables: $Q$, $V$}; \node[fillbox=cgreen, right=of a] (b) {features: $w$}; \node[fillbox=corange, right=of b] (c) {networks: $\theta$, $\mu$};
  \draw[flow] (a)--(b); \draw[flow] (b)--(c);
\end{tikzpicture}
\end{center}
```

## The Markov Decision Process

The world is described by $(S, A, P, R, \gamma)$: states, actions, transition probabilities $P(s' \mid s, a)$, rewards, discount.

```{=latex}
\begin{center}
\begin{tikzpicture}[font=\scriptsize]
  \node[circle, draw, fill=cblue!15] (a) at (0,0) {$s_0$};
  \node[circle, draw, fill=cblue!15] (b) at (3,0) {$s_1$};
  \node[circle, draw, fill=cgreen!25] (g) at (6,0) {goal};
  \draw[flow] (a) -- node[above] {walk, $0.8$} (b);
  \draw[flow] (a) to[loop above] node {slip, $0.2$} (a);
  \draw[flow] (b) -- node[above] {walk, $r = 10$} (g);
\end{tikzpicture}
\end{center}
```

* **Markov**: the next state depends only on the current state and action
* If it does not, the state is missing information (e.g. velocity)

## The Return and the Discount

<!-- derivation: return-recursion -->
$$
\begin{aligned}
G_t &= r_{t+1} + \gamma\, r_{t+2} + \gamma^2 r_{t+3} + \dots && \text{(definition)} \\
&= r_{t+1} + \gamma\, G_{t+1} && \text{(factor)}
\end{aligned}
$$

```{=latex}
\begin{center}
\begin{tikzpicture}[font=\scriptsize]
  \foreach \k/\h in {0/1,1/0.9,2/0.81,3/0.73,4/0.66,5/0.59,6/0.53} {\fill[cblue] (\k*0.7,0) rectangle (\k*0.7+0.4,\h); }
  \node[note] at (2.3,-0.3) {weight $\gamma^k$ of the reward $k$ steps ahead ($\gamma = 0.9$)};
\end{tikzpicture}
\end{center}
```

* Money now is worth more than money later; the sum stays finite

## One Running Example: a Chain

```{=latex}
\begin{center}
\begin{tikzpicture}[font=\scriptsize, node distance=14mm]
  \node[circle, draw, fill=cblue!15] (a) {$s_1$}; \node[circle, draw, fill=cblue!15, right=of a] (b) {$s_2$};
  \node[circle, draw, fill=cblue!15, right=of b] (c) {$s_3$}; \node[circle, draw, fill=cgreen!25, right=of c] (g) {goal};
  \draw[flow] (a) to[bend left=20] node[above] {right} (b); \draw[flow] (b) to[bend left=20] (c); \draw[flow] (c) to[bend left=20] node[above] {$r = 10$} (g);
  \draw[flow] (b) to[bend left=20] node[below] {left} (a); \draw[flow] (c) to[bend left=20] (b); \draw[flow] (a) to[loop left] (a);
\end{tikzpicture}
\end{center}
```

* Three states, two actions, reward only on entering the goal, $\gamma = 0.9$
* Small enough to compute every method by hand (Demo A4)

## Two Spaces, Each Discrete or Continuous

The method follows from what the state and the action are.

```{=latex}
\begin{center}
\begin{tikzpicture}[font=\scriptsize]
  \node[fillbox=cblue, text width=3.7cm] at (0,1.3) {\textbf{cliff walk}\\ tables: Q-learning};
  \node[fillbox=corange, text width=3.7cm] at (4.4,1.3) {\textbf{putting}\\ bins, or search};
  \node[fillbox=cgreen, text width=3.7cm] at (0,0) {\textbf{mountain car, cart-pole}\\ tiles, DQN};
  \node[fillbox=cred, text width=3.7cm] at (4.4,0) {\textbf{pendulum}\\ DDPG, neuroevolution};
  \node[note] at (0,2.1) {discrete actions}; \node[note] at (4.4,2.1) {continuous actions};
  \node[note, rotate=90] at (-2.4,1.3) {discrete}; \node[note, rotate=90] at (-2.4,0) {continuous};
  \node[note, rotate=90] at (-2.8,0.65) {states};
\end{tikzpicture}
\end{center}
```

* Today we visit all four squares, and the same method in two of them

## Exploration or Exploitation

The restaurant problem: return to the good one you know, or try a new one?

* $\varepsilon$**-greedy**: with probability $\varepsilon$ a random action, else the best known
* Usual schedule: start at $\varepsilon = 1$, decrease

```{=latex}
\begin{center}
\begin{tikzpicture}[font=\scriptsize]
  \draw[->] (0,0) -- (6,0) node[right] {steps}; \draw[->] (0,0) -- (0,1.4) node[above] {$\varepsilon$};
  \draw[thick, cblue] (0,1.2) -- (2,0.1) -- (5.7,0.1);
\end{tikzpicture}
\end{center}
```

# Discrete States, Discrete Actions

## The Cliff Walk

![](plots/13/a1_values.pdf)

* $4 \times 12$ cells; reward $-1$ per step, $-100$ in the cliff, back to the start
* White arrows and red path: the best policy, 13 steps

## Value Functions

<!-- derivation: value-def -->
$$
\begin{aligned}
V^{\pi}(s) &= \mathbb{E}_{\pi}[G_t \mid s_t = s] && \text{(definition)} \\
Q^{\pi}(s, a) &= \mathbb{E}_{\pi}[G_t \mid s_t = s, a_t = a] && \text{(definition)}
\end{aligned}
$$

```{=latex}
\begin{center}
\begin{tikzpicture}[font=\scriptsize, node distance=6mm]
  \node[circle, draw, fill=cblue!15] (s) {$s$};
  \node[fillbox=cgray, right=14mm of s, yshift=5mm] (a) {$Q(s, a_1)$}; \node[fillbox=cgray, right=14mm of s, yshift=-5mm] (b) {$Q(s, a_2)$};
  \draw[flow] (s) -- (a); \draw[flow] (s) -- (b);
\end{tikzpicture}
\end{center}
```

* **Analogy**: a map of how promising each square is
* Knowing the optimal $Q^*$ solves the problem: take $\arg\max_a Q^*(s, a)$

## The Value of One Policy, by Hand

The random policy: left or right with probability $1/2$. Each value is the average of what follows.

| state | equation | value |
|:---:|:----------------------------------------|:----:|
| $s_1$ | $V_1 = 0.9\,(V_1 + V_2)/2$ | 4.29 |
| $s_2$ | $V_2 = 0.9\,(V_1 + V_3)/2$ | 5.24 |
| $s_3$ | $V_3 = 5 + 0.9\,V_2/2$ | 7.36 |

```{=latex}
\begin{center}
\begin{tikzpicture}[font=\scriptsize]
  \foreach \x/\h/\t in {0/4.29/{$s_1$},1.4/5.24/{$s_2$},2.8/7.36/{$s_3$}} {\fill[cblue] (\x,0) rectangle +(0.8,\h*0.15); \node[note] at (\x+0.4,-0.2) {\t}; \node[note] at (\x+0.4,\h*0.15+0.18) {\h};}
\end{tikzpicture}
\end{center}
```

* Three linear equations, three unknowns: **policy evaluation**

## The Bellman Equation

<!-- derivation: bellman -->
$$
\begin{aligned}
Q^*(s, a) &= \mathbb{E}[G_t \mid s, a] && \text{(definition)} \\
&= \mathbb{E}[r + \gamma\, G_{t+1} \mid s, a] && \text{(from above)} \\
&= \mathbb{E}[r + \gamma \max_{a'} Q^*(s', a') \mid s, a] && \text{(assumption)}
\end{aligned}
$$

(assumption) after the first step the agent acts optimally.

```{=latex}
\begin{center}
\begin{tikzpicture}[font=\scriptsize, node distance=10mm]
  \node[fillbox=cblue] (a) {value here}; \node[right=of a] (p) {$=$}; \node[fillbox=cgreen, right=of p] (b) {reward now};
  \node[right=of b] (q) {$+ \gamma$}; \node[fillbox=corange, right=of q] (c) {value there};
\end{tikzpicture}
\end{center}
```

## Value Iteration: the Model Is Known

Apply the Bellman equation to every pair, again and again, until nothing changes.

```{=latex}
\begin{center}
\begin{tikzpicture}[font=\scriptsize]
  \foreach \i/\v in {0/{0},1/{0},2/{10}} {\draw (\i,0) rectangle +(1,0.6); \node at (\i+0.5,0.3) {\v};}
  \foreach \i/\v in {0/{0},1/{9},2/{10}} {\draw (\i+4,0) rectangle +(1,0.6); \node at (\i+4.5,0.3) {\v};}
  \draw[flow] (3.2,0.3) -- (3.8,0.3); \node[note] at (1.5,-0.3) {sweep $k$}; \node[note] at (5.5,-0.3) {sweep $k + 1$};
\end{tikzpicture}
\end{center}
```

* The value spreads backwards from the goal, one step per sweep
* Cliff walk: 16 sweeps, $V^*(\text{start}) = -13$ (Demo A1)

## Value Iteration: the Algorithm

```{=latex}
\begin{center}
\begin{tikzpicture}[font=\scriptsize, node distance=4mm]
  \node[fillbox=cgray, text width=2.0cm] (a) {$Q = 0$};
  \node[fillbox=cblue, text width=3.0cm, right=of a] (b) {every $(s, a)$:\\ $r + \gamma \max_{a'} Q(s', a')$};
  \node[fillbox=corange, text width=2.0cm, right=of b] (c) {changed?};
  \node[fillbox=cgreen, text width=2.0cm, right=of c] (d) {act greedily};
  \draw[flow] (a)--(b); \draw[flow] (b)--(c); \draw[flow] (c)--(d); \draw[flow] (c.south) -- ++(0,-5mm) -| node[near start, below] {yes} (b.south);
\end{tikzpicture}
\end{center}
```

* Cost per sweep: states $\times$ actions $\times$ successors
* Converges for $\gamma < 1$, or when every episode ends

## Value Iteration on the Chain, by Hand

| sweep | $V(s_1)$ | $V(s_2)$ | $V(s_3)$ |
|:---:|:---:|:---:|:---:|
| 1 | 0 | 0 | 10 |
| 2 | 0 | $0.9 \cdot 10 = 9$ | 10 |
| 3 | $0.9 \cdot 9 = 8.1$ | 9 | 10 |
| 4 | 8.1 | 9 | 10 |

```{=latex}
\begin{center}
\begin{tikzpicture}[font=\scriptsize]
  \foreach \i/\t in {0/{8.1},1/{9},2/{10}} {\draw[fill=cgreen!25] (\i*1.4,0) rectangle +(1,0.6); \node at (\i*1.4+0.5,0.3) {\t};}
  \draw[flow, cred] (3.3,-0.25) -- node[below] {information travels one state per sweep} (0.5,-0.25);
\end{tikzpicture}
\end{center}
```

## Value Iteration on the Cliff Walk

![](plots/13/a4_sweeps.pdf){width=80%}

* The goal's value spreads outwards; arrows far away are still arbitrary

## Policy Iteration: the Sibling

```{=latex}
\begin{center}
\begin{tikzpicture}[font=\scriptsize]
  \node[fillbox=cblue, text width=3.2cm] (e) at (0,0) {\textbf{evaluate} $V^{\pi}$ (linear equations)};
  \node[fillbox=cgreen, text width=3.2cm] (i) at (5.5,0) {\textbf{improve}: greedy in $V^{\pi}$};
  \draw[flow] (e.north) to[bend left=20] (i.north); \draw[flow] (i.south) to[bend left=20] (e.south);
\end{tikzpicture}
\end{center}
```

* Fewer, more expensive iterations; stops when the policy stops changing
* Both need the model: **planning**, not yet learning

## Monte Carlo or Temporal Difference

One episode $s_1 \to s_2 \to s_3 \to$ goal, all values start at 0, $\alpha = 0.5$.

| method | target | new $V(s_1), V(s_2), V(s_3)$ |
|:------------|:---------------------------|:--------------:|
| Monte Carlo | the return: 8.1, 9, 10 | 4.05, 4.5, 5 |
| TD | $r + \gamma V(s')$ | 0, 0, 5 |

```{=latex}
\begin{center}
\begin{tikzpicture}[font=\scriptsize]
  \draw[flow, cblue] (0,0.7) -- node[above] {Monte Carlo waits for the end} (6,0.7);
  \foreach \x in {0,2,4} {\draw[flow, corange] (\x,0) -- node[below] {TD} (\x+1.9,0);}
\end{tikzpicture}
\end{center}
```

* Monte Carlo: unbiased, noisy. TD: biased, low variance, learns during the episode

## Without the Model: Temporal Differences

The agent does not know $P$ or $R$; it only sees transitions $(s, a, r, s')$.

<!-- derivation: q-update -->
$$
\begin{aligned}
\delta &= r + \gamma \max_{a'} Q(s', a') - Q(s, a) && \text{(definition)} \\
Q(s, a) &\leftarrow Q(s, a) + \alpha\, \delta && \text{(definition)}
\end{aligned}
$$

```{=latex}
\begin{center}
\begin{tikzpicture}[font=\scriptsize]
  \draw[->] (0,0) -- (7,0); \fill[cblue] (1,0) circle (2pt) node[above] {old $Q$}; \fill[corange] (6,0) circle (2pt) node[above] {target};
  \draw[flow, cred] (1,-0.3) -- node[below] {$\alpha \times$ error} (3.5,-0.3);
\end{tikzpicture}
\end{center}
```

* **Analogy**: correct your travel-time estimate with each street driven [@watkins1992]

## Q-Learning: Two Steps by Hand

$\alpha = 0.5$, $\gamma = 0.9$, all $Q = 0$, goal reward $10$.

| step | transition | update | new value |
|:---:|:---------------------------|:--------------------------------------|:---------:|
| 1 | $s_2 \to$ goal, $r = 10$ | $0 + 0.5\,(10 + 0 - 0)$ | $5$ |
| 2 | $s_1 \to s_2$, $r = 0$ | $0 + 0.5\,(0 + 0.9 \cdot 5 - 0)$ | $2.25$ |

```{=latex}
\begin{center}
\begin{tikzpicture}[font=\scriptsize, node distance=12mm]
  \node[circle, draw] (a) {$s_1$}; \node[circle, draw, right=of a] (b) {$s_2$}; \node[circle, draw, fill=cgreen!25, right=of b] (g) {goal};
  \draw[flow] (a) -- node[above] {$2.25$} (b); \draw[flow] (b) -- node[above] {$5$} (g);
\end{tikzpicture}
\end{center}
```

* The reward travels backwards through the table

## Q-Learning: the Algorithm

```{=latex}
\begin{center}
\begin{tikzpicture}[font=\scriptsize, node distance=3mm]
  \node[fillbox=cgray, text width=1.8cm] (a) {start state $s$};
  \node[fillbox=cblue, text width=1.8cm, right=of a] (b) {choose $a$, $\varepsilon$-greedy};
  \node[fillbox=cgreen, text width=1.8cm, right=of b] (c) {observe $r$, $s'$};
  \node[fillbox=corange, text width=1.8cm, right=of c] (d) {update $Q(s, a)$};
  \node[fillbox=cred, text width=1.8cm, right=of d] (e) {$s \gets s'$};
  \draw[flow] (a)--(b); \draw[flow] (b)--(c); \draw[flow] (c)--(d); \draw[flow] (d)--(e);
  \draw[flow] (e.south) -- ++(0,-5mm) -| node[near start, below] {until the episode ends} (b.south);
\end{tikzpicture}
\end{center}
```

* If $s'$ is terminal the target is $r$ alone: there is no future
* Converges to $Q^*$ if every pair keeps being visited and $\alpha$ shrinks [@watkins1992]

## SARSA: Learn the Policy You Follow

<!-- derivation: sarsa -->
$$
\begin{aligned}
\delta &= r + \gamma\, Q(s', a') - Q(s, a) && \text{(definition)} \\
Q(s, a) &\leftarrow Q(s, a) + \alpha\, \delta && \text{(definition)}
\end{aligned}
$$

```{=latex}
\begin{center}
\begin{tikzpicture}[font=\scriptsize, node distance=5mm]
  \node[fillbox=cblue, text width=4cm] (a) {\textbf{Q-learning} (off-policy)\\ assumes the best next action: an optimist};
  \node[fillbox=corange, text width=4cm, right=of a] (b) {\textbf{SARSA} (on-policy)\\ uses the action it will really take: a realist};
\end{tikzpicture}
\end{center}
```

* Same data, one symbol changes

## Two Policies from the Same World

![](plots/13/a2_paths.pdf){width=68%}

* Q-learning: the shortest path along the edge (13 steps)
* SARSA: a detour away from the cliff (17 steps), because it still explores

## While Learning, the Realist Falls Less

![](plots/13/a2_returns.pdf){width=85%}

* Return while learning (20 runs): Q-learning $-50.5$, SARSA $-26.6$, double Q $-25.8$ (Demo A2)

## The Values Themselves

![](plots/13/a4_error.pdf){width=89%}

* Q-learning reaches $V^*$ on the path
* SARSA moves away from $V^*$: it values the policy that still explores

## Maximisation Bias, Measured

![](plots/13/a4_maxbias.pdf){width=90%}

* All true values are 0; the maximum of 10 noisy estimates averages 1.53

## Double Q-Learning

Taking the maximum of noisy estimates is biased upwards: the **maximisation bias**.

```{=latex}
\begin{center}
\begin{tikzpicture}[font=\scriptsize, node distance=14mm]
  \node[fillbox=cblue] (a) {table $Q_1$: choose $a^* = \arg\max Q_1(s', \cdot)$};
  \node[fillbox=cgreen, right=of a] (b) {table $Q_2$: judge $Q_2(s', a^*)$};
  \draw[flow] (a) -- (b);
\end{tikzpicture}
\end{center}
```

* **Analogy**: one person nominates, another marks
* Each step updates one table, chosen by a coin

## Exploration Has a Price

| $\varepsilon$ | Q-learning | SARSA |
|:---:|:----------:|:--------:|
| 0.01 | $-16.0$ | $-16.3$ |
| 0.1 | $-49.5$ | $-26.2$ |
| 0.3 | $-198.9$ | $-67.1$ |

```{=latex}
\begin{center}
\begin{tikzpicture}[font=\scriptsize]
  \foreach \x/\q/\s in {0/0.16/0.163,2.2/0.495/0.262,4.4/1.99/0.671} {\fill[cblue] (\x,0) rectangle +(0.4,-\q*0.8); \fill[corange] (\x+0.45,0) rectangle +(0.4,-\s*0.8);}
  \node[note] at (0.4,0.2) {0.01}; \node[note] at (2.6,0.2) {0.1}; \node[note] at (4.8,0.2) {0.3};
\end{tikzpicture}
\end{center}
```

* Return per episode while learning, last 100 episodes (Demo A3)

## Step Size and a Slippery Floor

* $\alpha$ from 0.05 to 1.0: mean return of the first 100 episodes from $-211.5$ to $-79.0$
* Deterministic world: a large $\alpha$ is fine; a noisy world needs a smaller one
* 10% random moves: $V^*(\text{start})$ falls from $-13$ to $-20.7$

```{=latex}
\begin{center}
\begin{tikzpicture}[font=\scriptsize]
  \fill[cred!30] (1,0) rectangle (5,0.4); \node at (3,0.2) {cliff};
  \draw[thick, cblue] (0.5,0.2) |- (5.5,0.7) |- (5.5,0.2); \draw[thick, corange] (0.4,0.2) |- (5.6,1.4) |- (5.6,0.2);
  \node[note, cblue] at (3,0.9) {no slip}; \node[note, corange] at (3,1.6) {slippery: keep away};
\end{tikzpicture}
\end{center}
```

## Tabular Methods: Strengths and Limits

| property | value iteration | Q-learning | SARSA |
|:--------------|:--------------|:--------------|:--------------|
| needs the model | yes | no | no |
| learns about | the best policy | the best policy | its own policy |
| strength | exact, fast | simple | safer while learning |
| limit | model, table size | slow, biased max | needs $\varepsilon \to 0$ |

```{=latex}
\begin{center}
\begin{tikzpicture}[font=\scriptsize, node distance=6mm]
  \node[fillbox=cblue] (a) {known model: plan}; \node[fillbox=corange, right=of a] (b) {unknown model: sample};
  \draw[flow] (a)--(b);
\end{tikzpicture}
\end{center}
```

## Demo A: `01_tabular.ipynb`

* Value iteration with the model; Q-learning, SARSA, double Q without it
* Sweeps of $\varepsilon$ and $\alpha$
* By hand on the chain; failure case: a slippery floor

# When One Space Is Continuous

## Discrete States, Continuous Actions: Putting

The state is the distance to the hole (1 to 10 cells); the action is a stroke strength in $[0, 1]$.

```{=latex}
\begin{center}
\begin{tikzpicture}[font=\scriptsize]
  \draw (0,0) -- (7,0); \foreach \i in {0,...,10} {\draw (\i*0.7,0.06) -- (\i*0.7,-0.06);}
  \fill[black] (0,0) circle (3pt) node[below=2pt] {hole}; \fill[corange] (4.9,0.1) circle (3pt) node[above] {ball, $s = 7$};
  \draw[flow, cblue] (4.9,0.3) to[bend right=30] node[above] {roll $\approx 12\,a$ cells} (0.2,0.2);
\end{tikzpicture}
\end{center}
```

* Roll: $\mathrm{round}(12a + \text{noise})$; reward $-1$ per stroke
* $\arg\max_a Q(s, a)$ over infinitely many actions cannot be a table lookup

## One Stroke: What the Agent Cannot See

![](plots/13/b3_putting_chance.pdf){width=80%}

* The best strength reaches only a 0.60 chance of holing out: the noise is part of the world
* The window of good strengths is narrow: coarse bins miss it

## Option 1: Cut the Actions into Bins

| bins | table entries | strokes per hole |
|:----:|:-------------:|:----------------:|
| 3 | 30 | 12.14 |
| 7 | 70 | 3.01 |
| 13 | 130 | 1.89 |
| 25 | 250 | 1.79 |
| 41 | 410 | 1.94 |

```{=latex}
\begin{center}
\begin{tikzpicture}[font=\scriptsize]
  \draw (0,0) -- (6,0); \foreach \x in {0,3,6} {\fill[cred] (\x,0) circle (2pt);} \node[note] at (3,0.35) {3 bins: most distances have no good stroke};
\end{tikzpicture}
\end{center}
```

* Too few: no good action exists. Too many: each is tried too rarely

## Option 2: Search the Strengths Directly

A policy here is just 10 numbers: evolve them.

![](plots/13/b1_putting.pdf){width=90%}

* Differential evolution: 1.95 strokes on fresh noise, no value table
* From 8 and 9 cells it chose two short strokes: also a policy

## Continuous States, Discrete Actions: Mountain Car

The engine is too weak to climb: drive away from the goal first.

```{=latex}
\begin{center}
\begin{tikzpicture}[font=\scriptsize]
  \draw[thick] plot[domain=-1.2:0.6, samples=50] ({\x*3.5}, {0.8*sin(3*\x r)+0.8});
  \fill[corange] (-1.83,0.02) circle (3pt) node[above] {car}; \node at (1.9,1.75) {flag};
  \draw[flow, cred] (-2.0,0.4) -- (-3.0,0.9); \draw[flow, cblue] (-1.6,0.4) -- (-0.6,0.9);
\end{tikzpicture}
\end{center}
```

* State: position and velocity (two real numbers); actions: left, none, right
* Reward $-1$ per step until the flag

## Tile Coding

Several shifted grids; each state switches on one cell per grid.

```{=latex}
\begin{center}
\begin{tikzpicture}[font=\scriptsize]
  \draw[step=1, cblue] (0,0) grid (4,2);
  \draw[step=1, corange, shift={(0.35,0.35)}] (0,0) grid (4,2);
  \fill[cred] (2.5,1.6) circle (2pt) node[above right] {state};
\end{tikzpicture}
\end{center}
```

* $Q(s, a) = \sum_{\text{active cells}} w_{a}$: linear in the features
* Nearby states share cells: **generalisation**

## Tile Coding by Hand

State: position $-0.5$, velocity $0.01$; 8 tilings of $8 \times 8$ tiles.

| step | result |
|:----------------------------|:-------------------------------------------|
| scale to tile units | 3.111, 4.571 |
| one cell per shifted grid | 31, 112, 194, 274, 356, 437, 517, 599 |
| near state, $-0.47$ | shares 7 of 8 cells |
| far state, $0.2$ | shares 0 cells |

```{=latex}
\begin{center}
\begin{tikzpicture}[font=\scriptsize]
  \draw (0,0) rectangle (8,0.35); \foreach \x in {0.4,1.4,2.4,3.4,4.5,5.5,6.5,7.6} {\fill[cblue] (\x,0) rectangle +(0.12,0.35);}
  \node[note] at (4,-0.25) {648 features per action, only 8 are switched on};
\end{tikzpicture}
\end{center}
```

## Learning with Features

<!-- derivation: tile-update -->
$$
\begin{aligned}
Q(s, a) &= \sum_{i \in \phi(s)} w_{a, i} && \text{(definition)} \\
w_{a, i} &\leftarrow w_{a, i} + \alpha\, \delta, \quad i \in \phi(s) && \text{(definition)}
\end{aligned}
$$

```{=latex}
\begin{center}
\begin{tikzpicture}[font=\scriptsize, node distance=7mm]
  \node[fillbox=cgray] (s) {state}; \node[fillbox=cblue, right=of s] (p) {active cells $\phi(s)$}; \node[fillbox=cgreen, right=of p] (q) {sum of their weights};
  \draw[flow] (s)--(p); \draw[flow] (p)--(q); \draw[flow, cred] (q.south) -- ++(0,-5mm) -| node[near start, below] {error shared by the active cells} (p.south);
\end{tikzpicture}
\end{center}
```

* $\delta$ is the SARSA error; divide $\alpha$ by the number of tilings

## What the Car Learned

![](plots/13/b2_mountaincar.pdf)

* Steps to the goal: 579 (first 10 episodes) to 116 (last 50)
* Right: steps still to go, over position and velocity

## Resolution Matters

| tilings | tiles per side | weights | steps (last 50) |
|:-------:|:--------------:|:-------:|:---------------:|
| 1 | 8 | 243 | 250 |
| 2 | 8 | 486 | 183 |
| 8 | 8 | 1944 | 136 |
| 16 | 8 | 3888 | 124 |

```{=latex}
\begin{center}
\begin{tikzpicture}[font=\scriptsize]
  \foreach \x/\h/\t in {0/2.50/1,1.2/1.83/2,2.4/1.36/8,3.6/1.24/16} {\fill[cblue] (\x,0) rectangle +(0.6,\h*0.4); \node[note] at (\x+0.3,-0.2) {\t};}
\end{tikzpicture}
\end{center}
```

## Demo B: `02_mixed_spaces.ipynb`

* Putting: action bins against evolved strengths
* Mountain car: tile-coding SARSA
* Sweep: bins, tilings and tile size

# Deep Reinforcement Learning

## Why Tables Stop Working

```{=latex}
\begin{center}
\begin{tikzpicture}[font=\scriptsize, node distance=5mm]
  \node[fillbox=cblue, text width=3cm] (a) {cliff walk\\ $48 \times 4$ entries};
  \node[fillbox=corange, text width=3cm, right=of a] (b) {cart-pole, 20 bins each\\ $20^4 \times 2 = 320\,000$};
  \node[fillbox=cred, text width=3cm, right=of b] (c) {an image\\ more states than atoms};
  \draw[flow] (a) -- (b); \draw[flow] (b) -- (c);
\end{tikzpicture}
\end{center}
```

* Replace the table by a network $Q(s, a; \theta)$: input a state, one output per action
* Similar states get similar values

## The Deep Q-Network

```{=latex}
\begin{center}
\begin{tikzpicture}[font=\scriptsize, node distance=7mm]
  \node[fillbox=cgray] (s) {state (4)}; \node[fillbox=cblue, right=of s] (h1) {64, ReLU}; \node[fillbox=cblue, right=of h1] (h2) {64, ReLU};
  \node[fillbox=cgreen, right=of h2, yshift=5mm] (q1) {$Q(s, \text{left})$}; \node[fillbox=cgreen, right=of h2, yshift=-5mm] (q2) {$Q(s, \text{right})$};
  \draw[flow] (s) -- (h1); \draw[flow] (h1) -- (h2); \draw[flow] (h2) -- (q1); \draw[flow] (h2) -- (q2);
\end{tikzpicture}
\end{center}
```

<!-- derivation: dqn-loss -->
$$
\begin{aligned}
y &= r + \gamma \max_{a'} Q(s', a'; \theta^-) && \text{(definition)} \\
L(\theta) &= \mathbb{E}\big[(y - Q(s, a; \theta))^2\big] && \text{(definition)}
\end{aligned}
$$

* $\theta^-$: a frozen copy of $\theta$ [@mnih2015]

## Two Stabilisers

```{=latex}
\begin{center}
\begin{tikzpicture}[font=\scriptsize, node distance=7mm]
  \node[fillbox=cgray] (e) {environment}; \node[fillbox=cblue, right=14mm of e] (m) {replay memory}; \node[fillbox=cgreen, right=12mm of m] (q) {network $\theta$};
  \node[fillbox=corange, below=6mm of q] (t) {target $\theta^-$};
  \draw[flow] (e) -- node[above] {store} (m); \draw[flow] (m) -- node[above] {batch} (q); \draw[flow, dashed] (q) -- node[right] {copy} (t);
\end{tikzpicture}
\end{center}
```

* **Replay**: consecutive states are alike; random old ones are not. A student shuffling flash cards
* **Target network**: do not chase your own tail
* **Double DQN**: choose $a'$ with $\theta$, judge it with $\theta^-$ [@vanhasselt2016]

## DQN: the Algorithm

```{=latex}
\begin{center}
\begin{tikzpicture}[font=\scriptsize]
  \node[fillbox=cblue, text width=2.6cm] (a) at (0,1.4) {act $\varepsilon$-greedily};
  \node[fillbox=cgreen, text width=2.6cm] (b) at (3.6,1.4) {store $(s, a, r, s')$};
  \node[fillbox=cgreen, text width=2.6cm] (c) at (7.2,1.4) {sample 64 from memory};
  \node[fillbox=corange, text width=2.6cm] (d) at (7.2,0) {targets with $\theta^-$};
  \node[fillbox=corange, text width=2.6cm] (e) at (3.6,0) {one Adam step on $\theta$};
  \node[fillbox=cred, text width=2.6cm] (f) at (0,0) {every 200 steps: $\theta^- \gets \theta$};
  \draw[flow] (a)--(b); \draw[flow] (b)--(c); \draw[flow] (c)--(d); \draw[flow] (d)--(e); \draw[flow] (e)--(f); \draw[flow] (f)--(a);
\end{tikzpicture}
\end{center}
```

* Network (4, 64, 64, 2): 4610 weights; rewards scaled by 0.1

## One Target by Hand

$Q(s', \cdot; \theta) = (2.0, 3.0)$, $Q(s', \cdot; \theta^-) = (2.5, 1.5)$, $r = 1$, $\gamma = 0.99$.

| rule | next action | target |
|:-----------|:--------------------------------|:-----:|
| DQN | largest in $\theta^-$: first | 3.475 |
| double DQN | largest in $\theta$: second | 2.485 |

```{=latex}
\begin{center}
\begin{tikzpicture}[font=\scriptsize]
  \foreach \x/\h in {0/2.0,0.5/3.0} {\fill[cblue] (\x,0) rectangle +(0.4,\h*0.3);} \foreach \x/\h in {2/2.5,2.5/1.5} {\fill[corange] (\x,0) rectangle +(0.4,\h*0.3);}
  \node[note] at (0.45,-0.2) {$\theta$}; \node[note] at (2.45,-0.2) {$\theta^-$};
\end{tikzpicture}
\end{center}
```

## The Loss: Huber

![](plots/13/c3_huber.pdf){width=75%}

* Quadratic near zero, linear for large errors: one bad target cannot dominate
* This is why the rewards are scaled to keep errors of order 1

## DQN, Taken Apart

![](plots/13/c1_dqn.pdf){width=85%}

* Without the target network it collapses to a return of 9
* Without reward scaling it stalls near 90 steps

## DQN: the Numbers

Greedy return over 3 seeds (500 is the maximum).

| variant | last weights | best checkpoint |
|:--------------------|:------------:|:---------------:|
| DQN | 495 | 312 |
| double DQN | 294 | 500 |
| no replay | 255 | 500 |
| no target network | 9 | 9 |
| rewards not scaled | 91 | 135 |

```{=latex}
\begin{center}
\begin{tikzpicture}[font=\scriptsize]
  \draw[thick, cblue] plot coordinates {(0,0) (1,0.4) (2,1.0) (3,0.5) (4,1.1) (5,0.6)}; \fill[cred] (4,1.1) circle (2pt) node[above] {checkpoint};
\end{tikzpicture}
\end{center}
```

* Training is not monotone: keep checkpoints and **report seeds**; 3 seeds do not rank variants

## Does the Network Believe Too Much?

![](plots/13/c3_q.pdf){width=80%}

* With $\gamma = 0.99$ and reward 1, no value can exceed 100
* Both pass it (DQN 117.4, double DQN 106.8): double DQN overestimates less

## DQN: Strengths and Limits

| property | DQN |
|:-----------|:-------------------------------------------------|
| strengths | large or visual states; reuses old data |
| limits | discrete actions only; unstable; many settings |
| watch | predicted $Q$, several seeds, checkpoints |
| danger | the "deadly triad" [@sutton2018] |

```{=latex}
\begin{center}
\begin{tikzpicture}[font=\scriptsize, node distance=4mm]
  \node[fillbox=cred] (a) {function approximation}; \node[fillbox=cred, right=of a] (b) {bootstrapping}; \node[fillbox=cred, right=of b] (c) {off-policy data};
  \node[note, below=2mm of b] {together they can diverge: the ``deadly triad''};
\end{tikzpicture}
\end{center}
```

## Variants Worth Knowing

```{=latex}
\begin{center}
\begin{tikzpicture}[font=\scriptsize, node distance=4mm]
  \node[fillbox=cgray] (f) {shared layers};
  \node[fillbox=cblue, right=12mm of f, yshift=5mm] (v) {value $V(s)$}; \node[fillbox=corange, right=12mm of f, yshift=-5mm] (a) {advantage $A(s,a)$};
  \node[fillbox=cgreen, right=12mm of f, xshift=30mm] (q) {$Q = V + A - \bar{A}$};
  \draw[flow] (f) -- (v); \draw[flow] (f) -- (a); \draw[flow] (v) -- (q); \draw[flow] (a) -- (q);
\end{tikzpicture}
\end{center}
```

* **Dueling**: learn how good the state is apart from the action
* **Prioritised replay**: revisit surprising transitions more often
* Combined with others in "Rainbow" style agents

## Policy Gradients: Learn the Policy

Output action probabilities $\pi(a \mid s; \theta)$ and push up what led to a high return.

<!-- derivation: reinforce -->
$$
\begin{aligned}
J(\theta) &= \sum_{\tau} p_\theta(\tau)\, G(\tau) && \text{(definition)} \\
\nabla J &= \sum_{\tau} p_\theta(\tau)\, \nabla \log p_\theta(\tau)\, G(\tau) && \text{(identity)} \\
\nabla J &\approx \sum_t \nabla \log \pi(a_t \mid s_t; \theta)\, G_t && \text{(assumption)}
\end{aligned}
$$

(assumption) one sampled episode $\tau$, past rewards dropped.

* **Analogy**: a coach: "more of what won" [@williams1992]

## The Softmax Policy and Its Gradient

<!-- derivation: softmax-grad -->
$$
\begin{aligned}
\pi(a \mid s) &= e^{z_a} / \sum_b e^{z_b} && \text{(definition)} \\
\partial \log \pi(a \mid s) / \partial z_b &= [b = a] - \pi(b \mid s) && \text{(identity)}
\end{aligned}
$$

By hand: $z = (0, 0)$, the agent chose "right", return 2, step size 0.5. The gradient is $(-0.5, 0.5)$; the new probability of "right" is 0.731.

```{=latex}
\begin{center}
\begin{tikzpicture}[font=\scriptsize]
  \foreach \x/\h in {0/0.5,0.6/0.5} {\fill[cgray] (\x,0) rectangle +(0.5,\h*1.4);} \foreach \x/\h in {2.4/0.269,3/0.731} {\fill[cblue] (\x,0) rectangle +(0.5,\h*1.4);}
  \draw[flow] (1.3,0.4) -- (2.2,0.4); \node[note] at (0.55,-0.2) {before}; \node[note] at (2.95,-0.2) {after};
\end{tikzpicture}
\end{center}
```

## Returns by Hand

Three steps, reward 1 each, $\gamma = 0.99$.

| step | return $G_t$ | standardised |
|:---:|:------:|:------:|
| 1 | 2.9701 | 1.223 |
| 2 | 1.99 | 0.004 |
| 3 | 1.0 | $-1.227$ |

```{=latex}
\begin{center}
\begin{tikzpicture}[font=\scriptsize]
  \draw (0,0) -- (4,0); \foreach \x/\h/\c in {0.5/0.61/cblue,1.9/0.01/cgray,3.3/-0.61/corange} {\fill[\c] (\x,0) rectangle +(0.5,\h);}
\end{tikzpicture}
\end{center}
```

* After standardising, the last actions before the fall are pushed **down**

## REINFORCE: the Algorithm

```{=latex}
\begin{center}
\begin{tikzpicture}[font=\scriptsize, node distance=4mm]
  \node[fillbox=cblue, text width=2.2cm] (a) {play one episode with $\pi$};
  \node[fillbox=cgreen, text width=2.2cm, right=of a] (b) {returns from the end};
  \node[fillbox=corange, text width=2.2cm, right=of b] (c) {standardise};
  \node[fillbox=cred, text width=2.2cm, right=of c] (d) {one gradient step};
  \draw[flow] (a)--(b); \draw[flow] (b)--(c); \draw[flow] (c)--(d); \draw[flow] (d.south) -- ++(0,-5mm) -| node[near start, below] {discard the episode} (a.south);
\end{tikzpicture}
\end{center}
```

* On-policy, like SARSA: data from an old policy cannot be reused
* Policy network (4, 32, 2): 226 weights

## The Baseline

Compare each return with the typical one: subtract the mean, divide by the spread.

![](plots/13/c2_reinforce.pdf){width=85%}

* With it: greedy return 500; without: 382 (3 seeds, 400 episodes)

## Actor and Critic

```{=latex}
\begin{center}
\begin{tikzpicture}[font=\scriptsize, node distance=8mm]
  \node[fillbox=cgray] (s) {state}; \node[fillbox=cblue, right=of s, yshift=6mm] (a) {actor $\pi$: what to do};
  \node[fillbox=corange, right=of s, yshift=-6mm] (c) {critic $V$ or $Q$: how good};
  \draw[flow] (s) -- (a); \draw[flow] (s) -- (c); \draw[flow, cred] (c) -- node[right] {feedback} (a);
\end{tikzpicture}
\end{center}
```

* **Analogy**: a performer and a reviewer, both learning
* **A2C, PPO**: actor-critic with limited policy steps [@schulman2017]

## The Advantage

<!-- derivation: advantage -->
$$
\begin{aligned}
A(s, a) &= Q(s, a) - V(s) && \text{(definition)} \\
A(s, a) &\approx r + \gamma\, V(s') - V(s) && \text{(assumption)}
\end{aligned}
$$

(assumption) the critic's $V$ is accurate and one step is sampled.

```{=latex}
\begin{center}
\begin{tikzpicture}[font=\scriptsize]
  \draw (0,0) -- (6,0) node[right] {value}; \fill[cgray] (3,0) circle (2.5pt) node[below=2pt] {$V(s)$, the usual};
  \fill[cgreen] (4.8,0) circle (2.5pt) node[above] {better action: $A > 0$}; \fill[cred] (1.2,0) circle (2.5pt) node[above] {worse: $A < 0$};
\end{tikzpicture}
\end{center}
```

* The TD error of the critic is the actor's feedback

## PPO: Do Not Move Too Far

![](plots/13/c3_ppo.pdf){width=88%}

* Objective $\min(\rho A, \mathrm{clip}(\rho, 0.8, 1.2) A)$, with $\rho$ the probability ratio
* Beyond the clip there is no reward for moving further [@schulman2017]

## Continuous Actions: DDPG

<!-- derivation: ddpg -->
$$
\begin{aligned}
y &= r + \gamma\, Q(s', \mu(s'; \theta^-); w^-) && \text{(definition)} \\
J(\theta) &= \mathbb{E}\big[Q(s, \mu(s; \theta); w)\big] && \text{(definition)}
\end{aligned}
$$

```{=latex}
\begin{center}
\begin{tikzpicture}[font=\scriptsize, node distance=9mm]
  \node[fillbox=cgray] (s) {$s$}; \node[fillbox=cblue, right=of s] (a) {actor $\mu$}; \node[fillbox=corange, right=of a] (c) {critic $Q_w$}; \node[right=of c] (q) {value};
  \draw[flow] (s) -- (a); \draw[flow] (a) -- node[above] {$a$} (c); \draw[flow] (c) -- (q);
\end{tikzpicture}
\end{center}
```

* The actor replaces $\max_a$; its gradient flows through the critic [@lillicrap2016]
* SAC adds a reward for staying random

## DDPG: the Algorithm

```{=latex}
\begin{center}
\begin{tikzpicture}[font=\scriptsize]
  \node[fillbox=cblue, text width=2.6cm] (a) at (0,1.4) {torque $\mu(s)$ + noise};
  \node[fillbox=cgreen, text width=2.6cm] (b) at (3.6,1.4) {store, sample a batch};
  \node[fillbox=corange, text width=2.6cm] (c) at (7.2,1.4) {critic step towards $y$};
  \node[fillbox=corange, text width=2.6cm] (d) at (7.2,0) {actor step: raise $Q(s, \mu(s))$};
  \node[fillbox=cred, text width=2.6cm] (e) at (3.6,0) {targets move 0.5\% towards the networks};
  \draw[flow] (a)--(b); \draw[flow] (b)--(c); \draw[flow] (c)--(d); \draw[flow] (d)--(e); \draw[flow] (e)-|(a);
\end{tikzpicture}
\end{center}
```

* Exploration comes from the added noise, not from $\varepsilon$

## Actor-Critic Family

| method | actions | data | idea |
|:------|:-----------|:-----------|:----------------------------|
| A2C | both | on-policy | advantage from a critic |
| PPO | both | on-policy | clipped policy change |
| DDPG | continuous | replay | deterministic actor |
| SAC | continuous | replay | reward for randomness |

```{=latex}
\begin{center}
\begin{tikzpicture}[font=\scriptsize]
  \draw[->] (0,0) -- (7,0) node[right] {reuses data}; \foreach \x/\t in {0.8/A2C,2.2/PPO,4.8/DDPG,6/SAC} {\fill[cblue] (\x,0) circle (2.5pt) node[above] {\t};}
\end{tikzpicture}
\end{center}
```

## Demo C: `03_deep_rl.ipynb`

* DQN on the cart-pole and four variants of it
* REINFORCE with and without a baseline
* Failure cases: no target network, unscaled rewards

# Neuroevolution

## No Gradient at All

Treat the return of one run as a black-box score of the weights $\theta$ (Class 02).

```{=latex}
\begin{center}
\begin{tikzpicture}[font=\scriptsize, node distance=6mm]
  \node[fillbox=cblue] (p) {population of $\theta$}; \node[fillbox=cgreen, right=of p] (s) {simulate each};
  \node[fillbox=corange, right=of s] (f) {return = fitness}; \node[fillbox=cred, below=6mm of s] (v) {vary and select};
  \draw[flow] (p) -- (s); \draw[flow] (s) -- (f); \draw[flow] (f) |- (v); \draw[flow] (v) -| (p);
\end{tikzpicture}
\end{center}
```

* **Analogy**: breeding, not teaching
* No Bellman equation, no backpropagation, any reward [@such2017; @salimans2017; @risi2025]

## The Genome: a Small Network

```{=latex}
\begin{center}
\begin{tikzpicture}[font=\scriptsize, node distance=7mm]
  \node[fillbox=cgray] (s) {state}; \node[fillbox=cblue, right=of s] (h) {8, tanh}; \node[fillbox=cgreen, right=of h] (a) {1, tanh};
  \node[right=of a] (o) {action};
  \draw[flow] (s) -- (h); \draw[flow] (h) -- (a); \draw[flow] (a) -- (o);
  \node[note, below=2mm of h] {all weights in one vector $\theta$};
\end{tikzpicture}
\end{center}
```

* Cart-pole: $(4+1)\,8 + (8+1)\,1 = 49$ weights; pendulum: 41
* Discrete action: the sign of the output; continuous: 2 times the output

## Differential Evolution

<!-- derivation: de-mutation -->
$$
v = \theta_{\text{best}} + F\,(\theta_{r_1} - \theta_{r_2}) \qquad \text{(definition)}
$$

```{=latex}
\begin{center}
\begin{tikzpicture}[font=\scriptsize]
  \fill (0,0) circle (2pt) node[left] {$\theta_{r_2}$}; \fill (1,0.9) circle (2pt) node[above] {$\theta_{r_1}$};
  \fill[cred] (3.5,0.1) circle (2pt) node[below] {best}; \fill[cblue] (4.0,0.55) circle (2pt) node[above] {$v$};
  \draw[flow] (0,0) -- (1,0.9); \draw[flow, cblue] (3.5,0.1) -- (4.0,0.55);
\end{tikzpicture}
\end{center}
```

* Mix $v$ with the parent (crossover); keep the child if it scores better (pyBlindOpt)
* The population's spread sets the step size by itself

## Differential Evolution: the Algorithm

```{=latex}
\begin{center}
\begin{tikzpicture}[font=\scriptsize, node distance=2.5mm]
  \node[fillbox=cgray, text width=1.7cm] (a) {population of $n$ vectors};
  \node[fillbox=cblue, text width=1.7cm, right=of a] (b) {mutant from best and two others};
  \node[fillbox=cgreen, text width=1.7cm, right=of b] (c) {crossover with the parent};
  \node[fillbox=corange, text width=1.7cm, right=of c] (d) {simulate the trial};
  \node[fillbox=cred, text width=1.7cm, right=of d] (e) {keep the better of the two};
  \draw[flow] (a)--(b); \draw[flow] (b)--(c); \draw[flow] (c)--(d); \draw[flow] (d)--(e);
  \draw[flow] (e.south) -- ++(0,-5mm) -| node[near start, below] {next generation} (b.south);
\end{tikzpicture}
\end{center}
```

* Here $F = 0.5$, crossover probability 0.9, 30 vectors

## One Generation by Hand

Minimise $f(x) = x_1^2 + x_2^2$; best $(1, 1)$, others $(3, 0)$ and $(2, 2)$, parent $(4, 3)$, $F = 0.5$.

| step | vector | $f$ |
|:----------------------------|:----------:|:-----:|
| parent | $(4, 3)$ | 25 |
| mutant $(1,1) + 0.5\,(1, -2)$ | $(1.5, 0)$ | 2.25 |
| trial: first gene of the mutant | $(1.5, 3)$ | 11.25 |

```{=latex}
\begin{center}
\begin{tikzpicture}[font=\scriptsize, scale=0.45]
  \draw (0,0) circle (1.5); \draw (0,0) circle (3.35); \draw (0,0) circle (5);
  \fill[cred] (4,3) circle (4pt) node[right] {parent}; \fill[corange] (1.5,3) circle (4pt) node[above] {trial}; \fill[cgreen] (1.5,0) circle (4pt) node[below] {mutant};
\end{tikzpicture}
\end{center}
```

* The trial replaces the parent

## Opposition by Hand

```{=latex}
\begin{center}
\begin{tikzpicture}[font=\scriptsize]
  \draw (-5,0) -- (5,0); \foreach \x/\t in {-5/{$-5$},0/{centre $0$},5/{$5$}} {\draw (\x,0.1) -- (\x,-0.1) node[below] {\t};}
  \fill[cblue] (3,0) circle (3pt) node[above] {$x = 3$}; \fill[cred] (-3,0) circle (3pt) node[above] {opposite $-3$};
  \draw[corange, line width=4pt, opacity=0.5] (-3,0) -- (0,0);
\end{tikzpicture}
\end{center}
```

* **OBL**: try $x$ and $\ell + u - x$; **QOBL**: draw between the centre and the opposite
* Guess twice, keep the better one (Class 02)

## Where to Start: OBLESA

```{=latex}
\begin{center}
\begin{tikzpicture}[font=\scriptsize, node distance=5mm]
  \node[fillbox=cblue, text width=2.0cm] (a) {Sobol\\ $n$ points};
  \node[fillbox=cgreen, text width=2.0cm, right=of a] (b) {quasi-opposite\\ $n$ points};
  \node[fillbox=corange, text width=2.4cm, right=of b] (c) {ESS probes in empty regions, $n$ points};
  \node[fillbox=cred, text width=1.6cm, right=of c] (d) {keep best $n$};
  \draw[flow] (a) -- (b); \draw[flow] (b) -- (c); \draw[flow] (c) -- (d);
\end{tikzpicture}
\end{center}
```

* $3n$ evaluations buy a better first population
* pyBlindOpt `init.oblesa` (0.6.0)

## ESS and torann: Filling the Empty Space

```{=latex}
\begin{center}
\begin{tikzpicture}[font=\scriptsize]
  \draw (0,0) rectangle (3,2);
  \foreach \x/\y in {0.4/0.4,0.7/1.5,1.1/0.8,2.6/1.7,2.4/0.3} {\fill[cblue] (\x,\y) circle (2pt);}
  \fill[corange] (1.9,1.1) circle (3pt) node[above] {probe};
  \foreach \x/\y in {1.1/0.8,2.6/1.7,2.4/0.3} {\draw[dashed, cgray] (1.9,1.1) -- (\x,\y);}
  \node[note, text width=4.5cm, anchor=west] at (3.4,1) {nearest neighbours push the probe away; low-score neighbours damp uphill moves};
\end{tikzpicture}
\end{center}
```

* **Analogy**: people spreading out in a lift, preferring the good corner
* **EmptySpaceSearch** 0.8: repulsion on a torus plus a fitness terrain
* **torann**: the neighbour search (toroidal L1 distance)

## Three Initial Designs

![](plots/13/d1_designs.pdf)

* 64 points; star: the optimum of a toy bowl
* OBLESA **keeps the best**: its points gather where the score is low

## Sibling: Evolution Strategies

<!-- derivation: es-gradient -->
$$
\small
\nabla_\theta\, \mathbb{E}\big[R(\theta + \sigma \epsilon)\big] = \frac{1}{\sigma}\, \mathbb{E}\big[R(\theta + \sigma \epsilon)\, \epsilon\big] \qquad \text{(identity)}
$$

```{=latex}
\begin{center}
\begin{tikzpicture}[font=\scriptsize]
  \draw (0,0) circle (1); \fill (0,0) circle (2pt) node[below] {$\theta$};
  \foreach \a/\r/\c in {20/0.8/cgreen,80/0.9/cgreen,150/0.7/cred,230/0.9/cred,320/0.6/cgreen} {\fill[\c] (\a:\r) circle (2.5pt);}
  \draw[flow, cblue] (0,0) -- (40:1.5) node[right] {step towards the good samples};
\end{tikzpicture}
\end{center}
```

* $\epsilon \sim \mathcal{N}(0, I)$: a gradient estimated from returns only [@salimans2017]
* CMA-ES also learns the shape of the cloud; NEAT also evolves the wiring [@risi2025]

## Neuroevolution: Strengths and Limits

| property | neuroevolution |
|:-----------|:------------------------------------------------|
| strengths | any reward; no gradient; runs in parallel |
| limits | many simulations; hard for large networks |
| watch | noisy fitness, overfitted starts, equal budgets |

```{=latex}
\begin{center}
\begin{tikzpicture}[font=\scriptsize]
  \foreach \i in {0,...,5} {\node[fillbox=cblue] at (\i*1.5,0) {sim \i};}
  \node[note] at (3.75,-0.6) {each evaluation is independent: one core each};
\end{tikzpicture}
\end{center}
```

## The Experiment

* Same policy network, same differential evolution, 5 seeds
* Three starts: **random**, **Sobol**, **OBLESA**
* Same number of evaluations in every arm: 720 (cart-pole), 1920 (pendulum)
* Test: 50 starting states never used in training

```{=latex}
\begin{center}
\begin{tikzpicture}[font=\scriptsize, node distance=5mm]
  \node[fillbox=corange] (a) {initial points}; \node[fillbox=cblue, right=of a] (b) {evolution}; \node[fillbox=cgreen, right=of b] (c) {unseen starts};
  \draw[flow] (a) -- (b); \draw[flow] (b) -- (c);
\end{tikzpicture}
\end{center}
```

## Learning Curves

![](plots/13/d2_curves.pdf)

* Line: mean; band: worst to best seed

## OBLESA, Sobol, Random

| task | start | best initial | test return | std |
|:---------|:-------|:------------:|:-----------:|:---:|
| cart-pole | OBLESA | 318 | 498 | 3 |
| cart-pole | Sobol | 240 | 493 | 13 |
| cart-pole | random | 236 | 494 | 8 |
| pendulum | OBLESA | $-902$ | $-191$ | 19 |
| pendulum | Sobol | $-958$ | $-233$ | 54 |
| pendulum | random | $-1100$ | $-369$ | 231 |

```{=latex}
\begin{center}
\begin{tikzpicture}[font=\scriptsize]
  \foreach \y/\w/\t in {0.8/1.91/OBLESA,0.4/2.33/Sobol,0/3.69/random} {\node[anchor=east] at (0,\y) {\t}; \fill[cred] (0.1,\y-0.12) rectangle +(\w,0.24);}
  \node[note, anchor=west] at (4.2,0.4) {pendulum cost (lower is better)};
\end{tikzpicture}
\end{center}
```

* Cart-pole is too easy to separate them; 5 seeds is a small sample

## Failure: Overfitting the Starts

Fitness uses only a few starting states; test uses 50 new ones.

| training starts | training return | test return |
|:---------------:|:---------------:|:-----------:|
| 2 | $-255$ | $-668$ |
| 5 | $-388$ | $-466$ |
| 20 | $-152$ | $-191$ |

```{=latex}
\begin{center}
\begin{tikzpicture}[font=\scriptsize]
  \foreach \x/\tr/\te/\n in {0/2.55/6.68/2,1.6/3.88/4.66/5,3.2/1.52/1.91/20} {\fill[cblue] (\x,0) rectangle +(0.4,\tr*0.2); \fill[corange] (\x+0.45,0) rectangle +(0.4,\te*0.2); \node[note] at (\x+0.4,-0.2) {\n};}
  \node[note, anchor=west] at (4.5,0.6) {blue: train, orange: test (cost)};
\end{tikzpicture}
\end{center}
```

## Demo D: `04_neuroevolution.ipynb`

* The three initial designs, spacing measured with torann
* OBLESA against Sobol and random, equal budgets
* Failure case: few training starts

## The Pendulum: Continuous in Both

Swing up and hold; torque in $[-2, 2]$; reward $-(\text{angle}^2 + 0.1\,\text{speed}^2 + 0.001\,\text{torque}^2)$.

```{=latex}
\begin{center}
\begin{tikzpicture}[font=\scriptsize]
  \fill (0,0) circle (2pt); \draw[very thick, corange] (0,0) -- (0.7,-1.0) circle (3pt);
  \draw[very thick, dashed, cgreen] (0,0) -- (0,1.2) circle (3pt) node[right] {goal};
  \draw[flow] (0.5,0.2) arc (20:160:0.55) node[left] {torque};
\end{tikzpicture}
\end{center}
```

* The motor is too weak to lift it directly: swing first

## Three Ways to Swing Up

![](plots/13/e1_pendulum.pdf){width=85%}

## Cost of Each Way

| method | test return | environment steps | weights |
|:---------------|:-----------:|:-----------------:|:-------:|
| random torque | $-1280$ | 0 | 0 |
| DQN, 5 torques | $-134$ | 30 000 | 4741 |
| DDPG | $-132$ | 15 000 | 4481 |
| neuroevolution | $-159$ | 7 680 000 | 41 |

```{=latex}
\begin{center}
\begin{tikzpicture}[font=\scriptsize]
  \draw[->] (0,0) -- (7,0) node[right] {steps (log)}; \foreach \x/\t in {1.2/{DDPG},2.0/{DQN},6.4/{evolution}} {\fill[cblue] (\x,0) circle (2.5pt) node[above] {\t};}
\end{tikzpicture}
\end{center}
```

* Evolution: 500 times more steps, 100 times fewer weights, all runs independent

## Demo E: `05_continuous.ipynb`

* DQN on torque bins, DDPG, neuroevolution
* One trajectory of each from the hanging position

# Choosing and Using

## Which Method

| situation | first choice | watch out |
|:----------------------------|:--------------------------|:------------------------|
| few states and actions | Q-learning, SARSA | exploration |
| small continuous state | tile coding | resolution |
| large state, few actions | DQN family | instability, seeds |
| continuous actions | PPO, SAC, DDPG | tuning |
| cheap simulator, small policy | neuroevolution | sample cost |
| model known | planning, value iteration | model errors |

## Reporting Results Honestly

* Report several seeds, mean **and** spread; one good run proves little
* Evaluate without exploration, on starts not used in training
* Compare at equal budgets: environment steps **and** wall-clock time
* A reward can be gamed: look at the behaviour, not only the number

```{=latex}
\begin{center}
\begin{tikzpicture}[font=\scriptsize]
  \foreach \y in {0.2,0.5,0.35} {\draw[cblue, opacity=0.5] (0,0) .. controls (2,\y) and (3,\y*3) .. (6,\y*2+0.4);}
\end{tikzpicture}
\end{center}
```

## Where It Is Used

```{=latex}
\begin{center}
\begin{tikzpicture}[font=\scriptsize, node distance=2mm]
  \node[fillbox=cblue, text width=1.9cm] (a) {games: Atari, Go};
  \node[fillbox=cgreen, text width=1.9cm, right=of a] (b) {robots: train in simulation};
  \node[fillbox=corange, text width=1.9cm, right=of b] (c) {language models: human feedback};
  \node[fillbox=cred, text width=1.9cm, right=of c] (d) {control: energy, networks};
\end{tikzpicture}
\end{center}
```

* Atari from pixels with one agent design [@mnih2015]
* The **simulation gap**: what works in a simulator may fail outside it
* World models (Class 12, JEPA) give the agent its own simulator

## Who Else Teaches This

* Stanford CS234, CS224R; Berkeley CS285: deep reinforcement learning
* David Silver's course (UCL); the textbook [@sutton2018]
* Texas A&M CSCE 636 (Miikkulainen's slides) and EPFL MICRO-515: neuroevolution
* Neuroevolution book [@risi2025]; Gymnasium environments [@towers2024]

```{=latex}
\begin{center}
\begin{tikzpicture}[font=\scriptsize, node distance=5mm]
  \node[fillbox=cblue] (a) {tables}; \node[fillbox=cgreen, right=of a] (b) {deep RL}; \node[fillbox=corange, right=of b] (c) {evolution};
  \draw[flow] (a) -- (b); \draw[flow, dashed] (b) -- (c);
\end{tikzpicture}
\end{center}
```

## Summary: One Page of Equations

| method | update or operator |
|:---------------|:---------------------------------------------------------------|
| Q-learning | $Q \mathrel{+}= \alpha\,(r + \gamma \max_{a'} Q(s',a') - Q)$ |
| SARSA | $Q \mathrel{+}= \alpha\,(r + \gamma Q(s',a') - Q)$ |
| DQN | squared error to $r + \gamma \max_{a'} Q(s',a';\theta^-)$ |
| REINFORCE | $\nabla J \approx \sum_t \nabla \log \pi(a_t \mid s_t)\, G_t$ |
| DDPG | maximise $Q(s, \mu(s))$ |
| evolution | $v = \theta_{best} + F(\theta_{r_1} - \theta_{r_2})$ |

## Lab 13

| part | task |
|:----:|:---------------------------------------------------------------------|
| A | the Q-learning and SARSA updates on the cliff walk |
| B | tile coding for the mountain car |
| C | the DQN target and the discounted returns of REINFORCE |
| D | a policy network and its fitness; evolve it from an OBLESA start |
| E | home: one training start against ten |

## Key Takeaways (1/2)

* An agent learns from a delayed score and chooses its own data
* Bellman: value here = reward now + discounted value there
* Q-learning is optimistic, SARSA accounts for its exploration
* Continuous spaces need features, networks or direct search

## Key Takeaways (2/2)

* DQN needs a target network and well-scaled targets
* Policy gradients and actor-critics handle continuous actions
* Neuroevolution needs only a score; a good start (OBLESA) helps
* Seeds, equal budgets and unseen starts, or the result means little

<!-- refs:begin -->
## References

:::: {.columns}
::: {.column width="50%"}
\fontsize{5.5}{6.4}\selectfont\setlength{\parskip}{2.5pt}

Hasselt, Hado van, Arthur Guez, and David Silver. 2016. “Deep Reinforcement Learning with Double Q-Learning.” AAAI Conference on Artificial Intelligence.

Lillicrap, Timothy P., Jonathan J. Hunt, Alexander Pritzel, et al. 2016. “Continuous Control with Deep Reinforcement Learning.” International Conference on Learning Representations.

Mnih, Volodymyr, Koray Kavukcuoglu, David Silver, et al. 2015. “Human-Level Control through Deep Reinforcement Learning.” Nature 518: 529–33.

Risi, Sebastian, Yujin Tang, David Ha, and Risto Miikkulainen. 2025. Neuroevolution: Harnessing Creativity in AI Agent Design. MIT Press.

Salimans, Tim, Jonathan Ho, Xi Chen, Szymon Sidor, and Ilya Sutskever. 2017. “Evolution Strategies as a Scalable Alternative to Reinforcement Learning.” arXiv Preprint arXiv:1703.03864.

Schulman, John, Filip Wolski, Prafulla Dhariwal, Alec Radford, and Oleg Klimov. 2017. “Proximal Policy Optimization Algorithms.” arXiv Preprint arXiv:1707.06347.

:::
::: {.column width="50%"}
\fontsize{5.5}{6.4}\selectfont\setlength{\parskip}{2.5pt}

Such, Felipe Petroski, Vashisht Madhavan, Edoardo Conti, Joel Lehman, Kenneth O. Stanley, and Jeff Clune. 2017. “Deep Neuroevolution: Genetic Algorithms Are a Competitive Alternative for Training Deep Neural Networks for Reinforcement Learning.” arXiv Preprint arXiv:1712.06567.

Sutton, Richard S., and Andrew G. Barto. 2018. Reinforcement Learning: An Introduction. 2nd ed. MIT Press.

Towers, Mark, Ariel Kwiatkowski, Jordan Terry, et al. 2024. “Gymnasium: A Standard Interface for Reinforcement Learning Environments.” arXiv Preprint arXiv:2407.17032.

Watkins, Christopher J. C. H., and Peter Dayan. 1992. “Q-Learning.” Machine Learning 8: 279–92.

Williams, Ronald J. 1992. “Simple Statistical Gradient-Following Algorithms for Connectionist Reinforcement Learning.” Machine Learning 8: 229–56.

:::
::::
<!-- refs:end -->
