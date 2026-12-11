---
title: Fundamentos de Aprendizagem Automática
subtitle: "Class 13 — Reinforcement Learning: Discrete and Continuous Worlds"
bibliography: "references.bib"
suppress-bibliography: true
toc: true
toc-depth: 1
section-titles: true
themeoptions:
  - numbering=fraction
  - progressbar=frametitle
---

# Reinforcement Learning

## Roadmap of the Class

```{=latex}
\begin{center}
\begin{tikzpicture}[font=\scriptsize]
  \node[fillbox=cblue, text width=2.0cm] (a) at (0,1.3) {1. RL and the games};
  \node[fillbox=cblue, text width=2.0cm] (b) at (2.5,1.3) {2. Q-learning, SARSA, double Q};
  \node[fillbox=cgreen, text width=2.0cm] (c) at (5,1.3) {3. one continuous space};
  \node[fillbox=corange, text width=2.0cm] (d) at (7.5,1.3) {4. DQN};
  \node[fillbox=corange, text width=2.0cm] (e) at (7.5,0) {5. policy gradients, PPO};
  \node[fillbox=cred, text width=2.0cm] (f) at (5,0) {6. neuroevolution};
  \node[fillbox=cgray, text width=2.0cm] (g) at (2.5,0) {7. choosing and reporting};
  \draw[flow] (a)--(b); \draw[flow] (b)--(c); \draw[flow] (c)--(d); \draw[flow] (d)--(e); \draw[flow] (e)--(f); \draw[flow] (f)--(g);
\end{tikzpicture}
\end{center}
```

* Each step removes one assumption of the previous one
* The worlds are games, from discrete to continuous: tic-tac-toe, Battleship, Connect Four, Flappy Bird, Frogger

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

| term | meaning | Flappy Bird example |
|:--------------|:------------------------------------|:-----------------------------------|
| state $s$ | what the agent observes | height, speed, distance to the pipe, gap |
| action $a$ | what it can do | flap or not |
| reward $r$ | the score of one step | $-1$ on a crash, else 0 |
| policy $\pi$ | rule from state to action | flap when the gap is above |
| return $G$ | discounted sum of rewards | frames survived (as a loss: $-1$ at the crash) |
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
  \node[fillbox=cblue, text width=3.7cm] at (0,1.3) {\textbf{cliff walk, tic-tac-toe}\\ tables: Q-learning};
  \node[fillbox=corange, text width=3.7cm] at (4.4,1.3) {\textbf{putting}\\ bins, or search};
  \node[fillbox=cgreen, text width=3.7cm] at (0,0) {\textbf{mountain car, Flappy Bird}\\ tiles, DQN, neuroevolution};
  \node[fillbox=cred, text width=3.7cm] at (4.4,0) {\textbf{pendulum}\\ DDPG, neuroevolution};
  \node[note] at (0,2.1) {discrete actions}; \node[note] at (4.4,2.1) {continuous actions};
  \node[note, rotate=90] at (-2.4,1.3) {discrete}; \node[note, rotate=90] at (-2.4,0) {continuous};
  \node[note, rotate=90] at (-2.8,0.65) {states};
\end{tikzpicture}
\end{center}
```

* Today we visit all four squares; no game in the class has a continuous action, so the pendulum closes it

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

# The Games

## The Games of the Class

| world | state | action | reward | space |
|:------------------|:------------------------|:--------------------|:---------------------|:------------------|
| cliff walk | cell of a grid | 4 moves | $-1$; cliff $-100$ | disc., disc. |
| putting | distance to the hole | strength in $[0, 1]$ | $-1$ per stroke | disc., cont. |
| mountain car | position, speed | left, none, right | $-1$ per step | cont., disc. |
| pendulum | angle, speed | torque in $[-2, 2]$ | minus the pose cost | cont., cont. |
| tic-tac-toe | 9 cells | a free cell | win, draw, loss | disc., disc. |
| Battleship | shots and hits | one of 100 cells | shots to sink the fleet | disc., disc. |
| Connect Four | 42 cells | one of 7 columns | win, draw, loss | disc., disc. |
| Flappy Bird | height, speed, pipe | flap or not | frames survived | cont., disc. |
| Frogger | cars near the frog | 5 moves | lanes crossed | cont., disc. |

## Toy Worlds

```{=latex}
\begin{center}
\begin{tikzpicture}[font=\scriptsize, scale=0.8]
  % cliff walk
  \foreach \x in {0,...,5} {\foreach \y in {0,...,2} {\draw[gray!60] (\x*0.5,\y*0.5) rectangle ++(0.5,0.5);}}
  \foreach \x in {1,...,4} {\fill[cred!50] (\x*0.5,0) rectangle ++(0.5,0.5);}
  \node at (0.25,0.25) {S}; \node at (2.75,0.25) {G}; \node[note] at (1.5,-0.35) {cliff walk};
  % putting
  \draw (4.2,0.6) -- (7.2,0.6); \fill (4.2,0.6) circle (2pt); \fill[corange] (6.6,0.7) circle (2.5pt);
  \draw[flow, cblue] (6.5,0.9) to[bend right=30] (4.3,0.8); \node[note] at (5.7,-0.35) {putting};
  % mountain car
  \draw[thick] plot[domain=-1.2:0.6, samples=40] ({8.6+\x*1.4}, {0.4*sin(3*\x r)+0.7});
  \fill[corange] (8.0,0.4) circle (2.5pt); \node[note] at (9.0,-0.35) {mountain car};
  % pendulum
  \fill (11.3,1.0) circle (1.5pt); \draw[very thick, corange] (11.3,1.0) -- (11.6,0.35) circle (2.5pt);
  \draw[dashed, cgreen] (11.3,1.0) -- (11.3,1.6); \node[note] at (11.3,-0.35) {pendulum};
\end{tikzpicture}
\end{center}
```

* Small enough to see the whole value function, or one trajectory, on a single plot
* They show the four combinations of discrete and continuous states and actions

## Board Games

```{=latex}
\begin{center}
\begin{tikzpicture}[font=\scriptsize, scale=1.0]
  % tic-tac-toe
  \foreach \x in {0,1,2} {\foreach \y in {0,1,2} {\draw[gray!60] (\x*0.6,\y*0.6) rectangle ++(0.6,0.6);}}
  \node[cblue] at (0.3,1.5) {X}; \node[cred] at (0.9,0.9) {O}; \node[cblue] at (1.5,0.3) {X}; \node[note] at (0.9,-0.4) {tic-tac-toe};
  % battleship
  \foreach \x in {0,...,5} {\foreach \y in {0,...,4} {\draw[gray!60] (3.5+\x*0.4,\y*0.4) rectangle ++(0.4,0.4);}}
  \fill[cred!70] (4.3,1.2) rectangle ++(0.4,0.4); \fill[cred!70] (4.7,1.2) rectangle ++(0.4,0.4); \fill[cblue!30] (5.9,0.4) rectangle ++(0.4,0.4); \fill[cblue!30] (3.5,1.6) rectangle ++(0.4,0.4);
  \node[note] at (4.7,-0.4) {Battleship: hits red, misses blue};
  % connect four
  \foreach \x in {0,...,6} {\foreach \y in {0,...,3} {\draw[gray!60] (7.8+\x*0.4,\y*0.4) circle (0.17);}}
  \fill[cred] (7.8,0) circle (0.17); \fill[cblue] (8.2,0) circle (0.17); \fill[cred] (8.6,0) circle (0.17); \fill[cblue] (8.6,0.4) circle (0.17); \fill[cred] (9.0,0) circle (0.17);
  \node[note] at (9.0,-0.5) {Connect Four};
\end{tikzpicture}
\end{center}
```

* Tic-tac-toe: 4520 positions to move in, solved exactly: the yardstick
* Battleship hides half of the state; Connect Four has $4.5 \times 10^{12}$ positions

## Arcade Games

```{=latex}
\begin{center}
\begin{tikzpicture}[font=\scriptsize, scale=1.25]
  % flappy bird
  \fill[cgreen!60] (2.0,0) rectangle ++(0.5,0.7); \fill[cgreen!60] (2.0,1.6) rectangle ++(0.5,0.9);
  \fill[corange] (0.5,1.1) circle (3pt) node[right=3pt] {bird}; \draw[flow, cblue] (0.5,1.3) -- (0.5,1.7);
  \node[note] at (1.5,-0.4) {Flappy Bird: flap through the gap};
  % frogger
  \foreach \y/\c in {0/cgray,0.5/cblue,1.0/cblue,1.5/cblue} {\fill[\c!25] (5,\y) rectangle ++(3,0.45);}
  \fill[cred] (5.6,1.05) rectangle ++(0.5,0.3); \fill[cred] (7.0,0.55) rectangle ++(0.5,0.3); \fill[cred] (6.2,1.55) rectangle ++(0.5,0.3);
  \fill[cgreen] (6.5,0.1) circle (3pt); \draw[flow] (6.5,0.3) -- (6.5,0.7);
  \node[note] at (6.5,-0.4) {Frogger: cross the lanes};
\end{tikzpicture}
\end{center}
```

* Both are real-time: a new decision every frame, so a bad rule is punished within a second
* Both are played with a few numbers of the JSON state, never with pixels

## Why These Worlds

```{=latex}
\begin{center}
\begin{tikzpicture}[font=\scriptsize]
  \node[fillbox=cblue, text width=2.4cm] (a) at (0,0) {\textbf{toy worlds}\\ every method by hand};
  \node[fillbox=cgreen, text width=2.4cm] (b) at (3.2,0) {\textbf{board games}\\ tables, then features};
  \node[fillbox=corange, text width=2.4cm] (c) at (6.4,0) {\textbf{arcade games}\\ tiles, DQN, evolution};
  \draw[flow] (a)--(b); \draw[flow] (b)--(c);
\end{tikzpicture}
\end{center}
```

* Tables on the toy worlds and tic-tac-toe; networks where the table cannot hold the states
* Each game has an exact or a strong baseline: a solver, a rule, a simple policy
* The demos let you **play** tic-tac-toe against a trained model, and **watch** a population of birds learn

# Value Functions and Planning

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

# Q-Learning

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

# SARSA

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

# Double Q-Learning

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

# Tables on Games

## Games as Worlds: the JSON State

Each game is a server (aigf 1.3.1); an agent reads a JSON state and answers with a JSON action.

```{=latex}
\begin{center}
\begin{tikzpicture}[font=\scriptsize, node distance=7mm]
  \node[fillbox=cgray] (r) {rules module}; \node[fillbox=cblue, right=of r] (j) {JSON state}; \node[fillbox=cgreen, right=of j] (f) {features}; \node[fillbox=corange, right=of f] (n) {small net}; \node[fillbox=cred, right=of n] (a) {action};
  \draw[flow] (r) -- (j); \draw[flow] (j) -- (f); \draw[flow] (f) -- (n); \draw[flow] (n) -- (a);
\end{tikzpicture}
\end{center}
```

* Tic-tac-toe: `{"board": [1,0,0,0,2,0,0,0,0], "player": 1}`, action: a cell
* The training code imports the same rules as the viewer: what the net learns is what the server plays
* No images: a few features of the state, a network of 40 to 150 weights

## Tic-tac-toe: a Table that Fits

* 4520 positions to move in; the exact solver (negamax) shows that all nine first moves draw
* The agent sees the board from its own side: 2282 to 3654 states met in 15 000 games
* The **teacher** decides what the table learns

![](plots/13/b2_ttt_losses.pdf)

## Who Teaches the Table

| teacher | vs random (W/D/L) | vs tactician | vs perfect |
|:------------------|:----------:|:----------:|:----------:|
| random | 87/11/2 | 28/56/16 | 0/68/32 |
| tactician | 67/18/14 | 59/36/6 | 0/70/30 |
| perfect, 30% noise | 90/8/2 | 39/60/2 | 0/100/0 |
| perfect | 52/32/16 | 4/67/29 | 0/98/2 |

* A perfect teacher never shows the mistakes that a table must learn to punish
* Noise in the teacher covers more states and holds against the perfect player

## What the Table Believes

![](plots/13/b3_ttt_first_move.pdf){width=85%}

* Value of each first move after training; every move draws, the table still has favourites

## Battleship: Hidden Information

* The state is what was fired and what was hit; the fleet is hidden: $3^{100}$ shot grids
* The action is one of 100 cells; the rule "fire where most ships still fit" (density) needs 47 shots, random fire 94
* One network with shared weights scores every cell from 5 features: the same weights serve the 100 actions

![](plots/13/b4_battleship.pdf)

## Connect Four: the Table Never Meets a State Twice

![](plots/13/b5_states_met.pdf){width=80%}

* After 1500 games tic-tac-toe meets 0.4 new states per game, Connect Four 1.3: the table never saturates
* $4.5 \times 10^{12}$ positions: the value must be **generalised** from features (a column scorer, 49 weights)

## Demo B: `02_games_discrete.ipynb`

* Sizes of the worlds; the exact tic-tac-toe solver
* Q-learning against four teachers; the first-move values
* Battleship baselines; states met in Connect Four

# Continuous Spaces: Tiles and Flappy Bird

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

![](plots/13/c3_putting_chance.pdf){width=80%}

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

![](plots/13/c1_putting.pdf){width=90%}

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

![](plots/13/c2_mountaincar.pdf)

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

## Flappy Bird: Continuous State, Two Actions

The JSON state has the bird and the pipes; the network sees 4 numbers, not a frame.

```{=latex}
\begin{center}
\begin{tikzpicture}[font=\scriptsize, node distance=5mm]
  \node[fillbox=cblue] (a) {height}; \node[fillbox=cblue, right=of a] (b) {speed}; \node[fillbox=cblue, right=of b] (c) {distance to pipe}; \node[fillbox=cblue, right=of c] (d) {gap centre $-$ bird};
  \node[fillbox=cgreen, below=6mm of b] (e) {flap or not};
  \draw[flow] (a) -- (e); \draw[flow] (b) -- (e); \draw[flow] (c) -- (e); \draw[flow] (d) -- (e);
\end{tikzpicture}
\end{center}
```

* Random flapping: 102 frames; the rule "flap when the gap is above you": 3000
* Reward: 0 per frame and $-1$ on the crash; the table has $8 \times 16^4$ cells at most, tile coding shares them

## Flappy Bird: an Optimistic Table

![](plots/13/c4_flappy_tiles.pdf)

* 8 tilings of 16 tiles: 1500 frames (the cap) at the end, 825 already in the first 20 episodes
* A zero table is **optimistic** (every crash is worse than 0): unvisited actions are tried first
* 4 tiles per side: 160 frames; 5% random flaps: 119, one wrong flap in the gap is fatal

## Demo C: `03_mixed_spaces.ipynb`

* Putting: action bins against evolved strengths
* Mountain car: tile-coding SARSA; Flappy Bird: the JSON state, an optimistic table
* Sweep: bins, tilings and tile size

# DQN: Deep Q-Networks

## Why Tables Stop Working

```{=latex}
\begin{center}
\begin{tikzpicture}[font=\scriptsize, node distance=5mm]
  \node[fillbox=cblue, text width=3cm] (a) {cliff walk\\ $48 \times 4$ entries};
  \node[fillbox=corange, text width=3cm, right=of a] (b) {Flappy Bird, 16 tiles, 8 tilings\\ $4\,600$ weights};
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
  \node[fillbox=cgray] (s) {4 features}; \node[fillbox=cblue, right=of s] (h1) {32, ReLU}; \node[fillbox=cblue, right=of h1] (h2) {32, ReLU};
  \node[fillbox=cgreen, right=of h2, yshift=5mm] (q1) {$Q(s, \text{stay})$}; \node[fillbox=cgreen, right=of h2, yshift=-5mm] (q2) {$Q(s, \text{flap})$};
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
  \node[fillbox=cred, text width=2.6cm] (f) at (0,0) {every 250 steps: $\theta^- \gets \theta$};
  \draw[flow] (a)--(b); \draw[flow] (b)--(c); \draw[flow] (c)--(d); \draw[flow] (d)--(e); \draw[flow] (e)--(f); \draw[flow] (f)--(a);
\end{tikzpicture}
\end{center}
```

* Network (4, 32, 32, 2): 1282 weights, Keras 3 on JAX; one step costs 0.76 ms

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

![](plots/13/d3_huber.pdf){width=75%}

* Quadratic near zero, linear for large errors: one bad target cannot dominate
* Rewards of order 1 keep the errors in the quadratic zone

## The Reward Is Part of the Method

![](plots/13/d1_reward.pdf)

* Sparse ($-1$ on the crash): the bird flaps above the gap and learns nothing, 160 frames after 15 000 steps
* Shaped ($-0.1$ per 25 pixels from the gap centre, $-2$ on the crash): the best checkpoint reaches 1393 of 1500 (2 seeds)

## DQN, Taken Apart

![](plots/13/d2_dqn_flappy.pdf)

* Frames survived on new pipes (cap 1500), mean of 2 seeds, 15 000 steps

## DQN: the Numbers

| variant | at the end | mean of 10 checkpoints | best checkpoint |
|:--------------------|:------:|:------:|:------:|
| DQN | 301 | 757 | 1393 |
| double DQN | 287 | 646 | 1410 |
| no replay | 1500 | 981 | 1500 |
| no target network | 116 | 667 | 1500 |

* Training is not monotone and 2 seeds rank nothing: keep checkpoints, **report seeds**
* The sparse-reward run never leaves 160: a bad reward costs more than a missing stabiliser

## DQN on Tic-tac-toe, Against the Table

| moves | lost to random (of 60) | lost to perfect (of 60) |
|:-----:|:------:|:------:|
| 2 500 | 12.5 | 45.5 |
| 10 000 | 1.5 | 9.5 |
| 15 000 | 0.5 | 29.5 |
| 20 000 | 2.5 | 11.5 |

* 20 000 moves and 1961 weights; the table of Demo B needed 70 000 moves and 2282 states
* The loss against the perfect agent jumps from one evaluation to the next: pick a checkpoint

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

# Policy Gradients and PPO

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
* Policy: the same 5-6-1 network on every cell (43 weights), a softmax over the cells not yet fired at

## The Baseline

Compare each return with the typical one: subtract the mean, divide by the spread.

![](plots/13/d4_reinforce.pdf){width=85%}

* Battleship, 100 actions, one 5-6-1 network scoring each cell: 64 shots with the baseline, 86 without (3 seeds, 200 fleets); the density rule needs 47
* REINFORCE is slow: 200 fleets are few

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

![](plots/13/d3_ppo.pdf){width=88%}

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

## Keras 3, the CPU and the NPU

* Keras 3 runs on JAX, TensorFlow or PyTorch with the same code (`KERAS_BACKEND`); the class uses JAX on the CPU
* The nets have 40 to 2000 weights: one training step takes 0.76 ms, one action 0.46 ms (`predict_on_batch`)
* A GPU or NPU pays when a batch is large; here the copy to the device costs more than the work
* The NPU of an AMD APU runs trained networks (inference); it has no Keras training path
* Neuroevolution needs no gradient: only forward passes, in NumPy, one process per core

## Demo D: `04_deep_rl.ipynb`

* DQN on Flappy Bird: sparse against shaped reward; parts removed one by one
* DQN on tic-tac-toe; REINFORCE on Battleship with and without a baseline
* The backend, the CPU and the NPU

# NeuroEvolution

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

* Tic-tac-toe 79 weights, Battleship 43, Connect Four 49, Flappy Bird 37, Frogger 149; pendulum 41
* Inputs: features of the JSON state, never pixels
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

![](plots/13/e1_designs.pdf)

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

## Neuroevolution Is RL with a Black-Box Return

```{=latex}
\begin{center}
\begin{tikzpicture}[font=\scriptsize, node distance=6mm]
  \node[fillbox=cblue] (w) {weights $\theta$}; \node[fillbox=cgreen, right=of w] (g) {play games}; \node[fillbox=corange, right=of g] (f) {fitness = one number}; \node[fillbox=cred, right=of f] (o) {JADE, EGWO};
  \draw[flow] (w) -- (g); \draw[flow] (g) -- (f); \draw[flow] (f) -- (o); \draw[flow] (o.south) -- ++(0,-5mm) -| (w.south);
\end{tikzpicture}
\end{center}
```

* The reward of RL becomes a fitness: **what you score is what you get**
* A game agent in three lines: features of the JSON state, a small net, a fitness over simulated games
* The cost: many games per generation; they run in parallel, one per core

## Designing the Fitness

| game | fitness (minimised) | what it teaches |
|:------------|:--------------------------------|:--------------------------|
| tic-tac-toe | lost leaves of the game tree | never lose |
| Battleship | mean shots on fixed fleets | sink fast |
| Connect Four | minus the score against a pool | win |
| Flappy Bird | minus frames survived, 3 layouts | stay alive |
| Frogger | minus the score, life penalty | cross, not hide |

* Fixed layouts make the fitness repeatable; the test uses layouts never seen in training

## Tic-tac-toe in Three Sessions

```{=latex}
\begin{center}
\begin{tikzpicture}[font=\scriptsize, node distance=6mm]
  \node[fillbox=cblue, text width=2.6cm] (a) {1. moves: openings, forced wins and blocks, last moves};
  \node[fillbox=cgreen, text width=2.6cm, right=of a] (b) {2. tournament: the earlier champions, a tactician, a noisy perfect agent};
  \node[fillbox=corange, text width=2.6cm, right=of b] (c) {3. the perfect agent: lost games in the whole tree};
  \draw[flow] (a) -- (b); \draw[flow] (b) -- (c);
\end{tikzpicture}
\end{center}
```

* Network: 11 features per cell, one net for the nine cells, 79 weights
* Each session starts from the population of the one before, and the best earlier nets replace its worst members
* The labels of session 1 come from the exact solver (4520 positions)

## The Three Sessions, Measured

![](plots/13/e3_ttt_sessions.pdf)

* Left: the best fitness of each session; right: the exact lost share after each step

## The Three Sessions: the Numbers

| step | lost vs the perfect agent | lost vs any opponent |
|:------------|:-----:|:-----:|
| moves | 0.127 | 0.020 |
| round 1 | 0.000 | 0.000 |
| round 2 | 0.000 | 0.000 |
| round 4 | 0.000 | 0.000 |
| perfect | 0.000 | 0.000 |

* Share of lost leaves in the whole game tree: 0 of 112 as X and 0 of 607 as O, against any opponent
* The champion: 193/200 against random, no loss to the tactician, 200 draws with the perfect agent

## The Hall of Fame Plays

![](plots/13/e3_ttt_hall.pdf)


## Is the Curriculum Needed?

40 generations in every arm, 3 seeds (the lost share of the game tree).

| curriculum | vs perfect | vs any |
|:----------------------------|:-----:|:-----:|
| session 3 only | 0.000 | 0.000 |
| sessions 1 + 3 | 0.000 | 0.000 |
| sessions 1 + 2 + 3 | 0.000 | 0.000 |
| the same, raw 18-input net | 0.289 | 0.263 |

* With good features the curriculum is insurance, not a necessity: all three arms solve it
* The features matter more: a raw net with the same sessions still loses 26 to 29% of the leaves

## Flappy Bird: Initial Designs

![](plots/13/e5_flappy_inits.pdf){width=85%}

* 37 weights, 416 evaluations in every arm, 5 seeds; the band is worst to best seed

## Flappy Bird: the Initial Designs, Measured

| start | best at generation 0 | generations to the cap | frames, new layouts |
|:--------|:------:|:------:|:------:|
| OBLESA | 1329 | 1 | 1388 |
| Sobol | 609 | 5 | 1436 |
| random | 1213 | 3 | 1448 |

* OBLESA starts best and reaches the cap first, but the test layouts do not follow: 3 starts, 5 seeds, differences within noise
* JADE 1388, DE 1486, EGWO 1374 frames: the task is easy; do not rank algorithms on it

## Flappy Bird: k Frames Instead of the Speed

![](plots/13/e5_flappy_frames.pdf)

* Without the speed one frame cannot tell a rise from a fall; $k$ frames can, at 31, 49 and 67 weights
* Here the gap rule needs no speed: 1413 frames with none, 1454 with 2 frames, 1437 with 3, 1388 with all four features

## Three More Neuroevolved Agents

* **Battleship**: the 43-weight cell scorer needs 43.7 shots on new fleets; the density rule 48.1, random 96.8
* **Connect Four**: the 49-weight column scorer beats random 100/0/0 and holds the tactician 50/50/0
* **Frogger**: 149 weights, one output per move

| fitness | score | laps | decisions survived |
|:------------------------|:---:|:---:|:---:|
| return, $-5$ per life | 210 | 1.7 | 150 |
| return, no penalty | 193 | 1.3 | 153 |
| return $+ 0.5$ per decision | 113 | 0.7 | 224 |

* A bonus for surviving teaches to wait: 224 decisions, 0.7 laps; the plain return scores best (3 seeds)

## Battleship: the Evolved Cell Scorer

![](plots/13/e6_battleship.pdf)

* From 47.4 shots in the first generation to 40.8 on the training fleets; 43.7 on new ones

## When the Curve Stalls: Inputs First, Then Size

```{=latex}
\begin{center}
\begin{tikzpicture}[font=\scriptsize, node distance=5mm]
  \node[fillbox=cred, text width=2.2cm] (a) {flat curve};
  \node[fillbox=corange, text width=2.2cm, right=of a] (b) {change the inputs};
  \node[fillbox=cblue, text width=2.2cm, right=of b] (c) {change the size};
  \node[fillbox=cgreen, text width=2.2cm, right=of c] (d) {then the search};
  \draw[flow] (a) -- (b); \draw[flow] (b) -- (c); \draw[flow] (c) -- (d);
\end{tikzpicture}
\end{center}
```

* The optimiser can only weight what the net sees: a feature that is missing cannot be found by more generations
* Whole boards in a plain MLP lose the neighbours of a cell: describe the world in features of cells or columns, or in a learned code
* Then the size: 6 hidden units for 40 weights; the 8-number code needed a hidden layer of 8

## Encode the Board, Evolve in the Code

```{=latex}
\begin{center}
\begin{tikzpicture}[font=\scriptsize, node distance=6mm]
  \node[fillbox=cgray] (b) {board $6\times7\times2$}; \node[fillbox=cblue, right=of b] (e) {conv encoder}; \node[fillbox=cgreen, right=of e] (z) {code $z$ (8 or 16)}; \node[fillbox=corange, right=of z] (p) {evolved policy}; \node[fillbox=cred, right=of p] (a) {column};
  \draw[flow] (b) -- (e); \draw[flow] (e) -- (z); \draw[flow] (z) -- (p); \draw[flow] (p) -- (a);
  \node[note, below=2mm of z] {a decoder rebuilds the board: training without labels};
\end{tikzpicture}
\end{center}
```

* The encoder is trained once on 9113 positions, then frozen; evolution sees only $z$
* Like a JEPA, the policy works in the code space, not on the pixels of the board

## The Board Autoencoder

![](plots/13/e7_autoencoder.pdf)

* Reconstruction loss after 40 epochs: 0.099 with 8 numbers, 0.048 with 16

## Does the Code Help?

![](plots/13/e7_latent_curves.pdf)

* Score against the pool of random and tactician, best of the population

## Does the Code Help? The Numbers

| input | weights | vs random | vs tactician |
|:------------------------|:----:|:-----:|:-----:|
| 6 column features | 49 | 59/0/1 | 60/0/0 |
| code of 8 only | 135 | 56/0/4 | 30/0/30 |
| code of 16 only | 295 | 52/0/8 | 30/0/30 |
| code of 8 + columns | 129 | 60/0/0 | 48/0/12 |

* A code that only reconstructs does not carry what the tactician sees (a win here, a block there): code only stalls; the hand features win here
* Next: train the encoder to predict the outcome or the next move, not only to rebuild

## Activation, Range and Selection

![](plots/13/e7_knobs.pdf)

| search | mean (of 40) | worst | best |
|:------------------|:---:|:---:|:---:|
| tanh $[-3, 3]$, best | 30.8 | 22.5 | 40.0 |
| tanh $[-3, 3]$, prob | 22.2 | 18.5 | 25.5 |
| ReLU $[-3, 3]$, best | 27.7 | 20.5 | 39.0 |
| ReLU $[0, 1]$, best | 27.7 | 20.5 | 39.0 |
| ReLU $[0, 1]$, prob | 22.3 | 20.5 | 24.0 |

* ReLU on $[0, 1]$ and on $[-3, 3]$ are the same search: a ReLU net decides the same when all weights are scaled
* Probabilistic OBLESA selection keeps diversity and a tighter spread, but a lower mean at this budget; 3 seeds are few

## Battleship: a Learned Map

![](plots/13/e6_map.pdf)

* The head of the encoder predicts the hidden fleet from the shots: loss 0.237 against 0.456 for the average map

## Battleship: Which Input

| input | weights | shots on 12 new fleets |
|:--------------------------------|:----:|:-----:|
| 4 simple features | 37 | 48.9 |
| 4 simple + predicted ship map | 43 | 49.5 |
| placement count + 4 simple | 43 | 47.8 |

* The learned map matches the hand-made placement count within the noise, and it replaces a hand-made count: the same features as in Demo B, without its rule

## Frogger: Did the Inputs Matter?

| input | score | laps |
|:------------------------------|:----:|:----:|
| direction of the lane (12-8-5) | 217 | 2.0 |
| speed of the lane (12-8-5) | 210 | 1.7 |
| speed, hidden 16 (12-16-5) | 193 | 1.7 |
| speed, 2 frames (24-8-5) | 170 | 1.3 |

* Mean of 3 seeds, 100 generations: no input or size unlocks more; the curve is flat because of the fitness, not the net

## Failure: a Fitness that Teaches the Wrong Thing

![](plots/13/e8_frogger.pdf)

* The frog bred with a survival bonus waits longer (224 decisions) and scores 113, the lowest of the three
* Test the champion on the **game's** score, not on the fitness it was bred on

# Connect Four, Round 2: What Helped and What Did Not

## Why the First Fitness Was Weak

```{=latex}
\begin{center}
\begin{tikzpicture}[font=\scriptsize, node distance=6mm]
  \node[fillbox=cred, text width=3.3cm] (a) {one scalar per game: win, draw or loss};
  \node[fillbox=cgray, text width=3.3cm, right=of a] (b) {the tactician: a weak yardstick, most nets look alike};
  \node[fillbox=cgreen, text width=3.3cm, right=of b] (c) {alpha-beta solver: depth 4 (3 ms), depth 6 (16 ms per move)};
  \draw[flow] (a) -- (b); \draw[flow] (b) -- (c);
\end{tikzpicture}
\end{center}
```

* A game of about 20 moves yields one number: selection almost has no slope, as when a teacher only says "pass" or "fail"
* A graded yardstick separates the nets: the solver searches 4 or 6 moves ahead and grades a net by how often it still loses

## The Same Curriculum as Tic-tac-toe

```{=latex}
\begin{center}
\begin{tikzpicture}[font=\scriptsize, node distance=6mm]
  \node[fillbox=cblue, text width=3.3cm] (a) {1. puzzles: 600 positions labelled by the solver (opening, tactics, middle, closing)};
  \node[fillbox=cgreen, text width=3.3cm, right=of a] (b) {2. tournament against the pool and the hall of fame};
  \node[fillbox=corange, text width=3.3cm, right=of b] (c) {3. games against the depth-4 search};
  \draw[flow] (a) -- (b); \draw[flow] (b) -- (c);
\end{tikzpicture}
\end{center}
```

* Each session starts from the population of the one before, as for tic-tac-toe
* Session 1 is cheap (5 s), session 3 is the expensive one (14 to 23 min)

## A Fitness for Every Move

* Score of one move: $\text{score}(a_t) = Q(s_t, a_t) - \max_a Q(s_t, a)$, the **regret**, always $\le 0$; $Q$ from the solver at depth 4
* Fitness: minus the mean over the net's **own** moves, plus a small terminal $\pm 1$: a perfect move costs 0, a blunder costs a lot
* Every move carries a signal and a bad move subtracts: a coach who corrects each move, not one who reads the final score
* Compare with RL: a per-step signal like a TD error or an advantage, but selection still uses it, not a gradient

## Round 2: the Numbers

| 98 games, seed 0 | vs ab4 W/D/L | vs ab6 W/D/L |
|:------------------------|:---:|:---:|
| S1 puzzles | 14/5/79 | 11/8/79 |
| classic S3, JADE | 23/7/68 | 14/11/73 |
| classic S3, EGWO | 26/7/65 | 20/8/70 |
| regret, JADE, final | 33/2/63 | 20/10/68 |
| regret, JADE, seed 1 | 23/10/65 | 18/7/73 |
| JEPA head `after` | 3/0/95 | 0/0/98 |
| JEPA head `after+col` | 26/5/67 | 10/5/83 |

* The regret fitness wins most against ab4 (33), but a second seed gives 23: the gain over S3 is within seed noise

## Round 2: Wins per Session

![](plots/13/e7_c4_curve.pdf)

* Wins against ab4 after each session: S1, S2 rounds 1 to 3, S3; regret: S4 rounds 1 to 3, final
* Curves rise slowly and stay below 35 of 98: no arm beats a depth-4 search

## A World Encoding Tried: JEPA

```{=latex}
\begin{center}
\begin{tikzpicture}[font=\scriptsize, node distance=6mm]
  \node[fillbox=cblue, text width=2.4cm] (a) {board $s$, then encoder $E$ (conv, 16-d)};
  \node[fillbox=cgreen, text width=2.4cm, right=of a] (b) {predictor with the action $a$};
  \node[fillbox=corange, text width=2.4cm, right=of b] (c) {target: EMA of $E$ on $s'$};
  \draw[flow] (a) -- (b); \draw[flow] (b) -- (c);
\end{tikzpicture}
\end{center}
```

* VICReg terms (variance, covariance) prevent collapse: std per dimension 0.503, effective rank 15.85 of 16; reconstruction AE 11.1, random 8.6
* The predictor reaches MSE 0.0045 against 0.012 for copying the code: 2.7 times better

## Does the Code Carry Tactics?

![](plots/13/e7_c4_probes.pdf)

* MCC of a linear probe on the frozen code: the raw 84 board cells beat every 16-d code on every probe (solver sign: 0.548 against 0.395 JEPA, 0.418 AE)
* A 64-d code gains nothing; the imagined board is right on 0.92 of the cells, a copy of the current board on 0.988: a blurry sketch

## So the Value Head on the Code Fails

![](plots/13/e7_c4_final.pdf)

* The head `after` reads the code only: it loses nearly every game, puzzle accuracy 0.515 against 0.651 with hand features
* Lesson: invest in the yardstick, the fitness and hand-made features before the representation

## Breeding and Mutation That Did Not Help

* **Permutation symmetry**: renaming the hidden units leaves the function unchanged, like seating the same guests in another order
* Plain crossover mixes slot 1 of A with slot 1 of B, which may hold other features: the child blends nothing
* Aligned crossover matches the slots first (Hungarian matching); the function test passes
* Equal budget, 3 seeds: tic-tac-toe $-0.930$ against $-0.932$, Connect Four $-0.807$ against $-0.819$; `EmptySpaceMutation`: 2 of 12 runs worse

## What Broke Neuroevolution, and What Next

| | evolution | deep RL |
|:------------|:--------------|:--------------|
| credit | one scalar per episode | a signal per step |
| samples | whole games per net | each step reused |
| dimension | grows hard with weights | gradient scales |
| network | same | same, only the update rule differs |

* Next: the regret fitness on all moves, the solver as yardstick, hand-made features; then a gradient for the part that needs many weights

## Demo E: `05_neuroevolution.ipynb`

* The three initial designs, spacing measured with torann
* The genomes; tic-tac-toe in three sessions, the hall of fame, the curriculum removed
* Flappy Bird: OBLESA, Sobol and random; JADE, DE and EGWO; $k$ frames
* Battleship, Connect Four, Frogger and a fitness that teaches the wrong thing; Connect Four round 2 (solver yardstick, regret fitness, JEPA probes, read from `c4_results.csv`); the board autoencoder, a learned ship map; activation, range and OBLESA selection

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

![](plots/13/f1_pendulum.pdf){width=85%}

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

## Demo F: `06_continuous.ipynb`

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
| D | a cell-scoring network for tic-tac-toe and its fitness; evolve it |
| E | home: games against the tactician as fitness, or the whole game tree |

## Key Takeaways (1/2)

* An agent learns from a delayed score and chooses its own data
* Bellman: value here = reward now + discounted value there
* Q-learning is optimistic, SARSA accounts for its exploration
* Continuous spaces need features, networks or direct search

## Key Takeaways (2/2)

* DQN needs a good reward, a target network and checkpoints; shaping can matter more than either
* Policy gradients and actor-critics handle continuous actions
* Neuroevolution needs only a score: features of the JSON state, a small net, a fitness that teaches the right thing
* Three sessions (moves, tournament, perfect agent) solve tic-tac-toe; good features matter more than the curriculum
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
