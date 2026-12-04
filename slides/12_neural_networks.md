---
title: Fundamentos de Aprendizagem Automática
subtitle: "Class 12 — Networks with Structure: CNN, RNN, the Transformer and JEPA"
bibliography: "references.bib"
suppress-bibliography: true
---

# From the MLP to Structure

## Where We Left Off

```{=latex}
\begin{center}
\begin{tikzpicture}[font=\scriptsize]
  \node[fillbox=cblue, text width=3.4cm] (a) {\textbf{Class 05: the MLP}\\ layers, backpropagation, training};
  \node[fillbox=cgreen, text width=3.4cm, right=8mm of a] (b) {\textbf{Class 12: structure}\\ build what we know about the data into the network};
  \node[fillbox=corange, text width=2.4cm, below=7mm of b] (c) {images $\to$ CNN\\ sequences $\to$ RNN\\ tokens $\to$ transformer};
  \draw[->] (a) -- (b); \draw[->] (b) -- (c);
\end{tikzpicture}
\end{center}
```

* An MLP knows nothing about the shape of its input
* Today: three ways to tell it what the data look like

## Roadmap of the Class

| Part | Question | Methods |
|:--------------|:------------------------------------|:----------------------------------------|
| **MLP limits** | what can a dense layer not do? | shuffled pixels, shifted digits |
| **CNN** | how do we use the neighbourhood? | convolution, pooling, filters |
| **RNN** | how do we use the order? | hidden state, backpropagation through time |
| **LSTM, GRU** | how do we remember? | gates, cell state |
| **Transformer** | how do we look at everything at once? | attention, positions, blocks |
| **JEPA** | how do we learn without labels? | masks, predictor, slow target |
| **Choosing** | which one for which data? | cost, data size, baselines |

<!-- defines: filter, feature map, stride, padding, pooling, receptive field, hidden state, gate, token, attention, query, key, value, embedding, patch, context encoder, target encoder, collapse -->

## Terminology

| term | meaning | example |
|:-------------------|:------------------------------------------|:-----------------------------|
| filter | small weight array slid over the input | a $3 \times 3$ edge detector |
| feature map | output of one filter at every position | $6 \times 6$ map |
| stride, padding | step of the filter; zeros added at the border | $S = 2$, $P = 1$ |
| pooling | summarise a block by its maximum or mean | $2 \times 2$ max |
| receptive field | input pixels that one unit sees | $5 \times 5$ after two layers |
| hidden state | the memory a recurrent layer carries | $h_t$ |
| gate | a number in $(0, 1)$ that scales a signal | forget gate |
| token | one element of a sequence | a word, an hour |
| attention | weighted average of the values | weights sum to 1 |
| query, key, value | what is asked, what is offered, what is returned | $Q$, $K$, $V$ |
| embedding | token turned into a vector | 32 numbers per word |
| patch | small square of an image used as a token | $2 \times 2$ pixels |

## Notation N12: the Critical Symbols

Other symbols are defined where they are used.

| symbol | meaning | shape | example |
|:---------------------|:-----------------------------------|:-----------------------:|:-----------|
| $F$, $P$, $S$ | filter size, padding, stride | scalar | 3, 0, 1 |
| $T$, $t$ | number of steps, step index | scalar | 24 |
| $x_t$, $h_t$ | input ($d$ values), hidden state ($u$ units) | $d$, $u$ | $u = 32$ |
| $W$, $U$ | input weights, recurrent weights | $u \times d$, $u \times u$ | |
| $i_t$, $f_t$, $o_t$, $c_t$ | LSTM gates and cell state | $u$ | 0.82, 1.62 |
| $z_t$, $r_t$ | update, reset gates (GRU) | $u$ | 0.82 |
| $Q$, $K$, $V$ | queries, keys, values (key size $d_k$) | $T \times d_k$ | $d_k = 2$ |
| $A$ | attention weights, rows sum to 1 | $T \times T$ | 0.40, 0.20 |


## Where an MLP Fails: Count the Weights

A dense layer has $(HWC + 1)\,h$ weights on an $H \times W \times C$ image.

:::: {.columns}
::: {.column width="46%"}
| image | inputs | $h = 1000$ |
|:--------------------------------------------------|:----------------|:-----------------------|
| digits $8 \times 8$ | 64 | 65 000 |
| MNIST $28 \times 28$ | 784 | 785 000 |
| photo $224 \times 224 \times 3$ | 150 528 | 150 529 000 |
:::
::: {.column width="52%"}
![](plots/12/m1_params_image.pdf)
:::
::::

* A photo: 150 million weights in one layer (Demo M1)

## Where an MLP Fails: It Ignores the Neighbours

Shuffle the pixels with one fixed permutation: the MLP loses nothing.

:::: {.columns}
::: {.column width="52%"}
![](plots/12/m2_shuffled.pdf)
:::
::: {.column width="46%"}
| digits | test accuracy |
|:-----------------------------------------------|:-------------------------------------------|
| original | 0.969 |
| pixels shuffled | 0.974 |
:::
::::

* A dense layer has no notion of "next to" (Demo M2)

## Where an MLP Fails: A Moved Digit Is a New Digit

Train on centred digits; test on digits moved by up to $s$ pixels.

:::: {.columns}
::: {.column width="46%"}
| max shift $s$ | MLP accuracy |
|:----------------------------------------------:|:--------------------------------------------:|
| 0 | 0.969 |
| 1 | 0.399 |
| 2 | 0.215 |
:::
::: {.column width="52%"}
![](plots/12/m2_shift.pdf)
:::
::::

* One pixel of shift: accuracy 0.97 to 0.40
* Every pixel has its own weights: a moved stroke is new

## Three Kinds of Structure

```{=latex}
\begin{center}
\begin{tikzpicture}[font=\scriptsize]
  \node[fillbox=cblue, text width=3.0cm] (a) {\textbf{neighbours matter}\\ images, audio\\ $\to$ \textbf{convolution}};
  \node[fillbox=cgreen, text width=3.0cm, right=5mm of a] (b) {\textbf{order matters}\\ series, text\\ $\to$ \textbf{recurrence}};
  \node[fillbox=corange, text width=3.0cm, right=5mm of b] (c) {\textbf{any pair matters}\\ long text, code\\ $\to$ \textbf{attention}};
  \node[fillbox=cgray, text width=9.6cm, below=5mm of b] (d) {the structure is a constraint on the weights: fewer parameters, the right invariance};
\end{tikzpicture}
\end{center}
```

* Each assumption removes weights and data needs
* A wrong assumption cannot be trained away

# Convolutional Networks

## The Idea: One Small Filter, Slid Everywhere

A **filter** is a small array of weights, applied at every position.

```{=latex}
\begin{center}
\begin{tikzpicture}[x=0.62cm, y=0.62cm, font=\scriptsize]
  \foreach \i/\v in {0/1, 1/2, 2/0, 3/-1, 4/3} {
    \node[draw, minimum size=0.6cm, fill=cblue!12] at (\i,0) {$\v$};
  }
  \node[left] at (-0.6,0) {$x$};
  \foreach \i/\v in {0/1, 1/3, 2/-3} {
    \node[draw, minimum size=0.6cm, fill=cgreen!15] at (\i+1,-2) {$\v$};
  }
  \node[left] at (0.4,-2) {$y$};
  \draw[thick, corange] (-0.35,-0.35) rectangle (2.35,0.35);
  \draw[->, corange, thick] (1,-0.45) -- (1,-1.55);
  \node[right, corange] at (4.8,-1) {filter $w = (1, 0, -1)$};
\end{tikzpicture}
\end{center}
```

* $y_i = \sum_{j} w_j\, x_{i+j}$; first output: $(+1)(1) + (0)(2) + (-1)(0) = 1$

## A Convolution by Hand

Signal $x = (1, 2, 0, -1, 3)$, filter $w = (1, 0, -1)$ (difference of the two neighbours).

```{=latex}
\begin{center}
\begin{tikzpicture}[x=0.55cm, y=0.55cm, font=\scriptsize]
  \foreach \i/\v in {0/1, 1/2, 2/0, 3/-1, 4/3} { \node[draw, minimum size=0.5cm, fill=cblue!12] at (\i,0) {$\v$}; }
  \draw[thick, corange] (-0.32,-0.32) rectangle (2.32,0.32);
  \draw[thick, cgreen, dashed] (0.68,-0.4) rectangle (3.32,0.4);
  \draw[thick, cred, dotted] (1.68,-0.48) rectangle (4.32,0.48);
  \foreach \i/\v/\c in {0/1/corange, 1/3/cgreen, 2/-3/cred} { \node[draw=\c, thick, minimum size=0.5cm, fill=\c!10] at (\i+1,-1.5) {$\v$}; }
  \node[left] at (-0.5,0) {$x$}; \node[left] at (0.5,-1.5) {$y$};
\end{tikzpicture}
\end{center}
```

| $i$ | window | $y_i = \sum_j w_j x_{i+j}$ | $y_i$ |
|:-------------:|:----------------------|:------------------------------------------|:-------------:|
| 1 | $(1, 2, 0)$ | $(+1)(1) + (0)(2) + (-1)(0)$ | $+1$ |
| 2 | $(2, 0, -1)$ | $(+1)(2) + (0)(0) + (-1)(-1)$ | $+3$ |
| 3 | $(0, -1, 3)$ | $(+1)(0) + (0)(-1) + (-1)(3)$ | $-3$ |

* Deep learning calls this a convolution; mathematically it is the cross-correlation (the filter is not flipped)
* The same three weights produced all three outputs (Demo C1)

## Two Dimensions: Three Filters on a Digit

The filter is now an $F \times F$ array sliding in two directions.

![](plots/12/c1_kernels.pdf)

* Vertical edge: rows $(1, 0, -1)$, $(2, 0, -2)$, $(1, 0, -1)$
* Blur: nine weights of $1/9$; an $8 \times 8$ digit gives a $6 \times 6$ map

## How Big Is the Output?

How many positions fit? Filter $F$, input $L$, $P$ zeros per side, step $S$, output length $L_{out}$.

```{=latex}
\begin{center}
\begin{tikzpicture}[x=0.42cm, y=0.42cm, font=\scriptsize]
  \foreach \i in {0,...,7} { \node[draw, minimum size=0.4cm, fill=cblue!12] at (\i,0) {}; }
  \foreach \i in {-1,8} { \node[draw, minimum size=0.4cm, fill=cgray!25] at (\i,0) {\scriptsize 0}; }
  \draw[thick, corange] (-0.35,-0.35) rectangle (1.35,0.35);
  \draw[<->] (-0.4,0.9) -- node[above] {$L + 2P$} (7.4,0.9);
  \draw[->, corange, thick] (0.5,-0.7) -- node[below] {step $S$} (2.5,-0.7);
  \node[corange, right] at (8.6,0) {filter $F$};
\end{tikzpicture}
\end{center}
```

<!-- derivation: conv-size -->
$$
\begin{aligned}
\text{last start} &= L + 2P - F && \text{(definition)} \\
\text{starts} &= 0, S, 2S, \dots, mS \le L + 2P - F && \text{(definition)} \\
L_{out} &= m + 1 && \text{(definition)}
\end{aligned}
$$

(result) $m = \lfloor (L + 2P - F)/S \rfloor$; $L = 8$, $F = 3$, $P = 0$, $S = 1$ gives $L_{out} = 6$

## Output Size: the Formula and Keras

:::: {.columns}
::: {.column width="46%"}
| $L$ | $F$ | $P$ | $S$ | $L_{out}$ | Keras |
|:--------------:|:--------------:|:--------------:|:--------------:|:------------------:|:--------------:|
| 8 | 3 | 0 | 1 | 6 | 6 |
| 8 | 3 | 1 | 1 | 8 | 8 |
| 8 | 3 | 0 | 2 | 3 | 3 |
| 28 | 5 | 0 | 1 | 24 | 24 |
| 28 | 3 | 1 | 2 | 14 | 14 |
| 224 | 7 | 3 | 2 | 112 | 112 |
:::
::: {.column width="52%"}
![](plots/12/c1_out_size.pdf)
:::
::::

* $P = (F - 1)/2$ with $S = 1$ keeps the size ("same" padding)

## Channels and Weights

$C$ channels in; $C'$ filters of size $F \times F \times C$, one bias each.

<!-- derivation: conv-params
symbols:
  C: {kind: scalar}
  C_prime: {kind: scalar}
  F: {kind: scalar}
defs:
  C_prime: "8"
  F: "3"
  C: "1"
-->
$$
\begin{aligned}
m_{conv} &= C'\,(F\,F\,C + 1) && \text{(definition)} \\
&= 8\,(3 \cdot 3 \cdot 1 + 1) && \text{(substitute)} \\
&= 80 && \text{(evaluate)}
\end{aligned}
$$

(result) 80 weights for any image size; dense: 4 160

```{=latex}
\begin{center}
\begin{tikzpicture}[x=0.5cm, y=0.5cm, font=\scriptsize]
  \foreach \k in {0,1,2} { \draw[fill=cblue!15] (\k*0.25,\k*0.25) rectangle (\k*0.25+1.6,\k*0.25+1.6); }
  \node[below] at (1,-0.2) {input $C$};
  \foreach \k in {0,1,2,3} { \draw[fill=corange!20] (4+\k*0.3,\k*0.3) rectangle (4+\k*0.3+0.9,\k*0.3+0.9); }
  \node[below] at (5,-0.2) {$C'$ filters};
  \foreach \k in {0,1,2,3} { \draw[fill=cgreen!20] (8+\k*0.3,\k*0.3) rectangle (8+\k*0.3+1.6,\k*0.3+1.6); }
  \node[below] at (9,-0.2) {output $C'$};
  \draw[->, thick] (2.4,0.9) -- (3.8,0.9); \draw[->, thick] (5.6,0.9) -- (7.8,0.9);
\end{tikzpicture}
\end{center}
```

## Same Weights Everywhere: Equivariance

If the digit moves by $s$, the feature map moves by $s$.


<!-- derivation: conv-equivariance -->
$$
\begin{aligned}
y_i &= \sum_j w_j\, x_{i+j} && \text{(definition)} \\
x'_i &= x_{i-s} && \text{(definition)} \\
y'_i &= \sum_j w_j\, x'_{i+j} && \text{(definition)} \\
&= \sum_j w_j\, x_{i-s+j} && \text{(definition)} \\
&= y_{i-s} && \text{(identity)}
\end{aligned}
$$

(result) a shifted input gives a shifted output (Demo C2)

## Pooling: a Little Invariance

**Max pooling** keeps the largest value of each $2 \times 2$ block.

```{=latex}
\begin{center}
\begin{tikzpicture}[x=0.6cm, y=0.6cm, font=\scriptsize]
  \foreach \r/\c/\v in {0/0/1, 0/1/3, 0/2/0, 0/3/2, 1/0/4, 1/1/2, 1/2/1, 1/3/0} {
    \node[draw, minimum size=0.55cm, fill=cblue!10] at (\c,-\r) {$\v$};
  }
  \draw[thick, corange] (-0.35,0.35) rectangle (1.35,-1.35);
  \draw[thick, cgreen] (1.65,0.35) rectangle (3.35,-1.35);
  \node[draw, minimum size=0.55cm, fill=corange!25] at (6,-0.5) {$4$};
  \node[draw, minimum size=0.55cm, fill=cgreen!25] at (7,-0.5) {$2$};
  \draw[->, thick] (4,-0.5) -- node[above] {max} (5.2,-0.5);
\end{tikzpicture}
\end{center}
```

* A one-pixel shift changes the map by 0.77 before, 0.34 after (Demo C2)

## Stride and the Limit of Equivariance

Stride $S > 1$ computes only every $S$-th position.

![](plots/12/c2_stride.pdf){width=80%}

* Shift 2: mismatch 0; shift 1: mismatch 3 (Demo C2)
* A strided CNN is only approximately equivariant

## The Receptive Field Grows with Depth

A unit of layer $L$ sees $r_L = 1 + \sum_{l \le L} (F_l - 1) \prod_{m < l} S_m$ pixels.

:::: {.columns}
::: {.column width="46%"}
| layers | $r$ |
|:-----------------------------------------------------------------------|:-------------------:|
| $3 \times 3$ | 3 |
| two $3 \times 3$ | 5 |
| three $3 \times 3$ | 7 |
| $3 \times 3$, pool 2, $3 \times 3$ | 8 |
| 3, pool, 3, pool, 3 | 18 |
:::
::: {.column width="52%"}
![](plots/12/c2_receptive.pdf)
:::
::::

* Two $3 \times 3$ layers see a $5 \times 5$ patch with 18 weights, not 25
* Pooling grows the field faster (Demo C2)

## Learning the Filter: the Gradient

Write $g_i = \partial \mathcal{L} / \partial y_i$; in $y_i = \sum_{j'} w_{j'} x_{i+j'}$ only the term $j' = j$ depends on $w_j$: $\partial y_i / \partial w_j = x_{i+j}$.

```{=latex}
\begin{center}
\begin{tikzpicture}[x=0.75cm, y=0.8cm, font=\scriptsize]
  \foreach \i in {0,...,5} { \node[draw, circle, inner sep=1pt, fill=cblue!12] (x\i) at (\i,0) {\scriptsize $x_{\i}$}; }
  \foreach \i in {0,...,3} { \node[draw, circle, inner sep=1pt, fill=cgreen!15] (y\i) at (\i+1,1.3) {\scriptsize $y_{\i}$}; }
  \foreach \i in {0,...,3} {
    \pgfmathtruncatemacro{\a}{\i+1} \pgfmathtruncatemacro{\b}{\i+2}
    \draw[corange, thick] (x\i) -- (y\i);
    \draw[cgreen, thick] (x\a) -- (y\i);
    \draw[cred, thick] (x\b) -- (y\i);
  }
  \node[corange, right] at (5.3,0.9) {$w_0$}; \node[cgreen, right] at (5.3,0.55) {$w_1$}; \node[cred, right] at (5.3,0.2) {$w_2$};
\end{tikzpicture}
\end{center}
```

<!-- derivation: conv-gradient -->
$$
\begin{aligned}
\frac{\partial \mathcal{L}}{\partial w_j} &= \sum_i \frac{\partial \mathcal{L}}{\partial y_i}\,\frac{\partial y_i}{\partial w_j} && \text{(chain rule)} \\
&= \sum_i g_i\, x_{i+j} && \text{(definition of the layer)}
\end{aligned}
$$

(result) a correlation; `jax.grad` agrees (Demo C2)

## A Small CNN

```{=latex}
\begin{center}
\begin{tikzpicture}[font=\scriptsize, node distance=3mm]
  \node[fillbox=cgray, text width=0.9cm] (i) {image $8{\times}8{\times}1$};
  \node[fillbox=cblue, text width=1.15cm, right=of i] (c1) {conv 3x3\\ 8 filters\\ ReLU};
  \node[fillbox=cgreen, text width=0.9cm, right=of c1] (p1) {pool 2\\ $4{\times}4{\times}8$};
  \node[fillbox=cblue, text width=1.15cm, right=of p1] (c2) {conv 3x3\\ 16 filters\\ ReLU};
  \node[fillbox=cgreen, text width=0.9cm, right=of c2] (p2) {pool 2\\ $2{\times}2{\times}16$};
  \node[fillbox=corange, text width=1.2cm, right=of p2] (d) {flatten 64\\ dense 10\\ softmax};
  \draw[flow] (i) -- (c1); \draw[flow] (c1) -- (p1); \draw[flow] (p1) -- (c2); \draw[flow] (c2) -- (p2); \draw[flow] (p2) -- (d);
\end{tikzpicture}
\end{center}
```

* 1 898 weights against 6 570 for the MLP
* Trained as in Class 05: loss, backpropagation, Adam

## What the First Layer Learns

![](plots/12/c3_filters.pdf)

* Eight $3 \times 3$ filters after training: edges and blobs
* Deeper layers combine them into strokes and loops

## MLP against CNN on the Digits

:::: {.columns}
::: {.column width="46%"}
| model | weights | test accuracy |
|:-----------------------------|:------------------------:|:--------------------------------------:|
| MLP | 6 570 | 0.969 |
| CNN | 1 898 | 0.974 |
| CNN, pool | 5 130 | 0.977 |
:::
::: {.column width="52%"}
![](plots/12/c3_accuracy.pdf)
:::
::::

* Mean of 3 seeds: the CNN matches the MLP with a third of the weights
* The difference appears when the digit moves

## Shifted Digits: the CNN Helps, Not Enough

:::: {.columns}
::: {.column width="50%"}
| shift | MLP | CNN | + pool |
|:----------------------:|:----------------------:|:----------------------:|:----------------------:|
| 0 | 0.969 | 0.974 | 0.977 |
| 1 | 0.399 | 0.567 | 0.599 |
| 2 | 0.215 | 0.294 | 0.370 |
:::
::: {.column width="48%"}
![](plots/12/c4_shift.pdf)
:::
::::

* `Flatten` keeps positions; the global pool (+ pool) drops them

## Data Augmentation: Show the Shifts

Four copies of each digit, three shifted by up to 2 pixels.

| test shift | MLP | CNN 8--16 | CNN + global pool |
|:----------------------:|:---------------:|:--------------------:|:---------------------------------:|
| 0 | 0.963 | 0.962 | 0.969 |
| 1 | 0.872 | 0.924 | 0.935 |
| 2 | 0.877 | 0.887 | 0.921 |

* Every model gains; the pooled CNN most (0.37 to 0.92 at $s = 2$)
* Augmentation is free structure

## Variants: What Matters in the Architecture

:::: {.columns}
::: {.column width="46%"}
| CNN variant | weights | $s = 0$ | $s = 1$ |
|:-----------------------------|:--------------------:|:--------------------:|:--------------------:|
| 1 filter | 180 | 0.833 | 0.388 |
| 4 filters | 690 | 0.953 | 0.465 |
| no pool | 11 498 | 0.971 | 0.422 |
| 8--16 | 1 898 | 0.970 | 0.569 |
| 16--32 | 6 090 | 0.978 | 0.534 |
:::
::: {.column width="52%"}
![](plots/12/c4_variants.pdf)
:::
::::

* One filter reads 83%; pooling beats width on shifts (Demo C4)

## From LeNet to ResNet

* **LeNet** [@lecun1998]: the design of this class
* **AlexNet** [@krizhevsky2012]: ReLU, GPUs, ImageNet 2012
* **ResNet** [@he2016]: skip connection $y = x + F(x)$
* **BatchNorm**: rescale each channel per minibatch
* **1-D convolution**: audio and series

## Where CNNs Are Used

:::: {.columns}
::: {.column width="58%"}
| task | example |
|:--------------|:------------------------|
| classify | defects on a part |
| detect | pedestrians, signs |
| segment | organs in a scan |
| 1-D signals | vibration, heartbeat |
:::
::: {.column width="40%"}
![](../assets/clips/12/ultrasound.jpg){width=100%}

\tiny Photo: Harrison Keely, CC BY 4.0
:::
::::

* Data on a grid, where a pattern means the same wherever it is

## DEMO C1--C4: `02_convolution.ipynb`, `03_cnn_digits.ipynb`

Demos 12b, 12c: convolution by hand, CNN against MLP.

# Recurrent Networks

## Order Matters: Sequences

A **sequence**: observations whose order carries information.

```{=latex}
\begin{center}
\begin{tikzpicture}[x=0.5cm, y=0.5cm, font=\scriptsize]
  \draw[thick, cblue] (0,0.2) .. controls (1,1.2) and (2,-0.4) .. (3,0.6) .. controls (4,1.3) and (5,0) .. (6,0.5);
  \node[below] at (3,-0.5) {temperatures};
  \foreach \i/\w in {0/the, 1/cat, 2/sat} { \node[draw, fill=cgreen!15, minimum size=0.55cm, inner sep=2pt] at (8.5+2.0*\i,0.3) {\w}; }
  \node[below] at (10.5,-0.5) {words};
  \draw[thick, corange] (14,0.3) -- (14.4,1.0) -- (14.8,-0.2) -- (15.2,0.9) -- (15.6,-0.3) -- (16,0.8) -- (16.4,0.1) -- (16.8,0.5);
  \node[below] at (15.4,-0.5) {sound};
\end{tikzpicture}
\end{center}
```

| data | one element $x_t$ | question |
|:-----------------------|:--------------------------------|:-----------------------------------|
| room temperature | five readings of one hour | what in six hours? |
| text | a word | which topic? what next word? |

* An MLP on a window of $T$ values has $T\,d$ inputs
* A pattern learned at step 5 is lost at step 9

## The Hidden State

A recurrent layer reads one element at a time and keeps a **hidden state** $h_t$.

```{=latex}
\begin{center}
\begin{tikzpicture}[font=\scriptsize, node distance=7mm]
  \node[fillbox=cblue, minimum width=1.0cm] (h1) {$h_1$};
  \node[fillbox=cblue, minimum width=1.0cm, right=of h1] (h2) {$h_2$};
  \node[fillbox=cblue, minimum width=1.0cm, right=of h2] (h3) {$h_3$};
  \node[right=7mm of h3] (dots) {$\cdots$};
  \node[fillbox=cblue, minimum width=1.0cm, right=7mm of dots] (hT) {$h_T$};
  \node[below=6mm of h1] (x1) {$x_1$}; \node[below=6mm of h2] (x2) {$x_2$}; \node[below=6mm of h3] (x3) {$x_3$}; \node[below=6mm of hT] (xT) {$x_T$};
  \node[left=6mm of h1] (h0) {$h_0 = 0$};
  \node[above=6mm of hT, fillbox=corange] (y) {output};
  \draw[flow] (h0) -- (h1); \draw[flow] (h1) -- (h2); \draw[flow] (h2) -- (h3); \draw[flow] (h3) -- (dots); \draw[flow] (dots) -- (hT);
  \draw[flow] (x1) -- (h1); \draw[flow] (x2) -- (h2); \draw[flow] (x3) -- (h3); \draw[flow] (xT) -- (hT); \draw[flow] (hT) -- (y);
\end{tikzpicture}
\end{center}
```

* The **same** weights at every step

## The Recurrent Layer

<!-- derivation: rnn-layer -->
$$
\begin{aligned}
h_t &= \tanh\big(W x_t + U h_{t-1} + b\big) && \text{(definition)} \\
h_0 &= 0 && \text{(definition)}
\end{aligned}
$$

```{=latex}
\begin{center}
\begin{tikzpicture}[font=\scriptsize, node distance=9mm]
  \node[fillbox=cblue, minimum width=2.2cm] (c) {$\tanh(W x_t + U h_{t-1} + b)$};
  \node[left=of c] (x) {$x_t$}; \node[right=of c] (h) {$h_t$};
  \draw[flow] (x) -- (c); \draw[flow] (c) -- (h);
  \draw[flow, cred] (c.south) -- ++(0,-0.5) -| node[pos=0.25, below] {delay: $h_{t-1}$} (c.south west) ;
\end{tikzpicture}
\end{center}
```

* Sizes: $x_t$ is $d$, $h_t$ is $u$, $W$ is $u \times d$, $U$ is $u \times u$
* The simple RNN of Elman [@elman1990]
* Keras stores the transposes (`x @ W + h @ U`)

## An RNN by Hand

$d = 1$, $u = 2$, $W = \begin{pmatrix} 0.5 \\ -0.4 \end{pmatrix}$, $U = \begin{pmatrix} 0.3 & -0.1 \\ 0.2 & 0.4 \end{pmatrix}$, $b = 0$, input $x = (1, -1, 0.5)$.

```{=latex}
\begin{center}
\begin{tikzpicture}[font=\scriptsize]
  \foreach \i/\x/\h in {1/0/{(0.46,\,-0.38)},2/3.8/{(-0.31,\,0.33)},3/7.6/{(0.12,\,-0.13)}} {
    \node[fillbox=cblue, minimum width=2.8cm] (h\i) at (\x,0) {$h_\i = \h$}; }
  \draw[flow] (h1) -- (h2); \draw[flow] (h2) -- (h3);
\end{tikzpicture}
\end{center}
```

| $t$ | $x_t$ | $W x_t$ | $U h_{t-1}$ | $h_t = \tanh(\cdot)$ |
|:-----------:|:-----------:|:---------------------:|:-----------------------:|:-------------------------:|
| 1 | $+1.0$ | $(0.50, -0.40)$ | $(0, 0)$ | $(0.462, -0.380)$ |
| 2 | $-1.0$ | $(-0.50, 0.40)$ | $(0.177, -0.060)$ | $(-0.313, 0.328)$ |
| 3 | $+0.5$ | $(0.25, -0.20)$ | $(-0.127, 0.069)$ | $(0.123, -0.131)$ |

* Keras `SimpleRNN`, same weights: difference $5 \cdot 10^{-8}$ (Demo R1)

## How Many Weights?

```{=latex}
\begin{center}
\begin{tikzpicture}[x=0.5cm, y=0.5cm, font=\scriptsize]
  \foreach \r in {0,1} { \node[draw, minimum size=0.5cm, fill=cblue!20] at (0,-\r) {}; }
  \foreach \r in {0,1} { \foreach \c in {0,1} { \node[draw, minimum size=0.5cm, fill=cgreen!20] at (\c+2.5,-\r) {}; } }
  \foreach \r in {0,1} { \node[draw, minimum size=0.5cm, fill=corange!25] at (5.5,-\r) {}; }
  \node at (0,0.9) {$W$}; \node at (3,0.9) {$U$}; \node at (5.5,0.9) {$b$};
  \node[below] at (0,-1.4) {$u \times d$}; \node[below] at (3,-1.4) {$u \times u$}; \node[below] at (5.5,-1.4) {$u$};
\end{tikzpicture}
\end{center}
```

<!-- derivation: rnn-params
defs:
  u: "2"
  d: "1"
-->
$$
\begin{aligned}
m_{rnn} &= u \cdot d + u \cdot u + u && \text{(definition)} \\
&= u \cdot (d + u + 1) && \text{(factor)} \\
&= 2 \cdot (1 + 2 + 1) && \text{(substitute)} \\
&= 8 && \text{(evaluate)}
\end{aligned}
$$

(result) 8 weights here; $u = 32$, $d = 5$: 1 216 for any $T$ (Demo R1)

## What a Recurrent Net Can Output

```{=latex}
\begin{center}
\begin{tikzpicture}[x=0.45cm, y=0.55cm, font=\scriptsize]
  % many to one
  \foreach \i in {0,...,3} { \node[dot=cblue] (a\i) at (\i,0) {}; }
  \node[dot=corange] (ao) at (3,2) {};
  \foreach \i in {0,...,3} { \draw[->, cgray] (a\i) -- (ao); }
  \node[below] at (1.5,-0.3) {many to one};
  % many to many
  \foreach \i in {0,...,3} { \node[dot=cblue] (b\i) at (\i+6,0) {}; \node[dot=corange] (bo\i) at (\i+6,2) {}; \draw[->, cgray] (b\i) -- (bo\i); }
  \node[below] at (7.5,-0.3) {many to many};
  % one to many
  \node[dot=cblue] (c0) at (12,0) {};
  \foreach \i in {0,...,3} { \node[dot=corange] (co\i) at (\i+12,2) {}; \draw[->, cgray] (c0) -- (co\i); }
  \node[below] at (13.5,-0.3) {one to many};
\end{tikzpicture}
\end{center}
```

| task | example |
|:---------------------|:---------------------------------------------------------------------|
| many to one | topic of a text; the temperature in 6 hours |
| many to many | label every word; next-word prediction ($x_{1..t} \to x_{t+1}$) |
| one to many | caption of an image |

* Our demos are many to one

## Training: Backpropagation Through Time

Unroll into $T$ layers sharing their weights; $a_t = W x_t + U h_{t-1} + b$.

```{=latex}
\begin{center}
\begin{tikzpicture}[font=\scriptsize, node distance=7mm]
  \node[fillbox=cgray] (hp) {$h_{t-1}$};
  \node[fillbox=corange, right=of hp] (a) {$a_t$};
  \node[fillbox=cblue, right=of a] (h) {$h_t$};
  \node[above=2mm of a] (x) {$x_t$};
  \draw[flow] (hp) -- node[above] {$U$} (a); \draw[flow] (x) -- node[left] {$W$} (a); \draw[flow] (a) -- node[above] {$\tanh$} (h);
  \draw[flow, cred] (h.south) to[out=-90, in=-90, looseness=0.6] node[below, pos=0.5] {$\partial h_t / \partial h_{t-1}$} (hp.south);
\end{tikzpicture}
\end{center}
```

<!-- derivation: bptt-step -->
$$
\begin{aligned}
\frac{\partial h_t}{\partial h_{t-1}} &= \frac{\partial \tanh(a_t)}{\partial a_t}\,\frac{\partial a_t}{\partial h_{t-1}} && \text{(chain rule)} \\
&= \mathrm{diag}\big(1 - h_t^2\big)\, U && \text{(identity)}
\end{aligned}
$$

(result) $\tanh'(a) = 1 - \tanh^2(a) \in (0, 1]$

## Gradient Through Many Steps

$\partial h_T / \partial h_t$: the product of the one-step factors.

```{=latex}
\begin{center}
\begin{tikzpicture}[font=\scriptsize, node distance=9mm]
  \node[fillbox=cgray] (h1) {$h_t$}; \node[fillbox=cgray, right=of h1] (h2) {$h_{t+1}$}; \node[right=6mm of h2] (d) {$\cdots$}; \node[fillbox=cblue, right=6mm of d] (hT) {$h_T$};
  \draw[flow] (h1) -- (h2); \draw[flow] (h2) -- (d); \draw[flow] (d) -- (hT);
  \draw[<-, thick, cred] ([yshift=3mm]h1.north) -- node[above] {product of $T - t$ factors} ([yshift=3mm]hT.north);
\end{tikzpicture}
\end{center}
```

<!-- derivation: bptt-product -->
$$
\begin{aligned}
\frac{\partial h_T}{\partial h_t} &= \frac{\partial h_T}{\partial h_{T-1}} \cdots \frac{\partial h_{t+1}}{\partial h_t} && \text{(chain rule)} \\
&= \prod_{k=t+1}^{T} \mathrm{diag}\big(1 - h_k^2\big)\, U && \text{(identity)}
\end{aligned}
$$

(result) the lag is the number of factors; `jax.jacobian` gives 0.115465 both ways (Demo R2)

## Why the Gradient Vanishes or Explodes

Norms: $\lVert \mathrm{diag}(1 - h^2) \rVert \le 1$; $\sigma_{\max}$ is the largest singular value of $U$.

<!-- derivation: bptt-bound -->
$$
\begin{aligned}
\Big\lVert \frac{\partial h_T}{\partial h_t} \Big\rVert &\le \prod_{k=t+1}^{T} \big\lVert \mathrm{diag}(1 - h_k^2) \big\rVert\, \lVert U \rVert && \text{(assumption)} \\
&\le \big(1 \cdot \sigma_{\max}\big)^{T - t} && \text{(assumption)}
\end{aligned}
$$

(result) $\sigma_{\max} < 1$: the bound shrinks, the gradient vanishes; $\sigma_{\max} > 1$: explosion is possible

```{=latex}
\begin{center}
\begin{tikzpicture}[x=0.5cm, y=0.55cm, font=\scriptsize]
  \foreach \k in {0,...,7} { \fill[cgreen!60] (\k*0.7,0) rectangle (\k*0.7+0.5,{0.8^\k}); \fill[cred!60] (\k*0.7+7,0) rectangle (\k*0.7+7.5,{0.35*1.25^\k}); }
  \node[below] at (2.5,0) {$\sigma_{\max} < 1$: shrinks}; \node[below] at (9.5,0) {$\sigma_{\max} > 1$: grows};
\end{tikzpicture}
\end{center}
```

## Vanishing and Exploding: Numbers

:::: {.columns}
::: {.column width="46%"}
| lag | $\rho = 0.5$ | 0.9 | 1.1 | 1.5 |
|:--------------:|:------------------------:|:-----------------------:|:--------------:|:--------------:|
| 1 | 0.5 | 0.90 | 1.10 | 1.50 |
| 5 | 0.026 | 0.39 | 0.94 | 3.64 |
| 10 | 0.001 | 0.12 | 0.62 | 5.18 |
| 20 | $<10^{-3}$ | 0.009 | 0.19 | 6.34 |
| 40 | $\approx 0$ | $\approx 0$ | 0.002 | 1.29 |
:::
::: {.column width="52%"}
![](plots/12/r2_gradient_lag.pdf)
:::
::::

* $U = \rho Q$, $Q$ orthogonal, 32 units: measured $\lVert \partial h_T/\partial h_t \rVert$ for four values of $\rho$
* $\rho = 1.5$ explodes first, then $\tanh$ saturates and it falls: the bound is not tight

## Remedy 1: Clip the Gradient

If $\lVert g \rVert > c$, rescale to norm $c$: $g \leftarrow g \min(1, c / \lVert g \rVert)$.

:::: {.columns}
::: {.column width="46%"}
| SGD lr 0.5, lag 20 | final loss | accuracy |
|:-----------------------------------------|:--------------------------:|:----------------------:|
| no clipping | 2.94 | 0.25 |
| clip norm 1 | 1.03 | 0.52 |
:::
::: {.column width="52%"}
![](plots/12/r2_clipping.pdf)
:::
::::

* Cures explosion [@pascanu2013], not vanishing

## DEMO R1--R2: `04_rnn.ipynb`

Demo 12d: the RNN by hand, gradient against the lag, clipping.

# LSTM and GRU

## A Task That Needs Memory

Step 1 holds one of four symbols, then $T$ steps of noise; answer the symbol (chance 0.25).

```{=latex}
\begin{center}
\begin{tikzpicture}[font=\scriptsize, node distance=4mm]
  \node[fillbox=corange, minimum width=1.0cm] (a) {symbol};
  \node[fillbox=cgray, minimum width=0.9cm, right=of a] (n1) {noise};
  \node[fillbox=cgray, minimum width=0.9cm, right=of n1] (n2) {noise};
  \node[right=3mm of n2] (d) {$\cdots$};
  \node[fillbox=cgray, minimum width=0.9cm, right=3mm of d] (n3) {noise};
  \node[fillbox=cgreen, minimum width=1.0cm, right=8mm of n3] (y) {answer};
  \draw[->, thick, cred] (a.north) to[out=50, in=130] node[above] {lag $T$} (y.north);
\end{tikzpicture}
\end{center}
```

* Only the distance changes with the lag
* A vanilla RNN carries the symbol through $T$ Jacobian products

## The Idea: Write, Keep, Read

The LSTM adds a **cell state** $c_t$. **Gates** scale signals by $(0, 1)$.

```{=latex}
\begin{center}
\begin{tikzpicture}[font=\scriptsize]
  \node[fillbox=cgray, minimum width=8.4cm] (c) at (0,0) {cell state $c_t$: a conveyor belt};
  \node[fillbox=cblue, text width=2.0cm] (f) at (-3,-1.4) {forget $f_t$\\ keep how much?};
  \node[fillbox=cgreen, text width=2.0cm] (i) at (0,-1.4) {input $i_t$\\ write how much?};
  \node[fillbox=corange, text width=2.0cm] (o) at (3,-1.4) {output $o_t$\\ read how much?};
  \draw[flow] (f) -- (f |- c.south); \draw[flow] (i) -- (i |- c.south); \draw[flow] (o |- c.south) -- (o);
\end{tikzpicture}
\end{center}
```

* Each gate is a sigmoid of $x_t$ and $h_{t-1}$

## Building the LSTM, Step by Step

Start from the RNN, $h_t = \tanh(W x_t + U h_{t-1} + b)$: it **rewrites** the whole memory at every step.

| step | question | equation |
|:----:|:------------------------------|:------------------------------------------------|
| 1 | add instead of rewrite | $c_t = c_{t-1} + g_t$ |
| 2 | forget what is old | $c_t = f_t \odot c_{t-1} + g_t$ |
| 3 | choose what to write | $c_t = f_t \odot c_{t-1} + i_t \odot g_t$ |
| 4 | choose what to show | $h_t = o_t \odot \tanh(c_t)$ |
| 5 | who decides? a small layer each | $f_t = \sigma(W_f [x_t, h_{t-1}] + b_f)$, same for $i_t$, $o_t$ |

```{=latex}
\begin{center}
\begin{tikzpicture}[font=\scriptsize]
  \foreach \k/\t/\c in {0/{1: add}/cgray,1/{2: forget}/cblue,2/{3: write}/cgreen,3/{4: read}/corange,4/{5: learn gates}/csky} {
    \node[fillbox=\c, minimum width=1.7cm] (s\k) at (2.1*\k,0) {\t}; }
  \foreach \a/\b in {0/1,1/2,2/3,3/4} { \draw[flow] (s\a) -- (s\b); }
\end{tikzpicture}
\end{center}
```

## LSTM: the Equations

Each gate reads $x_t$ and $h_{t-1}$ ($[\cdot, \cdot]$ joins them):

<!-- derivation: lstm-def -->
$$
\begin{aligned}
i_t, f_t, o_t &= \sigma\big(W_\bullet [x_t, h_{t-1}] + b_\bullet\big) && \text{(let)} \\
g_t &= \tanh\big(W_g [x_t, h_{t-1}] + b_g\big) && \text{(let)} \\
c_t &= f_t \odot c_{t-1} + i_t \odot g_t && \text{(let)} \\
h_t &= o_t \odot \tanh(c_t) && \text{(let)}
\end{aligned}
$$

```{=latex}
\begin{center}
\begin{tikzpicture}[font=\scriptsize, node distance=5mm]
  \node[fillbox=cgray] (x) {$[x_t, h_{t-1}]$};
  \node[fillbox=cblue, right=of x] (g) {gates $i, f, o, g$};
  \node[fillbox=cgreen, right=of g] (c) {$c_t$};
  \node[fillbox=corange, right=of c] (h) {$h_t$};
  \draw[flow] (x) -- (g); \draw[flow] (g) -- (c); \draw[flow] (c) -- (h);
\end{tikzpicture}
\end{center}
```

* $g_t$ is the candidate; $\odot$ is element-wise [@hochreiter1997]

## The LSTM Cell: the Whole Wiring

<!-- nn: nn-lstm -->
```{=latex}
\begin{center}
\resizebox{\ifdim\width>\linewidth\linewidth\else\width\fi}{!}{%
\begin{tikzpicture}[font=\scriptsize,>={Stealth[length=1.8mm]}]
\draw[->,thick,rounded corners=1.5pt,draw=black!75] (0.51,0.00) -- (2.45,0.00);
\draw[->,thick,rounded corners=1.5pt,draw=black!75] (2.90,0.00) -- (6.43,0.00);
\draw[->,thick,rounded corners=1.5pt,draw=cred] (6.88,0.00) -- (11.63,0.00);
\draw[->,thick,rounded corners=1.5pt,draw=black!75] (2.67,-1.80) -- (2.67,-0.23);
\draw[->,thick,rounded corners=1.5pt,draw=black!75] (4.54,-1.80) -- (4.54,-1.05) -- (6.43,-1.05);
\draw[->,thick,rounded corners=1.5pt,draw=black!75] (6.66,-1.80) -- (6.66,-1.28);
\draw[->,thick,rounded corners=1.5pt,draw=black!75] (6.66,-0.83) -- (6.66,-0.23);
\draw[->,thick,rounded corners=1.5pt,draw=black!75] (6.88,0.00) -- (8.65,0.00) -- (8.65,-0.75);
\draw[->,thick,rounded corners=1.5pt,draw=black!75] (9.16,-1.05) -- (10.17,-1.05);
\draw[->,thick,rounded corners=1.5pt,draw=black!75] (10.40,-1.80) -- (10.40,-1.28);
\draw[->,thick,rounded corners=1.5pt,draw=black!75] (10.62,-1.05) -- (11.63,-1.05);
\draw[->,thick,rounded corners=1.5pt,draw=black!75] (0.00,-3.66) -- (0.00,-4.01) -- (2.67,-4.01) -- (2.67,-2.61);
\draw[->,thick,rounded corners=1.5pt,draw=black!75] (0.00,-3.66) -- (0.00,-4.01) -- (4.54,-4.01) -- (4.54,-2.61);
\draw[->,thick,rounded corners=1.5pt,draw=black!75] (0.00,-3.66) -- (0.00,-4.01) -- (6.66,-4.01) -- (6.66,-2.61);
\draw[->,thick,rounded corners=1.5pt,draw=black!75] (0.00,-3.66) -- (0.00,-4.01) -- (10.40,-4.01) -- (10.40,-2.61);
\node[inner sep=0pt,align=center] at (0.00,-0.00) {$c_{t-1}$};
\node[circle,draw=cgray!80!black,fill=cgray!15,thick,inner sep=0pt,minimum width=0.45cm,minimum height=0.45cm,align=center] at (2.67,-0.00) {$\times$};
\node[circle,draw=cgray!80!black,fill=cgray!15,thick,inner sep=0pt,minimum width=0.45cm,minimum height=0.45cm,align=center] at (6.66,-0.00) {$+$};
\node[inner sep=0pt,align=center] at (12.03,-0.00) {$c_t$};
\node[circle,draw=cgray!80!black,fill=cgray!15,thick,inner sep=0pt,minimum width=0.45cm,minimum height=0.45cm,align=center] at (6.66,-1.05) {$\times$};
\node[rectangle,rounded corners=2pt,draw=corange!80!black,fill=corange!15,thick,inner sep=0pt,minimum width=1.03cm,minimum height=0.60cm,align=center] at (8.65,-1.05) {tanh};
\node[circle,draw=cgray!80!black,fill=cgray!15,thick,inner sep=0pt,minimum width=0.45cm,minimum height=0.45cm,align=center] at (10.40,-1.05) {$\times$};
\node[inner sep=0pt,align=center] at (12.03,-1.05) {$h_t$};
\node[rectangle,rounded corners=2pt,draw=csky!80!black,fill=csky!15,thick,inner sep=0pt,minimum width=1.34cm,minimum height=0.81cm,align=center] at (2.67,-2.21) {forget\\$f_t=\sigma$};
\node[rectangle,rounded corners=2pt,draw=csky!80!black,fill=csky!15,thick,inner sep=0pt,minimum width=1.29cm,minimum height=0.81cm,align=center] at (4.54,-2.21) {input\\$i_t=\sigma$};
\node[rectangle,rounded corners=2pt,draw=corange!80!black,fill=corange!15,thick,inner sep=0pt,minimum width=1.85cm,minimum height=0.81cm,align=center] at (6.66,-2.21) {candidate\\$g_t=\tanh$};
\node[rectangle,rounded corners=2pt,draw=csky!80!black,fill=csky!15,thick,inner sep=0pt,minimum width=1.37cm,minimum height=0.81cm,align=center] at (10.40,-2.21) {output\\$o_t=\sigma$};
\node[rectangle,rounded corners=2pt,draw=cgray!80!black,fill=cgray!15,thick,inner sep=0pt,minimum width=1.81cm,minimum height=0.60cm,align=center] at (0.00,-3.36) {$[x_t,h_{t-1}]$};
\node[inner sep=0pt,align=center,text=black!80] at (9.26,0.19) {keep};
\node[inner sep=0pt,align=center,text=black!80] at (7.04,-0.53) {write};
\node[inner sep=0pt,align=center,text=black!80] at (11.13,-0.86) {read};
\end{tikzpicture}}
\end{center}
```
<!-- /nn -->

* Top line: the cell state; only a product and a sum touch it
* All four layers read the same input $[x_t, h_{t-1}]$

## One LSTM Step by Hand

$d = u = 1$, $h_{t-1} = 0.5$, $c_{t-1} = 1$, $x_t = 1$.

:::: {.columns}
::: {.column width="46%"}
| quantity | value |
|:---------------------------------------------------------------|:---------------------------:|
| $i_t = \sigma(1.5)$ | 0.818 |
| $f_t = \sigma(2.0)$ | 0.881 |
| $g_t = \tanh(1.5)$ | 0.905 |
| $o_t = \sigma(1.0)$ | 0.731 |
:::
::: {.column width="52%"}
![](plots/12/g1_lstm_step.pdf)
:::
::::

* $c_t = 0.881 \cdot 1.0 + 0.818 \cdot 0.905 = 1.621$; $h_t = 0.731 \tanh(1.621) = 0.676$
* Keras `LSTM`, same weights: difference $2 \cdot 10^{-8}$ (Demo G1)

## Why the Cell State Keeps the Gradient

```{=latex}
\begin{center}
\begin{tikzpicture}[font=\scriptsize, node distance=10mm]
  \node (a) {$c_{t-1}$};
  \node[draw, circle, fill=cblue!15, inner sep=1pt, right=of a] (m) {$\times f_t$};
  \node[draw, circle, fill=cgreen!15, inner sep=1pt, right=of m] (p) {$+$};
  \node[right=of p] (b) {$c_t$};
  \node[above=5mm of p] (w) {$i_t \odot g_t$};
  \draw[flow, thick, cblue] (a) -- (m); \draw[flow, thick, cblue] (m) -- (p); \draw[flow, thick, cblue] (p) -- (b); \draw[flow] (w) -- (p);
\end{tikzpicture}
\end{center}
```

<!-- derivation: lstm-cell-gradient -->
$$
\begin{aligned}
c_t &= f_t \odot c_{t-1} + i_t \odot g_t && \text{(definition)} \\
\frac{\partial c_t}{\partial c_{t-1}} &= \mathrm{diag}(f_t) && \text{(identity)} \\
\frac{\partial c_T}{\partial c_t} &= \prod_{k=t+1}^{T} \mathrm{diag}(f_k) && \text{(chain rule)}
\end{aligned}
$$

(result) along $c$ only gates in $(0, 1)$ multiply: $f \approx 1$ keeps the gradient

## The Whole Derivative, Honestly

The gates also read $h_{t-1}$, which depends on $c_{t-1}$. Product rule on $c_t = f_t \odot c_{t-1} + i_t \odot g_t$:

<!-- derivation: lstm-full-gradient -->
$$
\begin{aligned}
\frac{\partial c_t}{\partial c_{t-1}} &= \mathrm{diag}(f_t) + D_f + D_{ig} && \text{(product rule)} \\
D_f &= \mathrm{diag}(c_{t-1}) \frac{\partial f_t}{\partial c_{t-1}} && \text{(definition)} \\
D_{ig} &= \frac{\partial (i_t \odot g_t)}{\partial c_{t-1}} && \text{(definition)}
\end{aligned}
$$

```{=latex}
\begin{center}
\begin{tikzpicture}[font=\scriptsize]
  \node[fillbox=cgreen, minimum width=3.4cm] (a) at (0,0) {direct path: $\mathrm{diag}(f_t)$};
  \node[fillbox=cgray, minimum width=5.2cm] (b) at (5.4,0) {paths through $h_{t-1}$ and the gates};
\end{tikzpicture}
\end{center}
```

* Only the **direct** path can stay near 1; the others shrink as in the RNN

## Forget Gates and the Lag

:::: {.columns}
::: {.column width="46%"}
| constant $f$ | lag 20 | lag 50 |
|:----------------------------------:|:---------------------------:|:-----------------------------:|
| 0.5 | $10^{-6}$ | $10^{-15}$ |
| 0.9 | 0.122 | 0.005 |
| 0.95 | 0.358 | 0.077 |
| 0.99 | 0.818 | 0.605 |
| 1.0 | 1 | 1 |
:::
::: {.column width="52%"}
![](plots/12/g1_forget.pdf)
:::
::::

* The layer can learn $f \approx 1$ where it must remember
* Keras starts the forget bias at 1 [@gers2000]

## GRU: Two Gates

The GRU [@cho2014]: $h_t$ blends the old state and a candidate.

<!-- derivation: gru-def -->
$$
\begin{aligned}
z_t &= \sigma(W_z [x_t, h_{t-1}] + b_z) && \text{(let)} \\
r_t &= \sigma(W_r [x_t, h_{t-1}] + b_r) && \text{(let)} \\
\tilde{h}_t &= \tanh\big(W_h x_t + r_t \odot (U_h h_{t-1}) + b_h\big) && \text{(let)} \\
h_t &= z_t \odot h_{t-1} + (1 - z_t) \odot \tilde{h}_t && \text{(let)}
\end{aligned}
$$

```{=latex}
\begin{center}
\begin{tikzpicture}[font=\scriptsize, node distance=5mm]
  \node[fillbox=cgray] (hp) {$h_{t-1}$};
  \node[fillbox=cblue, right=of hp] (z) {gates $z, r$};
  \node[fillbox=corange, right=of z] (c) {$\tilde{h}_t$};
  \node[fillbox=cgreen, right=of c] (h) {$h_t$};
  \draw[flow] (hp) -- (z); \draw[flow] (z) -- (c); \draw[flow] (c) -- (h);
  \draw[flow, cgray] (hp.north) to[out=50, in=130] node[above] {copy if $z = 1$} (h.north);
\end{tikzpicture}
\end{center}
```

* $z_t$ keeps old state; $r_t$ gates what the candidate reads

## The GRU Cell: the Whole Wiring

<!-- nn: nn-gru -->
```{=latex}
\begin{center}
\resizebox{\ifdim\width>\linewidth\linewidth\else\width\fi}{!}{%
\begin{tikzpicture}[font=\scriptsize,>={Stealth[length=1.8mm]}]
\draw[->,thick,rounded corners=1.5pt,draw=black!75] (0.53,0.00) -- (6.24,0.00);
\draw[->,thick,rounded corners=1.5pt,draw=cred] (6.69,0.00) -- (8.27,0.00);
\draw[->,thick,rounded corners=1.5pt,draw=black!75] (8.72,0.00) -- (9.27,0.00);
\draw[->,thick,rounded corners=1.5pt,draw=black!75] (0.53,0.00) -- (2.12,0.00) -- (2.12,-0.95);
\draw[->,thick,rounded corners=1.5pt,draw=black!75] (2.12,-2.05) -- (2.12,-1.40);
\draw[->,thick,rounded corners=1.5pt,draw=black!75] (2.34,-1.17) -- (3.34,-1.17);
\draw[->,thick,rounded corners=1.5pt,draw=black!75] (5.22,-1.17) -- (8.27,-1.17);
\draw[->,thick,rounded corners=1.5pt,draw=black!75] (8.50,-0.95) -- (8.50,-0.23);
\draw[->,thick,rounded corners=1.5pt,draw=black!75] (6.47,-2.05) -- (6.47,-0.23);
\draw[->,thick,rounded corners=1.5pt,draw=black!75] (7.17,-2.45) -- (8.50,-2.45) -- (8.50,-1.40);
\draw[->,thick,rounded corners=1.5pt,draw=black!75] (0.00,-3.91) -- (0.00,-4.26) -- (2.12,-4.26) -- (2.12,-2.86);
\draw[->,thick,rounded corners=1.5pt,draw=black!75] (0.00,-3.91) -- (0.00,-4.26) -- (6.47,-4.26) -- (6.47,-2.86);
\node[inner sep=0pt,align=center] at (0.00,-0.00) {$h_{t-1}$};
\node[circle,draw=cgray!80!black,fill=cgray!15,thick,inner sep=0pt,minimum width=0.45cm,minimum height=0.45cm,align=center] at (6.47,-0.00) {$\times$};
\node[circle,draw=cgray!80!black,fill=cgray!15,thick,inner sep=0pt,minimum width=0.45cm,minimum height=0.45cm,align=center] at (8.50,-0.00) {$+$};
\node[inner sep=0pt,align=center] at (9.67,-0.00) {$h_t$};
\node[circle,draw=cgray!80!black,fill=cgray!15,thick,inner sep=0pt,minimum width=0.45cm,minimum height=0.45cm,align=center] at (2.12,-1.17) {$\times$};
\node[rectangle,rounded corners=2pt,draw=corange!80!black,fill=corange!15,thick,inner sep=0pt,minimum width=1.88cm,minimum height=0.85cm,align=center] at (4.28,-1.17) {candidate\\$\tilde h_t=\tanh$};
\node[circle,draw=cgray!80!black,fill=cgray!15,thick,inner sep=0pt,minimum width=0.45cm,minimum height=0.45cm,align=center] at (8.50,-1.17) {$\times$};
\node[rectangle,rounded corners=2pt,draw=csky!80!black,fill=csky!15,thick,inner sep=0pt,minimum width=1.33cm,minimum height=0.81cm,align=center] at (2.12,-2.45) {reset\\$r_t=\sigma$};
\node[rectangle,rounded corners=2pt,draw=csky!80!black,fill=csky!15,thick,inner sep=0pt,minimum width=1.40cm,minimum height=0.81cm,align=center] at (6.47,-2.45) {update\\$z_t=\sigma$};
\node[rectangle,rounded corners=2pt,draw=cgray!80!black,fill=cgray!15,thick,inner sep=0pt,minimum width=1.81cm,minimum height=0.60cm,align=center] at (0.00,-3.61) {$[x_t,h_{t-1}]$};
\node[inner sep=0pt,align=center,text=black!80] at (7.48,0.19) {keep};
\node[inner sep=0pt,align=center,text=black!80] at (6.66,-1.41) {$z_t$};
\node[inner sep=0pt,align=center,text=black!80] at (7.83,-2.26) {$1-z_t$};
\end{tikzpicture}}
\end{center}
```
<!-- /nn -->

* One state only; $z_t$ and $1 - z_t$ share one budget between old and new

## Why the GRU Keeps the Gradient

Look at the direct path of $h_t = z_t \odot h_{t-1} + (1 - z_t) \odot \tilde{h}_t$, gates and candidate held fixed.

<!-- derivation: gru-gradient -->
$$
\begin{aligned}
\frac{\partial h_t}{\partial h_{t-1}} &= \mathrm{diag}(z_t) && \text{(assumption)} \\
\frac{\partial h_T}{\partial h_t} &= \prod_{k=t+1}^{T} \mathrm{diag}(z_k) && \text{(chain rule)}
\end{aligned}
$$

```{=latex}
\begin{center}
\begin{tikzpicture}[font=\scriptsize]
  \foreach \k/\t in {0/{$h_t$},1/{$h_{t+1}$},2/{$h_{t+2}$},3/{$h_T$}} { \node[fillbox=cgreen, minimum width=1.2cm] (h\k) at (2.4*\k,0) {\t}; }
  \draw[flow] (h0) -- node[above] {$z$} (h1); \draw[flow] (h1) -- node[above] {$z$} (h2); \draw[flow, dashed] (h2) -- (h3);
\end{tikzpicture}
\end{center}
```

* $z \approx 1$: the old state is copied and the gradient passes

## One GRU Step by Hand

$d = u = 1$, $h_{t-1} = 0.5$, $x_t = 1$, all weights 1, biases 0.

:::: {.columns}
::: {.column width="46%"}
| quantity | value |
|:-----------------------------------------------------------------|:-------------------------:|
| update $z_t$ | 0.818 |
| reset $r_t$ | 0.818 |
| candidate $\tilde{h}_t$ | 0.887 |
| state $h_t$ | 0.571 |
:::
::: {.column width="52%"}
![](plots/12/g1_gru_step.pdf)
:::
::::

* $h_t = 0.818 \cdot 0.5 + 0.182 \cdot 0.887$
* Keras `GRU`: difference $3 \cdot 10^{-8}$ (Demo G1)

## Counting Weights: RNN, LSTM, GRU

Four weight sets for the LSTM, three for the GRU.

<!-- derivation: gate-params -->
$$
\begin{aligned}
m_{lstm} &= 4\,u\,(d + u + 1) && \text{(definition)} \\
m_{gru} &= 3\,(u\,d + u\,u + 2u) && \text{(definition)}
\end{aligned}
$$

(result) $u = 16$, $d = 5$: 1 408 and 1 104 (plus 68 for the head)

![](plots/12/r1_params.pdf){width=40%}


## Memory Against the Lag

:::: {.columns}
::: {.column width="46%"}
| lag | RNN | LSTM | GRU |
|:----------------------:|:----------------------:|:----------------------:|:----------------------:|
| 10 | 1.00 | 1.00 | 1.00 |
| 20 | 1.00 | 1.00 | 1.00 |
| 40 | 0.26 | 1.00 | 0.51 |
| 60 | 0.24 | 0.75 | 0.25 |
:::
::: {.column width="52%"}
![](plots/12/g2_memory_lag.pdf)
:::
::::

* Mean of 3 seeds, 32 units; chance 0.25
* The LSTM lasts longest; all fail at some lag (Demo G2)

## What the Gates Actually Do

:::: {.columns}
::: {.column width="52%"}
![](plots/12/g2_gates.pdf)
:::
::: {.column width="46%"}
* LSTM, lag 20, accuracy 1.00
* Mean forget gate 0.76, input gate 0.52
* Best unit: forget gates multiply to 0.028
:::
::::

* Gates are not clean switches: look before you explain

## Using Them in Practice

* **Stack** layers; **bidirectional** if the whole input is known
* **Dropout**; clip the gradient at norm 1
* **LSTM or GRU**: try both; the GRU is smaller
* **Seq2seq** [@bahdanau2015]: one vector is the bottleneck
* Still sequential: no parallel steps

## Where LSTM and GRU Are Used

:::: {.columns}
::: {.column width="58%"}
| task | input $\to$ output |
|:----------------|:------------------------------|
| maintenance | vibration $\to$ wear alarm |
| forecasting | load, weather $\to$ next hours |
| streaming | sensor sample $\to$ decision |
| small devices | audio $\to$ wake word |
:::
::: {.column width="40%"}
![](../assets/clips/12/turbine.jpg){width=62%}

\tiny Photo: U.S. Department of Energy, public domain
:::
::::

* One sample at a time, fixed memory: fits streams and small hardware

## Forecasting a Room Temperature: the Protocol

Room 1, six hours ahead (Demo G3).

```{=latex}
\begin{center}
\begin{tikzpicture}[font=\scriptsize, x=0.1cm, y=0.5cm]
  \fill[cblue!20] (0,0) rectangle (70,1); \fill[corange!30] (70,0) rectangle (85,1); \fill[cgreen!25] (85,0) rectangle (100,1);
  \node at (35,0.5) {train 70\% (2 282 windows)}; \node at (77.5,0.5) {valid.}; \node at (92.5,0.5) {test};
  \draw[->, thick] (0,-0.3) -- (100,-0.3) node[right] {time};
  \draw[thick, cred] (30,1.2) rectangle (36,1.9) node[right] {window: 24 h};
\end{tikzpicture}
\end{center}
```

* Input: 24 hours of five temperatures; target: the change of room 1
* Chronological split; metric: MAE in °C on the test part
* Baselines: persistence, yesterday, ridge on the window

## Forecasting: Does a Recurrent Net Win?

:::: {.columns}
::: {.column width="46%"}
| model | test MAE (°C) |
|:-----------------------------------------------|:-------------------------------------------:|
| persistence | 0.450 |
| same hour yesterday | 0.430 |
| ridge on the window | **0.358** |
| RNN, 16 units | $0.422 \pm 0.046$ |
| LSTM, 16 units | $0.854 \pm 0.056$ |
| GRU, 16 units | $0.909 \pm 0.061$ |
:::
::: {.column width="52%"}
![](plots/12/g3_forecast.pdf)
:::
::::

* Three seeds; no recurrent model beats ridge
* LSTM: 0.41 °C on training, 0.85 °C on test
* The test hours are 2.5 standard deviations warmer than the training mean
* A linear model extrapolates; a saturating network does not

## DEMO G1--G3: `05_lstm_gru.ipynb`

Demo 12e: LSTM and GRU steps by hand, memory against the lag, gates, a room forecast.

## A Nonlinear Series: Lorenz

The room temperature is almost linear, so ridge wins. A nonlinear system is where recurrence pays off (Demo F1).

![](plots/12/f1_series.pdf){width=70%}

* Lorenz system, three coupled equations; we see only $x$, plus noise
* Target: $x$ ten steps ahead; 20 000 points, chronological split
* Metric: RMSE (the standard deviation of $x$ is 1)

## Recurrent Layers on the Lorenz Series

:::: {.columns}
::: {.column width="46%"}
| model | test RMSE |
|:----------------------------------------|:--------------------------------------------------:|
| persistence | 1.342 |
| ridge on the window | 0.992 |
| MLP on the window | $0.499 \pm 0.019$ |
| RNN, 32 units | $0.408 \pm 0.016$ |
| LSTM, 32 units | $0.406 \pm 0.032$ |
| **GRU, 32 units** | $\mathbf{0.388} \pm 0.012$ |
:::
::: {.column width="52%"}
![](plots/12/f1_forecast.pdf)
:::
::::

* Ridge explains almost nothing; every network halves the error
* The three recurrent layers are close: the seed spread is as large as the gap

## Freeze the Encoders, Train an MLP Head

Three trained recurrent layers see the same window in three ways (Demo F2).

```{=latex}
\begin{center}
\begin{tikzpicture}[font=\scriptsize, node distance=6mm]
  \node[fillbox=cgray] (x) {window};
  \node[fillbox=cblue, right=12mm of x, yshift=8mm] (r) {RNN, 32};
  \node[fillbox=cgreen, right=12mm of x] (l) {LSTM, 32};
  \node[fillbox=corange, right=12mm of x, yshift=-8mm] (g) {GRU, 32};
  \node[fillbox=cgray, right=12mm of l] (c) {concat, 96};
  \node[fillbox=cred, right=of c] (h) {Dense 32};
  \node[fillbox=cgray, right=of h] (o) {$\hat y$};
  \draw[flow] (x) -- (r); \draw[flow] (x) -- (l); \draw[flow] (x) -- (g);
  \draw[flow] (r) -- (c); \draw[flow] (l) -- (c); \draw[flow] (g) -- (c);
  \draw[flow] (c) -- (h); \draw[flow] (h) -- (o);
  \node[below=3mm of g] {frozen: not trained again};
  \node[below=3mm of h, yshift=-8mm] {trained: 3 137 weights};
\end{tikzpicture}
\end{center}
```

* Each encoder is a trained regressor without its last `Dense` layer
* `encoder.trainable = False`: Keras keeps its 8 800 weights fixed
* The head sees 96 numbers per window and learns how to combine them

## Stacked Model: Result

The three encoders are frozen; the last two rows train a head on their 96 features.

:::: {.columns}
::: {.column width="46%"}
| model | test RMSE |
|:-----------------------------------------|:-------------------------------------------------:|
| GRU (best) | $0.388 \pm 0.012$ |
| average | $0.367 \pm 0.014$ |
| linear head | $0.360 \pm 0.006$ |
| **MLP head** | $\mathbf{0.345} \pm 0.004$ |
:::
::: {.column width="52%"}
![](plots/12/f2_stack.pdf)
:::
::::

* The head beats the best single layer and the average
* The hidden layer matters: 0.360 with a linear head
* Encoder weights unchanged (Demo F2)

## DEMO F1--F2: `08_forecast_stack.ipynb`

Demo 12h: the Lorenz series, three recurrent layers, frozen encoders with an MLP head.

# Attention

## The Bottleneck

A recurrent layer squeezes everything it has read into $h_t$.

* Step 1 reaches step 100 through 99 products
* Old and new content compete for $u$ numbers
* **Attention**: every step looks back at every other step
* Step 100 reads step 1 in one hop

## Attention Is a Soft Lookup

A dictionary returns the value of the matching key. Attention returns a **weighted average**.

```{=latex}
\begin{center}
\begin{tikzpicture}[font=\scriptsize, node distance=5mm]
  \node[fillbox=cblue, text width=1.3cm] (q) {query $q$\\ what I need};
  \node[fillbox=cgreen, text width=1.3cm, right=14mm of q] (k) {keys $K$\\ what each offers};
  \node[fillbox=corange, text width=1.3cm, right=10mm of k] (v) {values $V$\\ what each holds};
  \node[fillbox=cgray, text width=2.3cm, below=6mm of k] (w) {weights $A$\\ softmax of $q \cdot k_j$};
  \draw[flow] (q) -- (k); \draw[flow] (k) -- (w); \draw[flow] (w) -| (v);
  \node[note, below=2mm of w] {output $= \sum_j A_j v_j$};
\end{tikzpicture}
\end{center}
```

* Soft lookup: every key contributes, in proportion to its match

## Query, Key, Value

The tokens are the rows of $X$ ($T \times d$). Each is projected three times: what it asks, offers, returns.

```{=latex}
\begin{center}
\begin{tikzpicture}[font=\scriptsize, node distance=7mm]
  \node[fillbox=cgray] (x) {$X$};
  \node[fillbox=cblue, right=14mm of x, yshift=8mm] (q) {$Q = XW_Q$};
  \node[fillbox=cgreen, right=14mm of x] (k) {$K = XW_K$};
  \node[fillbox=corange, right=14mm of x, yshift=-8mm] (v) {$V = XW_V$};
  \draw[flow] (x) -- (q); \draw[flow] (x) -- (k); \draw[flow] (x) -- (v);
\end{tikzpicture}
\end{center}
```

* $W_Q$, $W_K$ are $d \times d_k$; $W_V$ is $d \times d_v$; all learned
* Match of token $i$ with token $j$: the dot product $q_i \cdot k_j$
* Self-attention: $Q$, $K$, $V$ come from the same sequence

## Attention in Four Steps

For token $i$: what do I ask, who answers, how much, with what?

<!-- derivation: attention-steps -->
$$
\begin{aligned}
e_{ij} &= \frac{q_i \cdot k_j}{\sqrt{d_k}} && \text{(definition)} \\
a_{ij} &= \frac{\exp(e_{ij})}{\sum_{m=1}^{T} \exp(e_{im})} && \text{(definition)} \\
o_i &= \sum_{j=1}^{T} a_{ij}\, v_j && \text{(definition)} \\
O &= A\,V && \text{(matrix form)}
\end{aligned}
$$


* $e_{ij}$ score, $a_{ij}$ entry of $A$, $o_i$ new vector of token $i$

## Scaled Dot-Product Attention

<!-- derivation: attention-def -->
$$
\begin{aligned}
A &= \mathrm{softmax}\Big(\frac{Q K^\top}{\sqrt{d_k}}\Big) && \text{(definition)} \\
\text{output} &= A\,V && \text{(definition)}
\end{aligned}
$$

```{=latex}
\begin{center}
\begin{tikzpicture}[font=\scriptsize, node distance=5mm]
  \node[fillbox=cblue] (s) {$Q K^\top$};
  \node[fillbox=cgray, right=of s] (d) {$/ \sqrt{d_k}$};
  \node[fillbox=cgreen, right=of d] (m) {softmax};
  \node[fillbox=corange, right=of m] (v) {$\times V$};
  \draw[flow] (s) -- (d); \draw[flow] (d) -- (m); \draw[flow] (m) -- node[above] {$A$} (v);
\end{tikzpicture}
\end{center}
```

* Row $i$ of $QK^\top$: how well token $i$ matches every token
* Softmax per row: weights sum to 1
* Shapes: $Q$, $K$ are $T \times d_k$; $A$ is $T \times T$

## Attention by Hand

$X = \begin{pmatrix} 1 & 0 \\ 0 & 1 \\ 1 & 1 \end{pmatrix}$, $W_Q = W_K = W_V = I$, $d_k = 2$ (three tokens, two numbers each).

:::: {.columns}
::: {.column width="55%"}
| step | result for token 1 |
|:-------------------------------------------|:-----------------------------------------------|
| scores $QK^\top$ | row $(1, 0, 1)$ |
| divide by $\sqrt{2}$ | $(0.707, 0, 0.707)$ |
| softmax | $(0.401, 0.198, 0.401)$ |
| output | $(0.802, 0.599)$ |
:::
::: {.column width="43%"}
![](plots/12/t1_attention_hand.pdf){width=100%}
:::
::::

* Token 3 attends most to itself (0.50); Keras agrees to $10^{-7}$ (Demo T1)

## Why Divide by $\sqrt{d_k}$

<!-- derivation: attention-scale -->
$$
\begin{aligned}
\mathrm{Var}(q \cdot k) &= \sum_{j=1}^{d_k} \mathrm{Var}(q_j k_j) && \text{(assumption)} \\
&= d_k && \text{(assumption)} \\
\mathrm{Var}\Big(\frac{q \cdot k}{\sqrt{d_k}}\Big) &= \frac{\mathrm{Var}(q \cdot k)}{d_k} && \text{(identity)} \\
&= 1 && \text{(from row 2)}
\end{aligned}
$$

(result) independent entries, mean 0, variance 1: scores keep std 1


## Where the $d_k$ Comes From

One term of the dot product, with $q_j$, $k_j$ independent, mean 0, variance 1.

<!-- derivation: variance-term -->
$$
\begin{aligned}
\mathrm{Var}(q_j k_j) &= E[q_j^2 k_j^2] - E[q_j k_j]^2 && \text{(definition)} \\
&= E[q_j^2]\,E[k_j^2] - E[q_j]^2\,E[k_j]^2 && \text{(assumption)} \\
&= 1 \cdot 1 - 0 && \text{(assumption)} \\
&= 1 && \text{(evaluate)}
\end{aligned}
$$

```{=latex}
\begin{center}
\begin{tikzpicture}[font=\scriptsize]
  \foreach \k in {0,1,2} { \node[fillbox=cblue, minimum width=1.6cm] (t\k) at (2.1*\k,0) {variance 1}; }
  \node at (6.0,0) {$\cdots$};
  \node[fillbox=corange, minimum width=2.6cm] (s) at (8.4,0) {sum: variance $d_k$};
\end{tikzpicture}
\end{center}
```

* $d_k$ independent terms of variance 1: the sum has variance $d_k$, std $\sqrt{d_k}$

## The Scale, Measured

:::: {.columns}
::: {.column width="46%"}
| $d_k$ | std of $q \cdot k$ | largest weight |
|:-----------------|:----------------------------------------:|:---------------------------------:|
| 4 | 2.0 | 0.50 |
| 64 | 7.9 | 0.87 |
| 1024 | 32.1 | 0.97 |
| scaled | 1.0 | 0.31 |
:::
::: {.column width="52%"}
![](plots/12/t2_scaling.pdf)
:::
::::

* Unscaled, the largest weight tends to 1 and the gradient vanishes

## Masks: Do Not Look at the Future

Predicting the next token must not read it: scores with $j > i$ become $-\infty$.

The mask adds $0$ where $j \le i$ and $-\infty$ where $j > i$.

![](plots/12/t1_mask.pdf){width=50%}

* A **padding mask** does the same for the empty positions

## Self-Attention Does Not Know the Order

Shuffle the tokens: the output is the same rows, shuffled (a **set**).


<!-- derivation: attention-permutation -->
$$
\begin{aligned}
Q' &= P\,Q, \quad K' = P\,K, \quad V' = P\,V && \text{(definition)} \\
A' &= \mathrm{softmax}\big(P\,Q K^\top P^\top / \sqrt{d_k}\big) && \text{(definition)} \\
&= P\,A\,P^\top && \text{(identity)} \\
A'\,V' &= P\,A\,P^\top P\,V && \text{(definition)} \\
&= P\,(A V) && \text{(identity)}
\end{aligned}
$$

(result) measured $6.7 \cdot 10^{-16}$ without positions, $1.72$ with (Demo T2)

## Positional Encoding

Token $p$ gets a vector $PE_p$ [@vaswani2017]:

<!-- derivation: positional-encoding -->
$$
\begin{aligned}
PE_{p,2i} &= \sin\big(p / 10000^{2i/d}\big) && \text{(definition)} \\
PE_{p,2i+1} &= \cos\big(p / 10000^{2i/d}\big) && \text{(definition)}
\end{aligned}
$$

![](plots/12/t2_positional.pdf)

* $PE_p \cdot PE_{p+k}$ depends only on $k$ (Demo T2)

## Why Only the Distance Matters

One frequency $\omega$, positions $p$ and $p + k$; the pair (sine, cosine) of each.

<!-- derivation: pe-distance -->
$$
\begin{aligned}
a &= \omega p, \quad b = \omega (p+k) && \text{(let)} \\
s &= \sin a \sin b + \cos a \cos b && \text{(definition)} \\
&= \cos(b - a) && \text{(identity)}
\end{aligned}
$$

(result) $b - a = \omega k$, so $s = \cos(\omega k)$

```{=latex}
\begin{center}
\begin{tikzpicture}[font=\scriptsize]
  \draw (0,0) circle (0.65);
  \draw[->, thick, cblue] (0,0) -- (20:0.65); \draw[->, thick, corange] (0,0) -- (75:0.65);
  \node[right, text=cblue] at (20:0.75) {position $p$}; \node[above, text=corange] at (75:0.75) {position $p+k$};
  \node[anchor=west] at (3.2,0) {angle between them: $\omega k$, whatever $p$ is};
\end{tikzpicture}
\end{center}
```

* Over all frequencies: the dot product depends on $k$ only

# The Transformer

## Many Heads, Same Cost

**Multi-head**: $H$ heads of size $d_k = d / H$, then joined.

<!-- nn: nn-multihead -->
```{=latex}
\begin{center}
\resizebox{0.85\linewidth}{!}{%
\begin{tikzpicture}[font=\scriptsize,>={Stealth[length=1.8mm]}]
\draw[->,thick,rounded corners=1.5pt,draw=black!75] (0.00,-0.66) -- (0.00,0.00) -- (1.55,0.00);
\draw[->,thick,rounded corners=1.5pt,draw=black!75] (0.50,-0.96) -- (1.55,-0.96);
\draw[->,thick,rounded corners=1.5pt,draw=black!75] (0.00,-1.26) -- (0.00,-1.91) -- (1.40,-1.91);
\draw[->,thick,rounded corners=1.5pt,draw=black!75] (5.05,0.00) -- (6.96,0.00) -- (6.96,-0.55);
\draw[->,thick,rounded corners=1.5pt,draw=black!75] (5.05,-0.96) -- (6.10,-0.96);
\draw[->,thick,rounded corners=1.5pt,draw=black!75] (5.20,-1.91) -- (6.96,-1.91) -- (6.96,-1.36);
\draw[->,thick,rounded corners=1.5pt,draw=black!75] (7.83,-0.96) -- (8.73,-0.96);
\node[rectangle,rounded corners=2pt,draw=cgray!80!black,fill=cgray!15,thick,inner sep=0pt,minimum width=1.00cm,minimum height=0.60cm,align=center] at (0.00,-0.96) {$X$};
\node[rectangle,rounded corners=2pt,draw=cgreen!80!black,fill=cgreen!15,thick,inner sep=0pt,minimum width=3.50cm,minimum height=0.60cm,align=center] at (3.30,-0.00) {head 1: $Q_1,K_1,V_1$};
\node[rectangle,rounded corners=2pt,draw=cgreen!80!black,fill=cgreen!15,thick,inner sep=0pt,minimum width=3.50cm,minimum height=0.60cm,align=center] at (3.30,-0.96) {head 2: $Q_2,K_2,V_2$};
\node[rectangle,rounded corners=2pt,draw=cgreen!80!black,fill=cgreen!15,thick,inner sep=0pt,minimum width=3.80cm,minimum height=0.60cm,align=center] at (3.30,-1.91) {head $H$: $Q_H,K_H,V_H$};
\node[rectangle,rounded corners=2pt,draw=cgray!80!black,fill=cgray!15,thick,inner sep=0pt,minimum width=1.73cm,minimum height=0.81cm,align=center] at (6.96,-0.96) {concat\\$T\times H d_k$};
\node[rectangle,rounded corners=2pt,draw=cblue!80!black,fill=cblue!15,thick,inner sep=0pt,minimum width=1.20cm,minimum height=0.60cm,align=center] at (9.33,-0.96) {$\times W_O$};
\end{tikzpicture}}
\end{center}
```
<!-- /nn -->

<!-- derivation: multihead-params -->
$$
\begin{aligned}
m_{qkv} &= H \cdot 3\,d\,\frac{d}{H} && \text{(definition)} \\
&= 3\,d^2 && \text{(simplify)} \\
m_{attn} &= 3\,d^2 + d^2 && \text{(definition)}
\end{aligned}
$$

(result) $4 d^2$ for any $H$: 4 096 at $d = 32$

## What Different Heads Can Do

* One head follows the previous token, one the first token...
* Each head has its own $W_Q$, $W_K$
* Outputs are joined and mixed by $W_O$
* We use $H = 2$; the largest models 32 to 128

## The Feed-Forward Layer and the Skip

Attention mixes the tokens; a small MLP ($d \to 4d \to d$) then works on each one.

```{=latex}
\begin{center}
\begin{tikzpicture}[font=\scriptsize, node distance=7mm]
  \node (x) {$x$}; \node[fillbox=cblue, right=of x] (f) {sub-layer $F$}; \node[draw, circle, inner sep=1pt, right=of f] (p) {$+$}; \node[fillbox=cgreen, right=of p] (n) {LayerNorm};
  \draw[flow] (x) -- (f); \draw[flow] (f) -- (p); \draw[flow] (p) -- (n);
  \draw[flow, cred] (x) to[out=60, in=120] (p);
\end{tikzpicture}
\end{center}
```

<!-- derivation: block-def -->
$$
\begin{aligned}
x' &= \mathrm{LayerNorm}\big(x + \mathrm{Attention}(x)\big) && \text{(let)} \\
y &= \mathrm{LayerNorm}\big(x' + W_2\,\mathrm{ReLU}(W_1 x' + b_1) + b_2\big) && \text{(let)}
\end{aligned}
$$

* Skip $x + F(x)$ [@he2016]; LayerNorm [@ba2016] standardises each token

## The Transformer Block

```{=latex}
\begin{center}
\begin{tikzpicture}[font=\scriptsize, node distance=4mm]
  \node[fillbox=cgray, text width=3.4cm] (x) {tokens $+$ positions ($T \times d$)};
  \node[fillbox=cblue, text width=3.4cm, above=of x] (a) {multi-head self-attention};
  \node[fillbox=cgreen, text width=3.4cm, above=of a] (n1) {add \& LayerNorm};
  \node[fillbox=corange, text width=3.4cm, above=of n1] (f) {feed-forward $d \to 4d \to d$};
  \node[fillbox=cgreen, text width=3.4cm, above=of f] (n2) {add \& LayerNorm};
  \draw[flow] (x) -- (a); \draw[flow] (a) -- (n1); \draw[flow] (n1) -- (f); \draw[flow] (f) -- (n2);
  \draw[flow, cred] (x.east) -- ++(2.2,0) |- (n1.east);
  \draw[flow, cred] (n1.west) -- ++(-2.2,0) |- (n2.west);
  \node[right=1.0cm of n2] {$\times N$ blocks};
\end{tikzpicture}
\end{center}
```

## One Block, Line by Line

<!-- nn: nn-block -->
```{=latex}
\begin{center}
\resizebox{\ifdim\width>\linewidth\linewidth\else\width\fi}{!}{%
\begin{tikzpicture}[font=\scriptsize,>={Stealth[length=1.8mm]}]
\draw[->,thick,rounded corners=1.5pt,draw=black!75] (0.88,0.00) -- (1.28,0.00);
\draw[->,thick,rounded corners=1.5pt,draw=black!75] (3.36,0.00) -- (3.76,0.00);
\draw[->,thick,rounded corners=1.5pt,draw=black!75] (5.77,0.00) -- (6.17,0.00);
\draw[->,thick,rounded corners=1.5pt,draw=black!75] (6.62,0.00) -- (7.02,0.00);
\draw[->,thick,rounded corners=1.5pt,draw=black!75] (9.10,0.00) -- (9.50,0.00);
\draw[->,thick,rounded corners=1.5pt,draw=black!75] (11.78,0.00) -- (12.18,0.00);
\draw[->,thick,rounded corners=1.5pt,draw=cred] (0.00,0.41) -- (0.00,0.76) -- (6.40,0.76) -- (6.40,0.23);
\draw[->,thick,rounded corners=1.5pt,draw=cred] (6.40,0.23) -- (6.40,0.57) -- (12.41,0.57) -- (12.41,0.23);
\node[rectangle,rounded corners=2pt,draw=cgray!80!black,fill=cgray!15,thick,inner sep=0pt,minimum width=1.76cm,minimum height=0.81cm,align=center] at (0.00,-0.00) {tokens $X$\\$T\times d$};
\node[rectangle,rounded corners=2pt,draw=cpurple!80!black,fill=cpurple!15,thick,inner sep=0pt,minimum width=2.08cm,minimum height=0.60cm,align=center] at (2.32,-0.00) {LayerNorm};
\node[rectangle,rounded corners=2pt,draw=cgreen!80!black,fill=cgreen!15,thick,inner sep=0pt,minimum width=2.01cm,minimum height=0.81cm,align=center] at (4.77,-0.00) {multi-head\\attention};
\node[circle,draw=cgray!80!black,fill=cgray!15,thick,inner sep=0pt,minimum width=0.45cm,minimum height=0.45cm,align=center] at (6.40,-0.00) {$+$};
\node[rectangle,rounded corners=2pt,draw=cpurple!80!black,fill=cpurple!15,thick,inner sep=0pt,minimum width=2.08cm,minimum height=0.60cm,align=center] at (8.06,-0.00) {LayerNorm};
\node[rectangle,rounded corners=2pt,draw=corange!80!black,fill=corange!15,thick,inner sep=0pt,minimum width=2.28cm,minimum height=0.81cm,align=center] at (10.64,-0.00) {feed-forward\\$d\to4d\to d$};
\node[circle,draw=cgray!80!black,fill=cgray!15,thick,inner sep=0pt,minimum width=0.45cm,minimum height=0.45cm,align=center] at (12.41,-0.00) {$+$};
\node[inner sep=0pt,align=center,text=black!80] at (3.20,0.95) {skip};
\node[inner sep=0pt,align=center,text=black!80] at (9.40,0.77) {skip};
\end{tikzpicture}}
\end{center}
```
<!-- /nn -->

| step | equation | shape |
|:------------------|:------------------------------------------------|:------------:|
| 1 attend | $x' = x + \mathrm{Attention}(\mathrm{Norm}(x))$ | $T \times d$ |
| 2 think per token | $y = x' + \mathrm{FFN}(\mathrm{Norm}(x'))$ | $T \times d$ |

* Same shape in and out: blocks stack

## Weights of One Block

Attention $4d^2 + 4d$; feed-forward $8d^2 + 5d$; two norms $4d$.

```{=latex}
\begin{center}
\begin{tikzpicture}[font=\scriptsize, node distance=3mm]
  \node[fillbox=cblue, text width=1.9cm] (a) {attention\\ $4d^2 + 4d$};
  \node[fillbox=cgreen, text width=1.0cm, right=of a] (n1) {norm\\ $2d$};
  \node[fillbox=corange, text width=1.9cm, right=of n1] (f) {feed-forward\\ $8d^2 + 5d$};
  \node[fillbox=cgreen, text width=1.0cm, right=of f] (n2) {norm\\ $2d$};
  \draw[flow] (a) -- (n1); \draw[flow] (n1) -- (f); \draw[flow] (f) -- (n2);
\end{tikzpicture}
\end{center}
```

<!-- derivation: block-params -->
$$
\begin{aligned}
m_{block} &= (4\,d^2 + 4\,d) + (8\,d^2 + 5\,d) + 4\,d && \text{(definition)} \\
&= 12\,d^2 + 13\,d && \text{(simplify)}
\end{aligned}
$$

(result) $d = 32$: $12\,704$ weights, as Keras counts (also for $d = 64, 128$); $d = 512$: 3.15 million [@vaswani2017]

## A Block Against a Recurrent Layer

| | LSTM layer | transformer block |
|:------------------------------|:-----------------------------|:-------------------------------|
| weights ($u = d = 32$) | $8\,d^2 + 4\,d = 8\,320$ | $12\,d^2 + 13\,d = 12\,704$ |
| operations per pass | $O(T\,d^2)$ | $O(T^2\,d + T\,d^2)$ |
| steps in sequence | $T$ (sequential) | 1 (all positions at once) |
| path between two tokens | up to $T$ steps | 1 step |
| memory for the weights $A$ | none | $T^2$ numbers |

```{=latex}
\begin{center}
\begin{tikzpicture}[x=0.5cm, y=0.5cm, font=\scriptsize]
  \foreach \i in {0,...,5} { \node[dot=cblue] (r\i) at (\i,0) {}; }
  \foreach \i in {0,...,4} { \pgfmathtruncatemacro{\j}{\i+1} \draw[->, cgray] (r\i) -- (r\j); }
  \node[below] at (2.5,-0.3) {LSTM: $T$ steps in a row};
  \foreach \i in {0,...,5} { \node[dot=corange] (t\i) at (\i+8,0) {}; }
  \foreach \i in {1,...,5} { \draw[cgray] (t0) to[out=30, in=150] (t\i); }
  \node[below] at (10.5,-0.3) {attention: every pair, one hop};
\end{tikzpicture}
\end{center}
```

* Parallel steps scale; the $T^2$ matrix limits length

## The Cost of Attention

:::: {.columns}
::: {.column width="46%"}
| $T$ | entries $T^2$ | seconds |
|:-----------------------:|:-----------------------------------------:|:--------------------------:|
| 512 | 262 144 | 0.004 |
| 1 024 | 1 048 576 | 0.022 |
| 2 048 | 4 194 304 | 0.070 |
| 4 096 | 16 777 216 | 0.285 |
:::
::: {.column width="52%"}
![](plots/12/t2_cost.pdf)
:::
::::

* Doubling $T$ multiplies the time by about 4 (Demo T2)
* Remedies: windowed, linear, flash attention

## Encoder, Decoder, Both

| design | attention | trained to | examples |
|:------------------|:-----------------------------|:---------------------|:-----------------------|
| encoder only | every token sees all | fill a masked word | BERT, text classifiers |
| decoder only | causal mask | next token | GPT, chat models |
| encoder--decoder | decoder also reads the encoder | translate, summarise | the original model |

```{=latex}
\begin{center}
\begin{tikzpicture}[x=0.28cm, y=0.28cm, font=\scriptsize]
  \foreach \i in {0,...,3} { \foreach \j in {0,...,3} { \fill[cblue!50] (\j,-\i) rectangle (\j+0.9,-\i-0.9); } }
  \node at (1.7,0.9) {encoder};
  \foreach \i in {0,...,3} { \foreach \j in {0,...,3} { \ifnum\j>\i \fill[cgray!15] (\j+8,-\i) rectangle (\j+8.9,-\i-0.9); \else \fill[cgreen!60] (\j+8,-\i) rectangle (\j+8.9,-\i-0.9); \fi } }
  \node at (9.7,0.9) {decoder};
  \foreach \i in {0,...,3} { \foreach \j in {0,...,4} { \fill[corange!50] (\j+16,-\i) rectangle (\j+16.9,-\i-0.9); } }
  \node at (18.2,0.9) {cross};
\end{tikzpicture}
\end{center}
```

* **Cross-attention**: queries from the decoder, keys and values from the encoder
* Our demos use the **encoder**

## Analogy: a Shared Notebook

Each token owns one line of $d$ numbers; every block reads the notebook and **adds** a correction to it.

```{=latex}
\begin{center}
\begin{tikzpicture}[font=\scriptsize, node distance=4mm]
  \draw[line width=3pt, cblue!40, ->] (0,0) -- (8.6,0) node[right] {out};
  \node[note, anchor=east] at (0,0) {tokens};
  \foreach \x/\t in {1.6/attention, 3.6/FFN, 5.6/attention, 7.6/FFN} {
    \node[fillbox=corange, text width=1.2cm] (b) at (\x,1.0) {\t};
    \draw[flow] (\x-0.7,0.05) |- (b.west); \draw[flow] (b.east) -| (\x+0.7,0.12);
    \node[circle, draw, fill=white, inner sep=0.5pt] at (\x+0.7,0) {$+$}; }
\end{tikzpicture}
\end{center}
```

* Attention: copy information **between** lines; feed-forward: think about **one** line
* A block that has nothing to add can add zero: depth is safe (residual, Class 12 CNN part)

## Our Model, End to End

The encoder used on the digits: every arrow keeps track of the shape.

```{=latex}
\begin{center}
\begin{tikzpicture}[font=\scriptsize, node distance=4mm]
  \node[fillbox=cgray, text width=1.3cm] (a) {image\\ $8 \times 8$};
  \node[fillbox=cblue, text width=1.3cm, right=of a] (b) {patches\\ $16 \times 4$};
  \node[fillbox=cblue, text width=1.5cm, right=of b] (c) {$\times W_e + b$\\ $16 \times 32$};
  \node[fillbox=cgreen, text width=1.4cm, right=of c] (d) {$+$ positions\\ $16 \times 32$};
  \node[fillbox=corange, text width=1.5cm, below=7mm of d] (e) {3 blocks\\ $16 \times 32$};
  \node[fillbox=corange, text width=1.5cm, left=of e] (f) {norm\\ $16 \times 32$};
  \node[fillbox=cred, text width=1.5cm, left=of f] (g) {mean\\ $32$};
  \draw[flow] (a) -- (b); \draw[flow] (b) -- (c); \draw[flow] (c) -- (d); \draw[flow] (d) -- (e);
  \draw[flow] (e) -- (f); \draw[flow] (f) -- (g);
\end{tikzpicture}
\end{center}
```

* One image: 16 tokens of 4 pixels in, 16 tokens of 32 numbers out, one mean vector
* Positions: half of the 32 numbers code the row, half the column

## Inside Our Block: Norm First

<!-- derivation: prenorm -->
$$
\begin{aligned}
x' &= x + \mathrm{Attention}(\mathrm{Norm}(x)) && \text{(definition)} \\
y &= x' + \mathrm{FFN}(\mathrm{Norm}(x')) && \text{(definition)}
\end{aligned}
$$

```{=latex}
\begin{center}
\begin{tikzpicture}[font=\scriptsize, node distance=4mm]
  \node (x) {$x$};
  \node[fillbox=cgreen, right=6mm of x] (n1) {norm}; \node[fillbox=cblue, right=of n1] (a) {attention};
  \node[circle, draw, right=of a, inner sep=1pt] (p1) {$+$};
  \node[fillbox=cgreen, right=6mm of p1] (n2) {norm}; \node[fillbox=corange, right=of n2] (f) {FFN};
  \node[circle, draw, right=of f, inner sep=1pt] (p2) {$+$};
  \draw[flow] (x) -- (n1); \draw[flow] (n1) -- (a); \draw[flow] (a) -- (p1); \draw[flow] (p1) -- (n2);
  \draw[flow] (n2) -- (f); \draw[flow] (f) -- (p2);
  \draw[flow, cred] (x.north) -- ++(0,0.45) -| (p1.north);
  \draw[flow, cred] (p1.south) -- ++(0,-0.45) -| (p2.south);
\end{tikzpicture}
\end{center}
```

* The identity path from input to output is never normalised: easier to train deep stacks
* The 2017 block normalises **after** the addition; same layers, same weights

## Heads: a Panel of Readers

Like four readers of one sentence, each head has its own queries, keys and values.

```{=latex}
\begin{center}
\begin{tikzpicture}[font=\scriptsize, node distance=4mm]
  \node[fillbox=cgray] (x) {$16 \times 32$};
  \foreach \i/\y in {1/1.2,2/0.4,3/-0.4,4/-1.2} {
    \node[fillbox=cblue, text width=2.6cm] (h\i) at (3.2,\y) {head \i: $16 \times 8$};
    \draw[flow] (x.east) -- (h\i.west); }
  \node[fillbox=corange, text width=2.2cm] (c) at (6.6,0) {join, $\times W_O$\\ $16 \times 32$};
  \foreach \i in {1,...,4} {\draw[flow] (h\i.east) -- (c.west);}
\end{tikzpicture}
\end{center}
```

* $d = 32$, $H = 4$ heads of $d_k = 8$: each attention matrix is $16 \times 16$
* Splitting costs no extra weights: $W_Q, W_K, W_V, W_O$ stay $d \times d$

## Where Our Weights Are

| part | formula | weights |
|:------------------------------|:---------------------------|:--------------------:|
| patch embedding $4 \to 32$ | $4d + d$ | $160$ |
| 3 blocks | $3\,(12d^2 + 13d)$ | $38\,112$ |
| final norm | $2d$ | $64$ |
| **encoder** | sum | $38\,336$ |

```{=latex}
\begin{center}
\begin{tikzpicture}[font=\scriptsize, node distance=4mm]
  \foreach \y/\w/\t in {1.0/0.03/embedding, 0.5/7.0/blocks, 0/0.012/norm} {
    \node[anchor=east] at (0,\y) {\t}; \fill[cblue] (0.1,\y-0.15) rectangle (0.1+\w,\y+0.15); }
\end{tikzpicture}
\end{center}
```

* Positions are sinusoids: no weights. Nearly everything is in the blocks

## The Design Knobs

| knob | ours | if larger |
|:--------------|:--------------:|:------------------------------------------------|
| width $d$ | 32 | weights grow as $d^2$ |
| depth $N$ | 3 | weights grow as $N$; longer chains of reasoning |
| heads $H$ | 4 | more kinds of relation, smaller $d_k$ |
| patch side | 2 | fewer tokens, cost falls as $T^2$, less detail |

```{=latex}
\begin{center}
\begin{tikzpicture}[font=\scriptsize, node distance=4mm]
  \node[fillbox=cblue, text width=2.6cm] (a) {patch side 2\\ $T = 16$, $T^2 = 256$};
  \node[fillbox=cred, text width=2.6cm, right=14mm of a] (b) {patch side 1\\ $T = 64$, $T^2 = 4096$};
  \draw[flow] (a) -- node[above] {$\times 16$} (b);
\end{tikzpicture}
\end{center}
```

* Patches of 1 pixel would give $T = 64$: 16 times more attention operations

## DEMO T1--T2: `06_attention.ipynb`

Demo 12f: attention by hand, masks, scale, positions, cost.

# The Transformer at Work

## Memory at Lag 100: One Hop

The memory task with 100 steps of noise.

:::: {.columns}
::: {.column width="46%"}
| model (32 units) | accuracy |
|:----------------------------------------------------------------|:--------------------------:|
| vanilla RNN | 0.247 |
| LSTM | 0.274 |
| GRU | 0.258 |
| transformer, 12 100 weights | 1.000 |
:::
::: {.column width="52%"}
![](plots/12/t3_lag100.pdf)
:::
::::

* Chance 0.25; recurrent: one seed; transformer: 3 seeds (Demo T3)

## Where the Last Position Looks

:::: {.columns}
::: {.column width="52%"}
![](plots/12/t3_last_query.pdf)
:::
::: {.column width="46%"}
* Lag 20: 0.822 of the attention on step 0
* Each noise step: 0.009 (uniform 0.048)
* Attention shows *where* the model looked
:::
::::

## Order: Positions Matter

Two markers hide in noise; which comes first? (chance 0.5)

:::: {.columns}
::: {.column width="46%"}
| length | with positions | no positions | LSTM |
|:----------------:|:-------------------------------:|:---------------------------:|:----------------:|
| 8 | 0.998 | 0.506 | 0.999 |
| 16 | 0.991 | 0.498 | 0.998 |
:::
::: {.column width="52%"}
![](plots/12/t4_order.pdf)
:::
::::

* Without positions attention sees the same *set*: chance
* The LSTM gets the order from its recurrence (Demo T4)

## Forecasting with a Transformer Block

:::: {.columns}
::: {.column width="46%"}
| model | test MAE (°C) |
|:-----------------------------------------------|:-------------------------------------------:|
| persistence | 0.450 |
| ridge on the window | **0.358** |
| transformer block | $0.408 \pm 0.101$ |
:::
::: {.column width="52%"}
![](plots/12/t4_forecast.pdf)
:::
::::

* Better than LSTM and GRU, worse than ridge
* The spread over seeds (0.10) is as large as the gap (Demo T4)

## Text: Transformer from Scratch or tf-idf?

1 000 BBC articles, five categories, 600 to train.

:::: {.columns}
::: {.column width="46%"}
| model | test accuracy |
|:-----------------------------------------------------|:-------------------------------------:|
| tf-idf + logistic regression | **0.970** |
| transformer, 111 173 weights | $0.945 \pm 0.007$ |
:::
::: {.column width="52%"}
![](plots/12/t4_text.pdf)
:::
::::

* The old baseline wins: 600 articles are too few
* How many does the transformer need? Next frame

## The Transformer Needs More Data

AG News: $n$ training articles of four categories (tf-idf with logistic regression), 4 000 test articles (Demo T4).

:::: {.columns}
::: {.column width="46%"}
| $n$ | tf-idf | transformer |
|:----------------:|:-------------------------:|:------------------------------------------------:|
| 1k | 0.840 | $0.736 \pm 0.010$ |
| 4k | 0.878 | $0.848 \pm 0.006$ |
| 16k | 0.892 | $0.878 \pm 0.006$ |
| 32k | 0.894 | $\mathbf{0.892} \pm 0.004$ |
:::
::: {.column width="52%"}
![](plots/12/t4_more_data.pdf)
:::
::::

* The gap shrinks from 0.104 ($n = 1\,000$) to 0.002
* The bag of words saturates; the transformer still rises
* Pre-training replaces the missing data

## Where the Transformer Goes From Here

* **Language models**: decoder-only, next-token prediction
* **BERT-style encoders**: pre-trained by masking words
* **Vision transformers** [@dosovitskiy2021]: $16 \times 16$ patches as tokens
* Cost: $O(T^2)$ attention

## Where Transformers Are Used

| domain | token | example |
|:-----------|:-----------------------|:------------------------------------------|
| language | piece of a word | chat assistants, translation, code |
| vision | image patch | Vision Transformer [@dosovitskiy2021] |
| biology | amino acid | AlphaFold protein structures [@jumper2021] |
| speech | slice of a spectrogram | transcription |
| robotics | image patch and action | world models (next part) |

```{=latex}
\begin{center}
\begin{tikzpicture}[font=\scriptsize]
  \foreach \k/\t in {0/words,1/patches,2/amino acids,3/audio frames} { \node[fillbox=cgray, minimum width=2.2cm] (a\k) at (2.7*\k,0) {\t}; }
  \node[fillbox=cblue, minimum width=10.3cm] (b) at (4.05,-1.1) {one architecture: a set of tokens with positions};
  \foreach \k in {0,1,2,3} { \draw[flow] (a\k) -- (a\k |- b.north); }
\end{tikzpicture}
\end{center}
```

## DEMO T3--T4: `07_transformer.ipynb`

Demo 12g: block weights, memory at lag 100, order, forecasting, text, learning curve.

# Predicting in Representation Space: JEPA

## Learning Without Labels, Again

Class 11: autoencoders and pretext tasks learn from the inputs alone. What should the task be?

```{=latex}
\begin{center}
\begin{tikzpicture}[font=\scriptsize, node distance=4mm]
  \node[fillbox=cblue, text width=2.8cm] (a) {\textbf{generative}\\ hidden pixels $\to$ pixels\\ MAE};
  \node[fillbox=cgreen, text width=2.8cm, right=of a] (b) {\textbf{contrastive}\\ two views $\to$ close codes,\\ others far};
  \node[fillbox=corange, text width=2.8cm, right=of b] (c) {\textbf{predictive}\\ hidden part $\to$ its code\\ JEPA};
\end{tikzpicture}
\end{center}
```

* **Contrastive** methods compare two views of an image and need negatives or other guards
* **JEPA** predicts the *representation* of a hidden part, not its pixels [@assran2023; @dawid2023]

## Analogy: Retell, Do Not Repaint

Cover half of a photograph of a dog in a park and ask what is there.

```{=latex}
\begin{center}
\begin{tikzpicture}[font=\scriptsize, node distance=4mm]
  \node[fillbox=cgray, text width=2.2cm] (p) {half of a photo};
  \node[fillbox=cblue, text width=3.6cm, right=14mm of p, yshift=6mm] (a) {repaint the pixels\\ grass, shadows, noise};
  \node[fillbox=corange, text width=3.6cm, right=14mm of p, yshift=-6mm] (b) {say what is there\\ ``legs of a dog, grass''};
  \draw[flow] (p.east) -- (a.west); \draw[flow] (p.east) -- (b.west);
\end{tikzpicture}
\end{center}
```

* A painter must invent every blade of grass: much of that is unpredictable
* A listener only needs "the dog's hind legs, on grass": the **meaning**

## JEPA or Transformer?

They answer different questions: a **transformer** is a network; **JEPA** is what we ask a network to predict.

<!-- nn: nn-targets -->
```{=latex}
\begin{center}
\resizebox{\ifdim\width>\linewidth\linewidth\else\width\fi}{!}{%
\begin{tikzpicture}[font=\scriptsize,>={Stealth[length=1.8mm]}]
\draw[->,thick,rounded corners=1.5pt,draw=black!75] (1.17,0.00) -- (1.91,0.00);
\draw[->,thick,rounded corners=1.5pt,draw=black!75] (4.11,0.00) -- (4.71,0.00);
\draw[->,thick,rounded corners=1.5pt,draw=black!75] (7.38,0.00) -- (8.08,0.00);
\draw[->,thick,rounded corners=1.5pt,draw=black!75] (1.19,-1.16) -- (1.91,-1.16);
\draw[->,thick,rounded corners=1.5pt,draw=black!75] (4.11,-1.16) -- (4.95,-1.16);
\draw[->,thick,rounded corners=1.5pt,draw=black!75] (7.15,-1.16) -- (7.98,-1.16);
\draw[->,thick,rounded corners=1.5pt,draw=black!75] (1.31,-2.32) -- (1.91,-2.32);
\draw[->,thick,rounded corners=1.5pt,draw=black!75] (4.11,-2.32) -- (4.95,-2.32);
\draw[->,thick,rounded corners=1.5pt,draw=black!75] (7.15,-2.32) -- (8.00,-2.32);
\node[rectangle,rounded corners=2pt,draw=cgray!80!black,fill=cgray!15,thick,inner sep=0pt,minimum width=2.33cm,minimum height=0.81cm,align=center] at (0.00,-0.00) {GPT: tokens\\so far};
\node[rectangle,rounded corners=2pt,draw=cblue!80!black,fill=cblue!15,thick,inner sep=0pt,minimum width=2.20cm,minimum height=0.81cm,align=center] at (3.01,-0.00) {transformer\\(causal)};
\node[rectangle,rounded corners=2pt,draw=corange!80!black,fill=corange!15,thick,inner sep=0pt,minimum width=2.67cm,minimum height=0.81cm,align=center] at (6.05,-0.00) {softmax over\\the vocabulary};
\node[rectangle,rounded corners=2pt,draw=cred!80!black,fill=cred!15,thick,inner sep=0pt,minimum width=2.20cm,minimum height=0.81cm,align=center] at (9.18,-0.00) {target: the\\next token};
\node[rectangle,rounded corners=2pt,draw=cgray!80!black,fill=cgray!15,thick,inner sep=0pt,minimum width=2.38cm,minimum height=0.81cm,align=center] at (0.00,-1.16) {MAE: visible\\patches};
\node[rectangle,rounded corners=2pt,draw=cblue!80!black,fill=cblue!15,thick,inner sep=0pt,minimum width=2.20cm,minimum height=0.81cm,align=center] at (3.01,-1.16) {transformer\\encoder};
\node[rectangle,rounded corners=2pt,draw=corange!80!black,fill=corange!15,thick,inner sep=0pt,minimum width=2.20cm,minimum height=0.60cm,align=center] at (6.05,-1.16) {decoder};
\node[rectangle,rounded corners=2pt,draw=cred!80!black,fill=cred!15,thick,inner sep=0pt,minimum width=2.40cm,minimum height=0.81cm,align=center] at (9.18,-1.16) {target: the\\hidden pixels};
\node[rectangle,rounded corners=2pt,draw=cgray!80!black,fill=cgray!15,thick,inner sep=0pt,minimum width=2.62cm,minimum height=0.81cm,align=center] at (0.00,-2.32) {JEPA: context\\patches};
\node[rectangle,rounded corners=2pt,draw=cblue!80!black,fill=cblue!15,thick,inner sep=0pt,minimum width=2.20cm,minimum height=0.81cm,align=center] at (3.01,-2.32) {transformer\\encoder};
\node[rectangle,rounded corners=2pt,draw=cgreen!80!black,fill=cgreen!15,thick,inner sep=0pt,minimum width=2.20cm,minimum height=0.60cm,align=center] at (6.05,-2.32) {predictor};
\node[rectangle,rounded corners=2pt,draw=cred!80!black,fill=cred!15,thick,inner sep=0pt,minimum width=2.36cm,minimum height=0.81cm,align=center] at (9.18,-2.32) {target: the\\hidden codes};
\end{tikzpicture}}
\end{center}
```
<!-- /nn -->

* Same blocks in all three rows; the **target** changes
* JEPA can also use convolutional encoders [@balestriero2025]

## What Changes With the Target

| | next token (GPT) | masked pixels (MAE) | JEPA |
|:------------------|:------------------|:--------------------|:-----------------------|
| predicts | a word piece | raw values | a representation |
| unpredictable detail | spread over words | must be painted | can be dropped |
| can generate data | yes | yes | no, not without a decoder |
| collapse risk | none | none | yes: needs a guard |
| natural use | text, code | pretraining | perception, world models |

```{=latex}
\begin{center}
\begin{tikzpicture}[font=\scriptsize]
  \node[fillbox=cblue, minimum width=4cm] (a) at (0,0) {target is data: safe, detailed};
  \node[fillbox=corange, minimum width=4cm] (b) at (6,0) {target is learned: abstract, fragile};
  \draw[<->, thick] (a) -- (b);
\end{tikzpicture}
\end{center}
```

## The Three Networks

<!-- nn: nn-jepa -->
```{=latex}
\begin{center}
\resizebox{\ifdim\width>\linewidth\linewidth\else\width\fi}{!}{%
\begin{tikzpicture}[font=\scriptsize,>={Stealth[length=1.8mm]}]
\draw[->,thick,rounded corners=1.5pt,draw=black!75] (0.74,0.00) -- (1.39,0.00);
\draw[->,thick,rounded corners=1.5pt,draw=black!75] (4.22,0.00) -- (4.87,0.00);
\draw[->,thick,rounded corners=1.5pt,draw=black!75] (7.47,0.00) -- (8.28,0.00);
\draw[->,thick,rounded corners=1.5pt,draw=black!75] (0.62,-2.33) -- (1.50,-2.33);
\draw[->,thick,rounded corners=1.5pt,draw=black!75] (4.11,-2.33) -- (5.07,-2.33);
\draw[->,thick,rounded corners=1.5pt,draw=black!75] (7.27,-2.33) -- (8.28,-2.33);
\draw[->,thick,rounded corners=1.5pt,draw=black!75] (8.78,-0.30) -- (8.78,-0.76);
\draw[->,thick,rounded corners=1.5pt,draw=black!75] (8.78,-2.03) -- (8.78,-1.57);
\draw[->,thick,rounded corners=1.5pt,draw=black!75,dashed] (2.81,-0.41) -- (2.81,-1.92);
\node[rectangle,rounded corners=2pt,draw=cgray!80!black,fill=cgray!15,thick,inner sep=0pt,minimum width=1.49cm,minimum height=0.81cm,align=center] at (0.00,-0.00) {context\\patches};
\node[rectangle,rounded corners=2pt,draw=cblue!80!black,fill=cblue!15,thick,inner sep=0pt,minimum width=2.82cm,minimum height=0.81cm,align=center] at (2.81,-0.00) {context encoder\\transformer, $\theta$};
\node[rectangle,rounded corners=2pt,draw=cgreen!80!black,fill=cgreen!15,thick,inner sep=0pt,minimum width=2.60cm,minimum height=0.81cm,align=center] at (6.17,-0.00) {predictor\\transformer, $\phi$};
\node[rectangle,rounded corners=2pt,draw=cgray!80!black,fill=cgray!15,thick,inner sep=0pt,minimum width=1.00cm,minimum height=0.60cm,align=center] at (8.78,-0.00) {$\hat s$};
\node[rectangle,rounded corners=2pt,draw=cred!80!black,fill=cred!15,thick,inner sep=0pt,minimum width=1.31cm,minimum height=0.81cm,align=center] at (8.78,-1.16) {loss\\$|\hat s-\bar s|$};
\node[rectangle,rounded corners=2pt,draw=cgray!80!black,fill=cgray!15,thick,inner sep=0pt,minimum width=1.23cm,minimum height=0.81cm,align=center] at (0.00,-2.33) {whole\\image};
\node[rectangle,rounded corners=2pt,draw=corange!80!black,fill=corange!15,thick,inner sep=0pt,minimum width=2.60cm,minimum height=0.82cm,align=center] at (2.81,-2.33) {target encoder\\transformer, $\bar\theta$};
\node[rectangle,rounded corners=2pt,draw=cgray!80!black,fill=cgray!15,thick,inner sep=0pt,minimum width=2.20cm,minimum height=0.81cm,align=center] at (6.17,-2.33) {keep hidden\\patches};
\node[rectangle,rounded corners=2pt,draw=cgray!80!black,fill=cgray!15,thick,inner sep=0pt,minimum width=1.00cm,minimum height=0.60cm,align=center] at (8.78,-2.33) {$\bar s$};
\node[inner sep=0pt,align=center,text=black!80] at (3.20,-1.16) {EMA};
\node[inner sep=0pt,align=center,text=black!80] at (6.17,0.67) {+ positions of hidden patches};
\node[inner sep=0pt,align=center,text=black!80] at (2.81,-3.00) {no gradient};
\end{tikzpicture}}
\end{center}
```
<!-- /nn -->

* Only the context encoder is kept after training; it is the product

## JEPA Step by Step: the Shapes

Our model on one digit: 16 patches, 8 of them context, 8 hidden.

<!-- derivation: jepa-forward -->
$$
\begin{aligned}
s_C &= f_{\theta}(x_C) && \text{(definition)} \\
\hat{s}_M &= g_{\phi}(s_C, \mathrm{pos}_M) && \text{(definition)} \\
\bar{s}_M &= f_{\bar{\theta}}(x)_M && \text{(definition)}
\end{aligned}
$$

| quantity | meaning | shape |
|:------------------|:---------------------------------------|:--------------:|
| $x$, $x_C$ | all patches, context patches | $16 \times 4$, $8 \times 4$ |
| $s_C$ | context tokens | $8 \times 32$ |
| $\hat{s}_M$, $\bar{s}_M$ | predicted and target hidden tokens | $8 \times 32$ |

```{=latex}
\begin{center}
\begin{tikzpicture}[font=\scriptsize]
  \node[fillbox=cgray, minimum width=2cm] (a) at (0,0) {$x_C$: $8 \times 4$};
  \node[fillbox=cblue, minimum width=2cm] (b) at (3.2,0) {$s_C$: $8 \times 32$};
  \node[fillbox=cgreen, minimum width=2cm] (c) at (6.4,0) {$\hat{s}_M$: $8 \times 32$};
  \draw[flow] (a) -- node[above] {$f_\theta$} (b); \draw[flow] (b) -- node[above] {$g_\phi$} (c);
\end{tikzpicture}
\end{center}
```

## Patches and Multi-Block Masking

:::: {.columns}
::: {.column width="55%"}
![](plots/12/j1_masks.pdf)
:::
::: {.column width="43%"}
* 16 patches of $2 \times 2$
* Two target blocks of $2 \times 2$ patches
* Context: the other 8 patches
* Blocks, not single pixels: neighbours cannot give the answer away
:::
::::

I-JEPA uses 4 large target blocks on $224 \times 224$ images [@assran2023].

## The Predictor: Ask by Position

It receives the context tokens plus one **mask token** per hidden patch, which says only *where*.

```{=latex}
\begin{center}
\begin{tikzpicture}[font=\scriptsize, node distance=4mm]
  \foreach \i in {0,...,3} {\node[fillbox=cblue, minimum width=7mm] (c\i) at (0.85*\i,0) {c};}
  \foreach \i in {0,...,3} {\node[fillbox=cgray, minimum width=7mm] (m\i) at (3.8+0.85*\i,0) {?};}
  \node[note] at (1.3,0.6) {context tokens}; \node[note] at (5.1,0.6) {mask tokens + positions};
  \node[fillbox=cgreen, text width=6.2cm] (p) at (3.2,-0.95) {predictor: 2 blocks, all tokens attend to all};
  \foreach \i in {0,...,3} {\node[fillbox=corange, minimum width=7mm] (o\i) at (3.8+0.85*\i,-1.9) {$\hat{s}$};
    \draw[flow] (m\i) -- (m\i |- p.north); \draw[flow] (m\i |- p.south) -- (o\i); \draw[flow] (c\i) -- (c\i |- p.north);}
\end{tikzpicture}
\end{center}
```

* Mask token: one learned vector, plus the position of the hidden patch
* The predictor is smaller than the encoder (27 616 against 38 336 weights) and is thrown away

## The Target Encoder: a Slow Copy

<!-- derivation: ema -->
$$
\bar{\theta}_{n+1} = \tau\,\bar{\theta}_n + (1 - \tau)\,\theta \qquad \text{(definition)}
$$

$\theta$: context encoder weights; $\bar{\theta}$: target weights; $\tau = 0.996$.

```{=latex}
\begin{center}
\begin{tikzpicture}[font=\scriptsize, node distance=4mm]
  \draw[->] (0,0) -- (7,0) node[right] {steps}; \draw[->] (0,0) -- (0,1.7);
  \draw[thick, cblue] (0,0.2) -- (1,1.3) -- (2,0.8) -- (3,1.5) -- (4,1.1) -- (5,1.45) -- (6.5,1.3);
  \draw[thick, corange] (0,0.2) .. controls (2,0.6) and (4,1.2) .. (6.5,1.28);
  \node[cblue] at (3,1.75) {$\theta$}; \node[corange] at (3,0.6) {$\bar{\theta}$};
\end{tikzpicture}
\end{center}
```

* No gradient reaches $\bar{\theta}$ (**stop-gradient**)
* Like a textbook revised slowly from the student's notes: stable enough to learn from

## How Slow Is the Slow Copy?

Hold $\theta$ fixed and follow the gap $\delta_n = \bar{\theta}_n - \theta$ after $n$ updates.

<!-- derivation: ema-gap -->
$$
\begin{aligned}
\delta_{n+1} &= \tau\,\bar{\theta}_n + (1 - \tau)\,\theta - \theta && \text{(definition)} \\
&= \tau\,(\bar{\theta}_n - \theta) && \text{(factor)} \\
&= \tau\,\delta_n && \text{(definition)}
\end{aligned}
$$

So $\delta_n = \tau^n \delta_0$; half of the gap is left when $n = \ln 0.5 / \ln \tau$, that is 172.9 steps at $\tau = 0.996$ (Demo J4).

```{=latex}
\begin{center}
\begin{tikzpicture}[font=\scriptsize]
  \foreach \k/\h in {0/1.2,1/0.6,2/0.3,3/0.15} { \fill[corange!70] (1.6*\k,0) rectangle (1.6*\k+0.8,\h); }
  \foreach \k/\t in {0/{0},1/{173},2/{346},3/{519 steps}} { \node[below] at (1.6*\k+0.4,0) {\t}; }
  \node[anchor=west] at (6.6,0.7) {gap $\delta_n$};
\end{tikzpicture}
\end{center}
```

## The Loss

<!-- derivation: jepa-loss -->
$$
L = \frac{1}{|M|\,d} \sum_{i \in M} \sum_{j=1}^{d} \big| \hat{s}_{ij} - \bar{s}_{ij} \big| \qquad \text{(definition)}
$$

$M$: hidden patches; $\hat{s}_i$: predictor output; $\bar{s}_i$: target token (encoder sees the **whole** image).

```{=latex}
\begin{center}
\begin{tikzpicture}[font=\scriptsize, node distance=4mm]
  \draw[->] (0,0) -- (4,0); \draw[->] (0,0) -- (0,1.5);
  \fill[cblue] (1,1.2) circle (2pt) node[right] {prediction $\hat{s}_i$};
  \fill[corange] (3,0.4) circle (2pt) node[above] {target $\bar{s}_i$};
  \draw[dashed, cred] (1,1.2) -- (1,0.4) -- (3,0.4);
\end{tikzpicture}
\end{center}
```

* I-JEPA uses the squared distance, V-JEPA the absolute one [@assran2025]
* The goal moves while we learn: the value of $L$ is **not** a progress meter

## What the Gradient of the Loss Says

With the prediction (0.6, 0.1) and target (1.0, -0.5): one hidden token, $|M| = 1$, $d = 2$.

<!-- derivation: l1-gradient -->
$$
\begin{aligned}
\frac{\partial L}{\partial \hat{s}_{ij}} &= \frac{1}{|M|\,d}\, \mathrm{sign}(\hat{s}_{ij} - \bar{s}_{ij}) && \text{(chain rule)}
\end{aligned}
$$

| entry | $\hat{s} - \bar{s}$ | gradient | the update moves $\hat{s}$ |
|:-----:|:-------------------:|:--------:|:--------------------------:|
| 1 | $-0.4$ | $-0.5$ | up |
| 2 | $+0.6$ | $+0.5$ | down |


* The slope has the same size for every error: see the next frame

## The Absolute Loss and Its Slope

```{=latex}
\begin{center}
\begin{tikzpicture}[font=\scriptsize]
  \draw[->] (-3,0) -- (3,0) node[right] {$\hat{s} - \bar{s}$};
  \draw[thick, cblue] (-2.2,1.6) -- (0,0) -- (2.2,1.6) node[right] {loss};
  \draw[thick, corange] (-2.2,-0.7) -- (0,-0.7); \draw[thick, corange] (0,0.7) -- (2.2,0.7);
  \node[text=corange, anchor=north] at (-1.1,-0.8) {slope $-1$}; \node[text=corange, anchor=west] at (2.3,0.7) {slope $+1$};
\end{tikzpicture}
\end{center}
```

* The absolute value pushes equally hard on small and large errors

## One Training Step

1. Draw masks; encode the **context** patches with $\theta$
2. Predict the hidden tokens from their positions
3. Encode the full image with $\bar{\theta}$; no gradient
4. Gradient of $L$ updates encoder and predictor
5. Move $\bar{\theta}$ a small step towards $\theta$

```{=latex}
\begin{center}
\begin{tikzpicture}[font=\scriptsize, node distance=4mm]
  \node[fillbox=cgray] (a) {mask}; \node[fillbox=cblue, right=of a] (b) {encode}; \node[fillbox=cgreen, right=of b] (c) {predict};
  \node[fillbox=cred, right=of c] (d) {compare}; \node[fillbox=corange, right=of d] (e) {update $\theta, \phi$};
  \node[fillbox=corange, right=of e] (f) {average $\bar{\theta}$};
  \draw[flow] (a) -- (b); \draw[flow] (b) -- (c); \draw[flow] (c) -- (d); \draw[flow] (d) -- (e); \draw[flow] (e) -- (f);
\end{tikzpicture}
\end{center}
```

## One Step by Hand

Two numbers per token: target $\bar{s} = (1.0, -0.5)$, prediction $\hat{s} = (0.6, 0.1)$.

| quantity | computation | value |
|:----------------------|:----------------------------------------|:----------:|
| loss | $(0.4 + 0.6) / 2$ | $0.5$ |
| one weight | $\theta = 0.700$, $\bar{\theta} = 0.500$ | |
| new target weight | $0.996 \cdot 0.500 + 0.004 \cdot 0.700$ | $0.5008$ |

```{=latex}
\begin{center}
\begin{tikzpicture}[font=\scriptsize, node distance=4mm]
  \draw[->] (0,0) -- (7,0); \foreach \x/\t in {1/0.500, 6/0.700} {\draw (\x,0.08) -- (\x,-0.08) node[below] {\t};}
  \fill[corange] (1,0) circle (2pt) node[left=1mm] {$\bar{\theta}$}; \fill[cblue] (6,0) circle (2pt) node[above] {$\theta$};
  \draw[flow, cred] (1,0.45) -- node[above] {$+0.4\%$ of the gap} (2.2,0.45);
\end{tikzpicture}
\end{center}
```

* The target covers half of the gap after about 173 such steps ($0.996^{173} \approx 0.5$)

## Collapse: the Cheap Answer

A constant representation makes the loss zero and says nothing about the image.

```{=latex}
\begin{center}
\begin{tikzpicture}[font=\scriptsize, node distance=4mm]
  \draw (0,0) circle (0.8); \foreach \x/\y in {-0.4/0.3,0.1/0.5,0.45/0.1,-0.2/-0.45,0.3/-0.35,-0.55/-0.1,0/0} {\fill[cblue] (\x,\y) circle (1.5pt);}
  \node[note] at (0,-1.1) {healthy: images differ};
  \draw (3.2,0) circle (0.8); \foreach \x in {-0.5,-0.25,0,0.25,0.5} {\fill[corange] (3.2+\x,0.5*\x) circle (1.5pt);}
  \node[note] at (3.2,-1.1) {dimensional: rank falls};
  \draw (6.4,0) circle (0.8); \fill[cred] (6.4,0) circle (3pt);
  \node[note] at (6.4,-1.1) {complete: std $\to 0$};
\end{tikzpicture}
\end{center}
```

* Two meters: **std** of the embeddings over images, and **effective rank** (directions in use)
* Guards: stop-gradient, a slow target, a predictor [@assran2023]

## Why Collapse Wins the Loss

Let both networks ignore the image: every token becomes the same constant $\kappa$.

<!-- derivation: collapse-zero -->
$$
\begin{aligned}
L &= \frac{1}{|M|\,d} \sum_{i \in M} \sum_{j=1}^{d} |\kappa - \kappa| && \text{(assumption)} \\
&= 0 && \text{(identity)}
\end{aligned}
$$

```{=latex}
\begin{center}
\begin{tikzpicture}[font=\scriptsize]
  \node[fillbox=cgray, minimum width=2cm] (a) at (0,0.55) {image of a 3};
  \node[fillbox=cgray, minimum width=2cm] (b) at (0,-0.55) {image of a 7};
  \node[fillbox=cred, minimum width=2.4cm] (k) at (4.4,0) {same code $\kappa$};
  \draw[flow] (a.east) -- (k.170); \draw[flow] (b.east) -- (k.190);
\end{tikzpicture}
\end{center}
```

* The global minimum of $L$ is useless: something outside $L$ must forbid it

## Collapse, Measured

![](plots/12/j2_collapse.pdf)

* Without guards the loss falls to 0.009 **because** the std falls to 0.001
* Without the EMA only: std 0.018, rank 2.4; with it: std 0.60, rank 7.7

## Other Guards: Regularise the Spread

Instead of a slow copy, penalise the shape of the embedding cloud.

```{=latex}
\begin{center}
\begin{tikzpicture}[font=\scriptsize, node distance=4mm]
  \node[fillbox=corange, text width=3.2cm] (a) {slow target\\ I-JEPA, V-JEPA};
  \node[fillbox=cgreen, text width=3.2cm, right=10mm of a] (b) {regulariser on the cloud\\ VICReg-style, LeJEPA};
\end{tikzpicture}
\end{center}
```

* **LeJEPA** pushes embeddings towards an isotropic Gaussian: no EMA, no stop-gradient [@balestriero2025]
* Our simpler variance penalty hurt: rank 3.9, accuracy 0.68 (200 labels)

## LeJEPA: the Architecture

<!-- nn: nn-lejepa -->
```{=latex}
\begin{center}
\resizebox{\ifdim\width>\linewidth\linewidth\else\width\fi}{!}{%
\begin{tikzpicture}[font=\scriptsize,>={Stealth[length=1.8mm]}]
\draw[->,thick,rounded corners=1.5pt,draw=black!75] (1.18,0.00) -- (1.98,0.00);
\draw[->,thick,rounded corners=1.5pt,draw=black!75] (1.07,-2.05) -- (1.98,-2.05);
\draw[->,thick,rounded corners=1.5pt,draw=black!75] (4.12,0.00) -- (4.92,0.00);
\draw[->,thick,rounded corners=1.5pt,draw=black!75] (4.12,-2.05) -- (4.92,-2.05);
\draw[->,thick,rounded corners=1.5pt,draw=black!75] (5.92,0.00) -- (8.02,0.00) -- (8.02,-0.61);
\draw[->,thick,rounded corners=1.5pt,draw=black!75] (5.92,-2.05) -- (8.02,-2.05) -- (8.02,-1.44);
\draw[->,thick,rounded corners=1.5pt,draw=black!75] (5.42,-2.35) -- (5.42,-3.06) -- (6.85,-3.06);
\draw[-,thick,rounded corners=1.5pt,draw=black!75,dashed] (3.05,-0.41) -- (3.05,-1.64);
\node[rectangle,rounded corners=2pt,draw=cgray!80!black,fill=cgray!15,thick,inner sep=0pt,minimum width=2.35cm,minimum height=0.81cm,align=center] at (0.00,-0.00) {view 1\\(global crop)};
\node[rectangle,rounded corners=2pt,draw=cgray!80!black,fill=cgray!15,thick,inner sep=0pt,minimum width=2.14cm,minimum height=0.81cm,align=center] at (0.00,-2.05) {view $V$\\(local crop)};
\node[rectangle,rounded corners=2pt,draw=cblue!80!black,fill=cblue!15,thick,inner sep=0pt,minimum width=2.15cm,minimum height=0.81cm,align=center] at (3.05,-0.00) {encoder $\theta$\\+ projector};
\node[rectangle,rounded corners=2pt,draw=cblue!80!black,fill=cblue!15,thick,inner sep=0pt,minimum width=2.15cm,minimum height=0.81cm,align=center] at (3.05,-2.05) {encoder $\theta$\\+ projector};
\node[rectangle,rounded corners=2pt,draw=cgray!80!black,fill=cgray!15,thick,inner sep=0pt,minimum width=1.00cm,minimum height=0.60cm,align=center] at (5.42,-0.00) {$z_1$};
\node[rectangle,rounded corners=2pt,draw=cgray!80!black,fill=cgray!15,thick,inner sep=0pt,minimum width=1.00cm,minimum height=0.60cm,align=center] at (5.42,-2.05) {$z_V$};
\node[rectangle,rounded corners=2pt,draw=cred!80!black,fill=cred!15,thick,inner sep=0pt,minimum width=2.60cm,minimum height=0.83cm,align=center] at (8.02,-1.02) {prediction loss\\$\|\mu - z_v\|^2$};
\node[rectangle,rounded corners=2pt,draw=cgreen!80!black,fill=cgreen!15,thick,inner sep=0pt,minimum width=2.34cm,minimum height=0.81cm,align=center] at (8.02,-3.06) {SIGReg\\$z_v \approx \mathcal N(0,I)$};
\node[inner sep=0pt,align=center,text=black!80] at (3.52,-1.02) {shared};
\end{tikzpicture}}
\end{center}
```
<!-- /nn -->

* One encoder, several views; **no** target network, predictor or stop-gradient
* Prediction: every view should agree with the mean $\mu$ of the global views [@balestriero2025]

## SIGReg, Step by Step

| step | what | formula |
|:----:|:------------------------------|:---------------------------------------------------|
| 1 | project on a random unit direction $a$ | $u_n = a^\top z_n$, $n = 1..N$ |
| 2 | summarise the $N$ numbers | $\varphi_N(t) = \frac{1}{N} \sum_{n} e^{\mathrm{i} t u_n}$ |
| 3 | what N(0,1) would give | $\varphi(t) = e^{-t^2/2}$ |
| 4 | weighted distance | $T_a = \int |\varphi_N(t) - \varphi(t)|^2 \, e^{-t^2/2} \, dt$ |
| 5 | average over directions | $\mathrm{SIGReg} = \frac{1}{|A|} \sum_{a \in A} T_a$ |
| 6 | total loss | $(1 - \lambda)\, L_{pred} + \lambda\, \mathrm{SIGReg}$ |

```{=latex}
\begin{center}
\begin{tikzpicture}[font=\scriptsize]
  \foreach \x/\y in {-0.6/0.2,-0.2/0.5,0.3/0.3,0.5/-0.3,-0.3/-0.4,0.1/-0.1,0.6/0.15} { \fill[cblue] (\x,\y) circle (1.5pt); }
  \draw[->, thick, corange] (-1,-0.6) -- (1,0.6) node[right] {$a$};
  \draw[flow] (1.8,0) -- node[above] {project} (3.3,0);
  \draw (3.8,-0.4) -- (7.8,-0.4);
  \foreach \x in {4.6,5.1,5.4,5.7,5.9,6.2,6.8} { \fill[cblue] (\x,-0.4) circle (1.5pt); }
  \draw[thick, cgray] plot[domain=3.9:7.7, samples=40] (\x, {-0.4+0.9*exp(-(\x-5.8)^2)});
\end{tikzpicture}
\end{center}
```

* The paper's code also multiplies $T_a$ by $N$; here we omit the factor

## SIGReg by Hand: Complete Collapse

All embeddings 0: every projection is 0, so $\varphi_N(t) = 1$.

| step | $T$ equals | why |
|:----:|:------------------------------------------------------------|:-----------------------|
| 1 | $\int (1 - e^{-t^2/2})^2\, e^{-t^2/2}\, dt$ | substitute |
| 2 | $\int \big(e^{-t^2/2} - 2 e^{-t^2} + e^{-3t^2/2}\big)\, dt$ | expand the square |
| 3 | $\sqrt{2\pi} - 2\sqrt{\pi} + \sqrt{2\pi/3}$ | $\int e^{-c t^2} dt = \sqrt{\pi / c}$ |

(result) $T = 0.4089$

* The largest value a cloud of zeros can give; see it measured next

## SIGReg, Measured

![](plots/12/j4_sigreg.pdf){width=95%}

* Measured: Gaussian 0.002, one line 0.156, twice as wide 0.246, collapsed 0.409 (Demo J4)

## Few Labels: Does It Help?

![](plots/12/j2_probe.pdf){width=80%}

* Logistic regression on frozen features; JEPA 0.84, random 0.74, MAE 0.87, pixels 0.92 (200 labels)
* On $8 \times 8$ digits pixels already say almost everything: pretraining does not beat them

## Failure Case: Pixel Noise

Gaussian noise of std 0.3 on every pixel, then 200 labels.

| features | clean | noisy |
|:--------------|:-----------:|:-----------:|
| pixels | 0.923 | 0.751 |
| MAE | 0.871 | 0.547 |
| JEPA | 0.839 | 0.338 |

```{=latex}
\begin{center}
\begin{tikzpicture}[font=\scriptsize, node distance=4mm]
  \foreach \y/\w/\t in {1.0/3.76/pixels, 0.5/2.74/MAE, 0/1.69/JEPA} {
    \node[anchor=east] at (0,\y) {\t}; \fill[cred] (0.1,\y-0.15) rectangle (0.1+\w,\y+0.15); }
\end{tikzpicture}
\end{center}
```

* "Ignores unpredictable detail" is a design goal, not a guarantee: measure it
* Tiny images, 1078 of them: a toy result, not a verdict on large JEPAs

## From Images to World Models

Add an **action** to the predictor: it forecasts the representation of the next frame.

```{=latex}
\begin{center}
\begin{tikzpicture}[font=\scriptsize, node distance=4mm]
  \node[fillbox=cgray] (o) {frame $t$}; \node[fillbox=cblue, right=of o] (e) {encoder}; \node[right=of e] (s) {$s_t$};
  \node[fillbox=cgreen, right=of s] (p) {predictor}; \node[right=of p] (n) {$\hat{s}_{t+1}$};
  \node[fillbox=corange, below=of p] (a) {action $a_t$};
  \draw[flow] (o) -- (e); \draw[flow] (e) -- (s); \draw[flow] (s) -- (p); \draw[flow] (a) -- (p); \draw[flow] (p) -- (n);
\end{tikzpicture}
\end{center}
```

* V-JEPA 2: video pretraining, then an action-conditioned predictor used to plan robot motions [@assran2025]
* Choosing actions from predicted outcomes is the question of Class 13

## Planning With a World Model

<!-- nn: nn-worldmodel -->
```{=latex}
\begin{center}
\resizebox{\ifdim\width>\linewidth\linewidth\else\width\fi}{!}{%
\begin{tikzpicture}[font=\scriptsize,>={Stealth[length=1.8mm]}]
\draw[->,thick,rounded corners=1.5pt,draw=black!75] (0.94,0.00) -- (2.04,0.00);
\draw[->,thick,rounded corners=1.5pt,draw=black!75] (3.56,0.00) -- (4.66,0.00);
\draw[->,thick,rounded corners=1.5pt,draw=black!75] (5.66,0.00) -- (6.76,0.00);
\draw[->,thick,rounded corners=1.5pt,draw=black!75] (7.64,-0.91) -- (7.64,-0.30);
\draw[->,thick,rounded corners=1.5pt,draw=black!75] (8.51,0.00) -- (10.44,0.00);
\draw[->,thick,rounded corners=1.5pt,draw=black!75] (10.95,-0.30) -- (10.95,-0.81);
\draw[->,thick,rounded corners=1.5pt,draw=black!75,dashed] (9.61,-1.21) -- (8.51,-1.21);
\node[rectangle,rounded corners=2pt,draw=cgray!80!black,fill=cgray!15,thick,inner sep=0pt,minimum width=1.87cm,minimum height=0.81cm,align=center] at (0.00,-0.00) {frames up\\to $t$};
\node[rectangle,rounded corners=2pt,draw=cblue!80!black,fill=cblue!15,thick,inner sep=0pt,minimum width=1.53cm,minimum height=0.60cm,align=center] at (2.80,-0.00) {encoder};
\node[rectangle,rounded corners=2pt,draw=cgray!80!black,fill=cgray!15,thick,inner sep=0pt,minimum width=1.00cm,minimum height=0.60cm,align=center] at (5.16,-0.00) {$s_t$};
\node[rectangle,rounded corners=2pt,draw=cgreen!80!black,fill=cgreen!15,thick,inner sep=0pt,minimum width=1.74cm,minimum height=0.60cm,align=center] at (7.64,-0.00) {predictor};
\node[rectangle,rounded corners=2pt,draw=cgray!80!black,fill=cgray!15,thick,inner sep=0pt,minimum width=1.01cm,minimum height=0.60cm,align=center] at (10.95,-0.00) {$\hat s_{t+1}$};
\node[rectangle,rounded corners=2pt,draw=corange!80!black,fill=corange!15,thick,inner sep=0pt,minimum width=1.75cm,minimum height=0.60cm,align=center] at (7.64,-1.21) {action $a_t$};
\node[rectangle,rounded corners=2pt,draw=cred!80!black,fill=cred!15,thick,inner sep=0pt,minimum width=2.68cm,minimum height=0.81cm,align=center] at (10.95,-1.21) {distance to the\\goal code $s_g$};
\node[inner sep=0pt,align=center,text=black!80] at (9.06,-1.02) {search};
\end{tikzpicture}}
\end{center}
```
<!-- /nn -->

* Try action sequences in the **latent** space; keep the one that ends nearest the goal code
* No pixel is ever generated

## Where JEPA Is Used

:::: {.columns}
::: {.column width="58%"}
| model | use |
|:------------|:-----------------------------|
| I-JEPA | image features |
| V-JEPA 2 | understand and anticipate actions in video |
| V-JEPA 2-AC | robot pick and place by planning |
| LeJEPA | pretrain on your own domain |
:::
::: {.column width="40%"}
![](../assets/clips/12/robot-arm.png){width=100%}

\tiny Photo: Auledas, CC BY-SA 4.0 (illustration, not the paper's robot)
:::
::::

* V-JEPA 2: over 1 million hours of video, then under 62 hours of robot video [@assran2025]; research stage, not a product

## Who Else Teaches This

* NYU Deep Learning (LeCun, Canziani): energy-based models and joint embeddings
* Dawid and LeCun: lecture notes on latent-variable energy-based models [@dawid2023]
* Hugging Face Computer Vision Course: a unit on I-JEPA
* Community list of readings: `github.com/AbdelStark/awesome-jepa`

```{=latex}
\begin{center}
\begin{tikzpicture}[font=\scriptsize, node distance=4mm]
  \node[fillbox=cblue] (a) {energy-based models}; \node[fillbox=cgreen, right=of a] (b) {joint embeddings}; \node[fillbox=corange, right=of b] (c) {JEPA};
  \draw[flow] (a) -- (b); \draw[flow] (b) -- (c);
\end{tikzpicture}
\end{center}
```

## Watch: LeCun's Bet on JEPA

Two videos by Welch Labs, playlist *JEPA with Yann LeCun*:

* [Part 1](https://www.youtube.com/watch?v=kYkIdXwW2AE): `youtube.com/watch?v=kYkIdXwW2AE`
* [Part 2](https://www.youtube.com/watch?v=v_jDvpEGTIg): `youtube.com/watch?v=v_jDvpEGTIg`
* [Whole playlist](https://www.youtube.com/playlist?list=PLiaHhY2iBX9jvs1AWv323J0k3YtbLTI8b): `PLiaHhY2iBX9jvs1AWv323J0k3YtbLTI8b`

```{=latex}
\begin{center}
\begin{tikzpicture}[font=\scriptsize]
  \foreach \k/\t in {0/Part 1,1/Part 2} { \node[fillbox=cred, minimum width=3cm, minimum height=1cm] (v\k) at (4*\k,0) {$\blacktriangleright$ \t}; }
  \draw[flow] (v0) -- (v1);
\end{tikzpicture}
\end{center}
```

## DEMO J1--J4: `09_jepa.ipynb`

Demo 12i: masks and weights, training, collapse, probe with few labels, token similarity, noise, SIGReg.

# Choosing and Using

## Which Architecture for Which Data

| data | first choice | why | watch out |
|:-----------------|:---------------------------|:------------------------|:----------------------|
| table | trees, linear (Classes 03, 06, 07) | strong baselines | an MLP rarely wins |
| image | CNN | local patterns, shared weights | few images: augment |
| series, short | ridge on a window, then RNN | seasonality is linear | a baseline can win |
| series, long memory | LSTM, GRU or transformer | gates or direct attention | cost of long inputs |
| text, many examples | transformer | any pair of words | needs data or pre-training |
| text, few examples | tf-idf, logistic regression | the baseline of Class 09 | transformers overfit |

* Start simple; add structure when the baseline fails (@goodfellow2016, chapters 9, 10, 12)

## Summary: One Map

```{=latex}
\begin{center}
\begin{tikzpicture}[font=\scriptsize]
  \node[fillbox=cblue, text width=2.6cm] (a) {\textbf{CNN}\\ same filter everywhere\\ equivariance};
  \node[fillbox=cgreen, text width=2.6cm, right=5mm of a] (b) {\textbf{RNN}\\ same cell at every step\\ hidden state};
  \node[fillbox=corange, text width=2.6cm, right=5mm of b] (c) {\textbf{LSTM, GRU}\\ gates and a cell\\ additive path};
  \node[fillbox=cred, text width=2.6cm, below=5mm of b] (d) {\textbf{Transformer}\\ attention between all pairs\\ positions are added};
  \draw[->] (b) -- (c); \draw[->] (b) -- (d);
\end{tikzpicture}
\end{center}
```

* Each fixes something the MLP left free

## Summary: One Page of Equations

| block | equation |
|:---------------|:---------------------------------------------------------------------------|
| convolution | $y_i = \sum_j w_j x_{i+j}$; $L_{out} = \lfloor (L + 2P - F)/S \rfloor + 1$; $m = C'(F^2 C + 1)$ |
| RNN | $h_t = \tanh(W x_t + U h_{t-1} + b)$; $\partial h_T/\partial h_t = \prod \mathrm{diag}(1 - h_k^2) U$ |
| LSTM | $c_t = f_t \odot c_{t-1} + i_t \odot g_t$; $h_t = o_t \odot \tanh(c_t)$; $m = 4u(d + u + 1)$ |
| GRU | $h_t = z_t \odot h_{t-1} + (1 - z_t) \odot \tilde{h}_t$ |
| attention | $A = \mathrm{softmax}(QK^\top / \sqrt{d_k})$; output $AV$ |
| block | $m = 12\,d^2 + 13\,d$; cost $O(T^2 d + T d^2)$ |

* Shapes: $X$ is $T \times d$ for one sequence; $Q$, $K$, $V$ are $T \times d_k$

## Recap: Library Calls

| task | call | note |
|:----------------|:-------------------------------------------|:------------------------------|
| convolution | `keras.layers.Conv2D(C', F, strides=S, padding="same")` | channels last |
| pooling | `MaxPooling2D(2)`, `GlobalAveragePooling2D()` | |
| RNN, LSTM, GRU | `SimpleRNN(u)`, `LSTM(u)`, `GRU(u)` | `return_sequences=True` for stacking |
| gradient clip | `Adam(lr, clipnorm=1.0)` | |
| attention | `MultiHeadAttention(H, d_k)(x, x)` | can return the weights |
| normalise | `LayerNormalization()` | per token, not per batch |
| positions | add a `PositionalEmbedding` (`faa.neural`) | sinusoids |

## Key Takeaways (1/2)

* An MLP has one weight per input; structure removes weights
* **Convolution**: one filter everywhere; equivariant to shifts
* **RNN**: one cell at every step; gradients vanish or explode
* **LSTM, GRU**: gated cell path; longer memory, not infinite

## Key Takeaways (2/2)

* **Attention**: a weighted average; every pair is one hop
* Blind to order: add positions; cost $T^2$
* **Block**: attention, feed-forward, skips, norm
* On small data a baseline can win: report the seed spread

* **JEPA**: predict the representation of a hidden part; guard against collapse

## Lab 12

| part | task |
|:---------:|:---------------------------------------------------------------------------------|
| A | `conv2d` and `max_pool` by hand against Keras `Conv2D` |
| B | one LSTM step and a run over a sequence against Keras `LSTM`; the GRU |
| C | scaled dot-product attention, masks and positions against `MultiHeadAttention` |
| D | the memory task: RNN, LSTM, GRU and transformer at two lags |
| E, F | home: CNN against MLP on shifted digits; forecast a room temperature, then a nonlinear series with frozen encoders |

## Lab 12: How It Connects

* A, B, C: the convolution, LSTM and attention frames
* Each function meets its Keras twin with the **same weights** (difference near $10^{-7}$)
* D to F reuse the demos: memory, shifted digits, forecasts, the frozen stack

<!-- refs:begin -->
## References

:::: {.columns}
::: {.column width="50%"}
\fontsize{5}{5.8}\selectfont\setlength{\parskip}{1.8pt}

Assran, Mahmoud, Quentin Duval, Ishan Misra, et al. 2023. “Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture.” IEEE Conference on Computer Vision and Pattern Recognition.

Assran, Mido, Adrien Bardes, David Fan, Quentin Garrido, et al. 2025. “V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning.” arXiv Preprint arXiv:2506.09985.

Ba, Jimmy Lei, Jamie Ryan Kiros, and Geoffrey E. Hinton. 2016. “Layer Normalization.” arXiv Preprint arXiv:1607.06450.

Bahdanau, Dzmitry, Kyunghyun Cho, and Yoshua Bengio. 2015. “Neural Machine Translation by Jointly Learning to Align and Translate.” International Conference on Learning Representations.

Balestriero, Randall, and Yann LeCun. 2025. “LeJEPA: Provable and Scalable Self-Supervised Learning without the Heuristics.” arXiv Preprint arXiv:2511.08544.

Cho, Kyunghyun, Bart van Merriënboer, Çağlar Gülçehre, et al. 2014. “Learning Phrase Representations Using RNN Encoder-Decoder for Statistical Machine Translation.” Conference on Empirical Methods in Natural Language Processing, 1724–34.

Dawid, Anna, and Yann LeCun. 2023. “Introduction to Latent Variable Energy-Based Models: A Path towards Autonomous Machine Intelligence.” arXiv Preprint arXiv:2306.02572.

Dosovitskiy, Alexey, Lucas Beyer, Alexander Kolesnikov, et al. 2021. “An Image Is Worth 16x16 Words: Transformers for Image Recognition at Scale.” International Conference on Learning Representations.

Elman, Jeffrey L. 1990. “Finding Structure in Time.” Cognitive Science 14 (2): 179–211.

:::
::: {.column width="50%"}
\fontsize{5}{5.8}\selectfont\setlength{\parskip}{1.8pt}

Gers, Felix A., Jürgen Schmidhuber, and Fred Cummins. 2000. “Learning to Forget: Continual Prediction with LSTM.” Neural Computation 12 (10): 2451–71.

Goodfellow, Ian, Yoshua Bengio, and Aaron Courville. 2016. Deep Learning. MIT Press.

He, Kaiming, Xiangyu Zhang, Shaoqing Ren, and Jian Sun. 2016. “Deep Residual Learning for Image Recognition.” IEEE Conference on Computer Vision and Pattern Recognition, 770–78.

Hochreiter, Sepp, and Jürgen Schmidhuber. 1997. “Long Short-Term Memory.” Neural Computation 9 (8): 1735–80.

Jumper, John, Richard Evans, Alexander Pritzel, et al. 2021. “Highly Accurate Protein Structure Prediction with AlphaFold.” Nature 596: 583–89. https://doi.org/10.1038/s41586-021-03819-2.

Krizhevsky, Alex, Ilya Sutskever, and Geoffrey E. Hinton. 2012. “ImageNet Classification with Deep Convolutional Neural Networks.” Advances in Neural Information Processing Systems 25: 1097–105.

LeCun, Yann, Léon Bottou, Yoshua Bengio, and Patrick Haffner. 1998. “Gradient-Based Learning Applied to Document Recognition.” Proceedings of the IEEE 86 (11): 2278–324.

Pascanu, Razvan, Tomas Mikolov, and Yoshua Bengio. 2013. “On the Difficulty of Training Recurrent Neural Networks.” International Conference on Machine Learning, 1310–18.

Vaswani, Ashish, Noam Shazeer, Niki Parmar, et al. 2017. “Attention Is All You Need.” Advances in Neural Information Processing Systems 30: 5998–6008.

:::
::::
<!-- refs:end -->
