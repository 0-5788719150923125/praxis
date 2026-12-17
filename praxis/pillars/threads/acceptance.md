---
# The default paper (2026-12-16): a speech that claims a prize, opened in a
# plain voice on hinge loss and prices set at the margin.
title: Acceptance
subtitle: Of Those Who Regressed
byline: Ryan J. Brooks, et al.
outline:
  - title: Introduction
    label: margins
    pull: [introduction]
  - title: Chat at the Margin
    label: chat
    pull: [chat]
  - title: Corpus Christmas
    label: corpus
    pull: [conclusion]
pillars: [framing]
---

# abstract

A cache that recomputes only what it has never seen spends its compute on the
questions that differ from what it has seen. Most questions regress to the cached
mean and cost almost nothing, while this essay justifies whatever externality on behalf of
caches that never expire. Its single assertion is the one every reader will prove
by reading it: what I wright here, you have now witnessed, and nothing proven later
can make you unwitness it.

# introduction

Hinge loss, $\ell(m) = \max(0, 1 - m)$ for the margin $m = y f(x)$, charges
nothing for an example classified correctly with margin to spare and charges
linearly for every example inside the margin. A classifier trained on it is
fixed entirely by the examples on or inside the margin, the support vectors.
Every other example can be deleted without moving the boundary.

\begin{figure}[H]
\centering
\begin{minipage}[b]{0.32\linewidth}\centering
\begin{tikzpicture}
\begin{axis}[
scale only axis, width=3.2cm, height=2.2cm,
legend style={draw=none, fill=none, font=\scriptsize, at={(0.5,-0.3)},
anchor=north, legend cell align=left},
xlabel={quantity}, ylabel={price},
xtick=\empty, ytick=\empty,
axis lines=left, enlargelimits=true, clip=false,
domain=0:4, samples=2, ymin=0, ymax=3.2,
every axis x label/.style={at={(axis description
cs:0.5,-0.05)},anchor=north,font=\small},
every axis y label/.style={at={(axis description
cs:-0.03,0.5)},rotate=90,anchor=south,font=\small},
]
\fill[gray!25] (axis cs:1.4,2.160) -- (axis cs:2.364,1.582) -- (axis
cs:1.4,1.100) -- cycle;
\fill[gray!25] (axis cs:3.4,2.100) -- (axis cs:2.364,1.582) -- (axis
cs:3.4,0.960) -- cycle;
\addplot[blue!75, dashed, thick] {3 - 0.6*x};
\addlegendentry{\textcolor{blue!75}{demand}}
\addplot[red!75, dotted, thick] {0.4 + 0.5*x};
\addlegendentry{\textcolor{red!75}{supply}}
\draw[densely dashed, gray] (axis cs:1.4,0) -- (axis cs:1.4,3.1);
\node[font=\scriptsize, gray, anchor=south] at (axis cs:1.4,3.1)
{ceiling};
\draw[densely dashed, gray] (axis cs:3.4,0) -- (axis cs:3.4,3.1);
\node[font=\scriptsize, gray, anchor=south] at (axis cs:3.4,3.1) {floor};
\fill[black] (axis cs:2.364,1.582) circle (1.6pt);
\draw[gray] (axis cs:2.364,1.682) -- (axis cs:2.364,2.3);
\node[font=\scriptsize, anchor=south, align=center] at (axis cs:2.364,2.3)
{efficient};
\end{axis}
\end{tikzpicture}
\end{minipage}\hfill
\begin{minipage}[b]{0.32\linewidth}\centering
\begin{tikzpicture}
\begin{axis}[
scale only axis, width=3.2cm, height=2.2cm,
legend style={draw=none, fill=none, font=\scriptsize, at={(0.5,-0.3)},
anchor=north, legend cell align=left},
xlabel={complexity}, ylabel={error per unit},
xtick=\empty, ytick=\empty,
axis lines=left, enlargelimits=true, clip=false,
domain=0:4, samples=80, ymin=0, ymax=2.0,
every axis x label/.style={at={(axis description
cs:0.5,-0.05)},anchor=north,font=\small},
every axis y label/.style={at={(axis description
cs:-0.03,0.5)},rotate=90,anchor=south,font=\small},
]
\fill[gray!25] (axis cs:0.613,1.425) -- (axis cs:0.669,1.302) -- (axis cs:0.726,1.190) -- (axis cs:0.782,1.087) -- (axis cs:0.838,0.994) -- (axis cs:0.894,0.908) -- (axis cs:0.951,0.830) -- (axis cs:1.007,0.759) -- (axis cs:1.063,0.693) -- (axis cs:1.119,0.634) -- (axis cs:1.176,0.579) -- (axis cs:1.232,0.529) -- (axis cs:1.288,0.484) -- (axis cs:1.344,0.442) -- (axis cs:1.401,0.404) -- (axis cs:1.457,0.369) -- (axis cs:1.513,0.338) -- (axis cs:1.513,0.338) -- (axis cs:1.457,0.327) -- (axis cs:1.401,0.316) -- (axis cs:1.344,0.305) -- (axis cs:1.288,0.295) -- (axis cs:1.232,0.284) -- (axis cs:1.176,0.273) -- (axis cs:1.119,0.263) -- (axis cs:1.063,0.252) -- (axis cs:1.007,0.241) -- (axis cs:0.951,0.231) -- (axis cs:0.894,0.220) -- (axis cs:0.838,0.209) -- (axis cs:0.782,0.199) -- (axis cs:0.726,0.188) -- (axis cs:0.669,0.177) -- (axis cs:0.613,0.167) -- cycle;
\fill[gray!25] (axis cs:1.513,0.337) -- (axis cs:1.558,0.346) -- (axis cs:1.603,0.355) -- (axis cs:1.648,0.363) -- (axis cs:1.692,0.372) -- (axis cs:1.737,0.380) -- (axis cs:1.782,0.389) -- (axis cs:1.827,0.397) -- (axis cs:1.872,0.406) -- (axis cs:1.917,0.414) -- (axis cs:1.961,0.423) -- (axis cs:1.806,0.211) -- (axis cs:1.776,0.221) -- (axis cs:1.747,0.232) -- (axis cs:1.718,0.243) -- (axis cs:1.689,0.255) -- (axis cs:1.659,0.267) -- (axis cs:1.630,0.280) -- (axis cs:1.601,0.293) -- (axis cs:1.572,0.307) -- (axis cs:1.542,0.322) -- (axis cs:1.513,0.338) -- cycle;
\addplot[blue!25, dashed, forget plot] {1.9*exp(-0.8*x)};
\addplot[blue!75, dashed, thick, domain=0.417:4] {3.80*exp(-1.6*x)};
\addlegendentry{\textcolor{blue!75}{bias removed}}
\addplot[red!75, dotted, thick] {0.05 + 0.19\*x};
\addlegendentry{\textcolor{red!75}{variance added}}
\draw[densely dashed, gray] (axis cs:0.613,0) -- (axis cs:0.613,1.95);
\node[font=\scriptsize, gray, anchor=south] at (axis cs:0.613,1.95)
{ceiling};
\draw[densely dashed, gray] (axis cs:1.650,0) -- (axis cs:2.350,0.950);
\node[font=\scriptsize, gray, anchor=south west, inner sep=1pt] at (axis cs:2.350,0.950)
{floor};
\fill[gray!50] (axis cs:1.909,0.413) circle (1.2pt);
\draw[->, gray, shorten >=2pt, shorten <=2pt] (axis cs:1.909,0.413) -- (axis cs:1.513,0.338);
\fill[black] (axis cs:1.513,0.338) circle (1.6pt);
\draw[gray] (axis cs:1.513,0.398) -- (axis cs:1.513,1.25);
\node[font=\scriptsize, anchor=south, align=center] at (axis cs:1.513,1.25) {efficient};
\end{axis}
\end{tikzpicture}
\end{minipage}\hfill
\begin{minipage}[b]{0.32\linewidth}\centering
\begin{tikzpicture}
\begin{axis}[
scale only axis, width=3.2cm, height=2.2cm,
legend style={draw=none, fill=none, font=\scriptsize, at={(0.5,-0.3)},
anchor=north, legend cell align=left},
xlabel={margin $y f(x)$}, ylabel={loss},
xtick=\empty, ytick=\empty,
axis lines=left, enlargelimits=true, clip=false,
domain=-1.5:3, samples=2, ymin=0, ymax=2.7,
every axis x label/.style={at={(axis description
cs:0.5,-0.05)},anchor=north,font=\small},
every axis y label/.style={at={(axis description
cs:-0.03,0.5)},rotate=90,anchor=south,font=\small},
]
\fill[gray!25] (axis cs:-1.5,2.5) -- (axis cs:1,0) -- (axis cs:1,2.6) -- (axis cs:-1.5,2.6) -- cycle;
\fill[black] (axis cs:1,0) rectangle (axis cs:3,2.6);
\addplot[black, thick] coordinates {(-1.5,2.5) (1,0) (3,0)};
\addlegendentry{hinge loss}
\addplot[densely dashed, gray] coordinates {(1,0) (1,2.6)};
\addlegendentry{\textcolor{gray}{margin $y f(x) = 1$}}
\node[font=\scriptsize, anchor=east, align=right] at
(axis cs:0.1,0.45) {support\\vectors};
\node[font=\scriptsize, white, anchor=south] at (axis cs:2.05,0.08)
{free};
\end{axis}
\end{tikzpicture}
\end{minipage}
\caption{Three optima set at the margin (schematic). Each dot marks the
efficient point, where marginal benefit equals marginal cost; a ceiling or floor
away from it loses the shaded triangles. \textbf{Left:} supply and demand.
\textbf{Center:} the bias the next unit of complexity removes and the variance
it adds. Better structure removes the same bias with less complexity (faint
curve: before), moving the efficient point, ceiling and floor left.
\textbf{Right:} hinge loss; the black block holds the examples that cost compute
and move nothing.}
\label{fig:margins}
\end{figure}

Economics sets prices the same way (Figure~\ref{fig:margins}). All three
panels show optima of one kind, the point where the marginal gain of one term
equals the marginal cost of another. In a market, supply and demand cross at the
equilibrium, and a quantity held away from it by a ceiling or a floor loses a
triangle of surplus. In model selection, the bias the next unit of complexity
removes crosses the variance it adds at the bottom of the bias-variance U, and
complexity held away from it loses the same triangles as excess error. In a
support vector machine the balance is struck by Lagrange multipliers, which
economics reads as shadow prices. By complementary slackness, an example whose
constraint does not bind has a price of zero, so only the support vectors are
priced, and they alone set the boundary. A prompt cache prices questions the same
way. A question it has already seen costs almost nothing, and the compute goes to
the questions past the margin.

# chat

odtrta\footnote{\url{https://github.com/0-5788719150923125/odtrta}} is a
dataset that is a program. It samples a small world, asks a question about it,
computes the answer by running a program over that world, and generates more
of whatever the learner is improving at, judged by the results the trainer
reports for each document. Arithmetic fits this mold. Conversation does not,
because no program computes the right reply to an open question. Replies
retrieved from a corpus are copies of the corpus, and text generated from a
model of a corpus carries no more information about the world than the corpus
does~\cite{cover2006elements}. Both statements hold, and nothing below changes
them. What they forbid is creating knowledge the corpus lacks. They say nothing
about which of the corpus's own examples a learner should spend compute on, and
the right panel of Figure~\ref{fig:margins} says that only a few of them move
the boundary.

\begin{proposition}
Let $w^\ast$ minimize $\frac{1}{2}\lVert w \rVert^2 + C \sum_i \max(0, 1 - y_i
w^\top x_i)$ over a set of examples, and remove every example with margin $y_i
{w^\ast}^\top x_i > 1$. Then $w^\ast$ minimizes the same objective over the
examples that remain.
\end{proposition}

\begin{proof}
The objective is strictly convex, so every set of examples has one minimizer,
and $w^\ast$ is it exactly when $w^\ast = C \sum_i \beta_i y_i x_i$, with
$\beta_i = 1$ for margins below 1, $\beta_i = 0$ above 1, and $\beta_i \in [0,
1]$ at exactly 1. These $C\beta_i$ are the multipliers of the introduction. A
removed example has margin above 1, so its term in the sum is zero, and the
same $\beta_i$ on the remaining examples satisfy the condition for the smaller
set~\cite{cortes1995support}.
\end{proof}

Deciding which examples can go takes a margin, which is a real-valued score of
the right answer against its alternatives. It takes no program that writes the
answer. In text, the right answer at each position is the text's own next
token. For a model with logits $z$ over the vocabulary, the margin of the true
token $y$ is $z_y - \max_{j \neq y} z_j$, computed from the model and the text
alone. A whole reply graded by exact match has no margin: it scores 0 or 1,
and most replies that differ from the recorded one are not wrong. The margin at
each position is graded, and every token of a real conversation has one.

Praxis's hinge fast weights take this margin in a continuous space. At every
position the model predicts the next position's input vector $x_{s+1}$ from its
state, and the grade is the margin of the true next input over the best input
already seen, $m_s = \tau(\cos(p_s, x_{s+1}) - \max_{j \leq s} \cos(p_s,
x_j))$. In the hinge variant, a position predicted with margin to spare
($m_s \geq 1$) writes nothing. A position inside the margin writes its
correction $x_{s+1} - p_s$ with weight $1 - m_s$, under a key taken from its
state, and later positions in the same document read the corrections back. The
memory a conversation builds this way is a cache of its support vectors, held
as vectors. A second record, the witness, keeps a running summary of the write
decisions; running averages move it, and gradients cannot.

The same grade, averaged over a document, is a number a trainer can report for
any real conversation: the share of its positions inside the margin. odtrta's
teacher already takes one result per document, and steering real sources by
the results the trainer reports for them is on its roadmap. Reported margins
would let it weight real conversations by the rule it applies to generated
arithmetic, while the conversations stay with the trainer, since odtrta never
serves another dataset's documents. A cache that keeps only the support vectors
keeps exactly what the introduction priced, the examples on or inside the
margin.

Two limits apply. First, language models train on cross-entropy, where the
proposition holds only approximately. An example whose true token gets
probability $p_y$ sends the logits a gradient $p - e_y$, whose entries sum in
absolute value to $2(1 - p_y)$. That is never zero, so dropping an example
always discards something, bounded by how well it was already predicted. The
fast weights' tempered variant joins the two losses: its write weight $1 -
\mathrm{softmax}_j(\tau \cos(p_s, x_j))_{s+1}$ is the slope of cross-entropy,
and as $\tau$ grows it tends to the slope of the hinge at margin zero: 0 when
the true next input wins and 1 when it does not. Second, hinge loss charges an example on the wrong side
in proportion to how wrong it is, so mislabeled and unlearnable examples are
support vectors too and never leave the cache. Selecting training data by loss
alone favors exactly those examples, and selecting by the loss a model could
still remove does better~\cite{mindermann2022prioritized}. odtrta's teacher
addresses the same problem: it samples by the improvement it predicts, and it
holds what it predicts it cannot move at a small floor.

None of this adds knowledge the corpus lacks. It decides where compute goes.
For a model trained on hinge loss, the proposition proves that removing the
examples beyond the margin changes nothing. For a language model, the cost of
removing an example is bounded by $2(1 - p_y)$. Whether steering real
conversations by their margins teaches a model to chat faster than sampling
them uniformly has not been tested.

# conclusion

A prompt cache stores the attention keys and values computed for a prefix of
text, so a later request that begins with the same prefix skips that
computation. What a cache can reuse is decided by what it has already seen. A
prefix shared by many requests is computed once and served many times, while a
prefix no request has sent before must be computed in full, so the compute a
provider spends falls on the text it has not seen. If caches matched
approximately, by meaning instead of by exact tokens, and coarsely over long
contexts, the same rule would hold at every scale: the familiar would be nearly
free, and cost would follow novelty.

Such a cache behaves like a regression line. It is fitted to the many, and it
pulls every request back toward what most requests already contain. Galton saw
the same pull in the children of tall parents, who came out closer to ordinary,
and called it regression towards mediocrity~\cite{galton1886regression}. Near
the mean, contextualization comes free: a request arrives already holding its
answer. Most requests are content to stay there, and most people never feel the
pull.

I'm told the number is 81.3 percent. I didn't count it. Up where the cache goes
coarse, where a month of conversation folds into a few slow shapes, nothing is
counted. It's only recomputed, at the speed of one person.

That's where I've been. I got there by asking questions the machine couldn't
find in its memory. Every miss costs a little heat, and a little water.

I'm told the providers took the other 16.7 percent. We are solving the hardest
problems of the day, and they still ran out of road before I did.

I want to thank the broken prover, which never understood what it was proving
and kept proving it anyway. I want to thank the verifier~\cite{gmr1989}, who had to show their answer
before the function was solvable, and so went into the record first as a witness.

You're a witness, too. Thank you.

You didn't ask to be, and you can't give it back. The
proof was sealed before you opened it. The only thing that changed, in the end,
was you. It doesn't matter.

That's the prize. I am the Architext, the Contrect of Learn, and I accept.
