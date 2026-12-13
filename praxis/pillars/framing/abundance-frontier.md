---
# Scaling-section fragment, slotted directly after the scaling figure: Figure
# 1's U read as a supply-and-demand chart. What it adds to the paper, in order:
# the minimum is a marginal condition, not the crossing; "efficient" is relative
# to a frontier, so the paper's claim is a frontier shift, not a better point;
# double descent already broke the U, by abundance (scale), which a
# million-parameter model cannot use; a local code is a rival good and a
# distributed one non-rival, with interference (crosstalk) as the congestion
# price, affordable under sparse demand; the two figures are the two economies.
# Gated on the thread only: a reading of the paper's own figures. Idea and
# corrections are in next/abundance.md.
section: abundance
order: 10
requires:
  thread: blind_watchmaking
---

\subsection{Scarcity and abundance}

The left panel of Figure~\ref{fig:landscape} has the shape of a
supply-and-demand chart, and reading it as one sharpens the claim this paper
makes. Demand is the complexity of the signal; supply is the model's capacity.
Bias is a shortage, signal the model cannot express. Variance is a surplus,
capacity left over to fit noise. Model selection matches supply to demand, and
the bottom of the U is where it succeeds: where the last unit of complexity
removes as much bias as it adds variance, marginal benefit against marginal
cost. Figure~\ref{fig:landscape} draws totals, so its curves need not cross at
that point. Supply and demand are drawn in margins, and redrawn in margins the
two charts are twins (Figure~\ref{fig:market}): the curves cross at the minimum,
and a model held away from it by a ceiling or a floor on complexity loses a
triangle of error, as a market held away from equilibrium loses a triangle of
surplus.

\begin{figure}[ht]
  \centering
  \begin{minipage}[b]{0.48\linewidth}\centering
  \begin{tikzpicture}
    \begin{axis}[
      width=5.8cm, height=5.0cm,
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
      \addplot[blue!55, dashed, thick] {3 - 0.6*x};
      \addplot[blue!55, dotted, thick] {0.4 + 0.5*x};
      \node[font=\scriptsize, blue!55, anchor=west] at (axis cs:3.9,0.6)
        {demand};
      \node[font=\scriptsize, blue!55, anchor=west] at (axis cs:3.9,2.35)
        {supply};
      \draw[densely dashed, gray] (axis cs:1.4,0) -- (axis cs:1.4,3.1);
      \node[font=\scriptsize, gray, anchor=south] at (axis cs:1.4,3.1)
        {ceiling};
      \draw[densely dashed, gray] (axis cs:3.4,0) -- (axis cs:3.4,3.1);
      \node[font=\scriptsize, gray, anchor=south] at (axis cs:3.4,3.1) {floor};
      \fill[black] (axis cs:2.364,1.582) circle (1.6pt);
      \draw[gray] (axis cs:2.364,1.482) -- (axis cs:2.364,0.35);
      \node[font=\scriptsize, anchor=north] at (axis cs:2.364,0.35)
        {equilibrium};
    \end{axis}
  \end{tikzpicture}
  \end{minipage}\hfill
  \begin{minipage}[b]{0.48\linewidth}\centering
  \begin{tikzpicture}
    \begin{axis}[
      width=5.8cm, height=5.0cm,
      xlabel={model complexity}, ylabel={error per unit},
      xtick=\empty, ytick=\empty,
      axis lines=left, enlargelimits=true, clip=false,
      domain=0:4, samples=80, ymin=0, ymax=2.0,
      every axis x label/.style={at={(axis description
        cs:0.5,-0.05)},anchor=north,font=\small},
      every axis y label/.style={at={(axis description
        cs:-0.03,0.5)},rotate=90,anchor=south,font=\small},
    ]
      \fill[gray!25] (axis cs:1.010,0.847) -- (axis cs:1.066,0.810) -- (axis
        cs:1.122,0.774) -- (axis cs:1.179,0.740) -- (axis cs:1.235,0.708) --
        (axis cs:1.291,0.676) -- (axis cs:1.347,0.647) -- (axis cs:1.403,0.618)
        -- (axis cs:1.459,0.591) -- (axis cs:1.516,0.565) -- (axis
        cs:1.572,0.540) -- (axis cs:1.628,0.517) -- (axis cs:1.684,0.494) --
        (axis cs:1.740,0.472) -- (axis cs:1.796,0.451) -- (axis cs:1.853,0.432)
        -- (axis cs:1.909,0.413) -- (axis cs:1.909,0.413) -- (axis
        cs:1.853,0.402) -- (axis cs:1.796,0.391) -- (axis cs:1.740,0.381) --
        (axis cs:1.684,0.370) -- (axis cs:1.628,0.359) -- (axis cs:1.572,0.349)
        -- (axis cs:1.516,0.338) -- (axis cs:1.459,0.327) -- (axis
        cs:1.403,0.317) -- (axis cs:1.347,0.306) -- (axis cs:1.291,0.295) --
        (axis cs:1.235,0.285) -- (axis cs:1.179,0.274) -- (axis cs:1.122,0.263)
        -- (axis cs:1.066,0.253) -- (axis cs:1.010,0.242) -- cycle;
      \fill[gray!25] (axis cs:1.909,0.413) -- (axis cs:1.971,0.425) -- (axis
        cs:2.034,0.436) -- (axis cs:2.096,0.448) -- (axis cs:2.159,0.460) --
        (axis cs:2.222,0.472) -- (axis cs:2.284,0.484) -- (axis cs:2.347,0.496)
        -- (axis cs:2.409,0.508) -- (axis cs:2.472,0.520) -- (axis
        cs:2.535,0.532) -- (axis cs:2.597,0.543) -- (axis cs:2.660,0.555) --
        (axis cs:2.722,0.567) -- (axis cs:2.785,0.579) -- (axis cs:2.847,0.591)
        -- (axis cs:2.910,0.603) -- (axis cs:2.910,0.185) -- (axis
        cs:2.847,0.195) -- (axis cs:2.785,0.205) -- (axis cs:2.722,0.215) --
        (axis cs:2.660,0.226) -- (axis cs:2.597,0.238) -- (axis cs:2.535,0.250)
        -- (axis cs:2.472,0.263) -- (axis cs:2.409,0.276) -- (axis
        cs:2.347,0.291) -- (axis cs:2.284,0.306) -- (axis cs:2.222,0.321) --
        (axis cs:2.159,0.338) -- (axis cs:2.096,0.355) -- (axis cs:2.034,0.373)
        -- (axis cs:1.971,0.393) -- (axis cs:1.909,0.413) -- cycle;
      \addplot[blue!55, dashed, thick] {1.9*exp(-0.8*x)};
      \addplot[blue!55, dotted, thick] {0.05 + 0.19*x};
      \node[font=\scriptsize, blue!55, anchor=west, align=left] at (axis
        cs:3.9,0.12) {bias\\removed};
      \node[font=\scriptsize, blue!55, anchor=west, align=left] at (axis
        cs:3.9,0.86) {variance\\added};
      \draw[densely dashed, gray] (axis cs:1.01,0) -- (axis cs:1.01,1.95);
      \node[font=\scriptsize, gray, anchor=south] at (axis cs:1.01,1.95)
        {ceiling};
      \draw[densely dashed, gray] (axis cs:2.91,0) -- (axis cs:2.91,1.95);
      \node[font=\scriptsize, gray, anchor=south] at (axis cs:2.91,1.95)
        {floor};
      \fill[black] (axis cs:1.909,0.413) circle (1.6pt);
      \draw[gray] (axis cs:1.909,0.353) -- (axis cs:1.909,0.12);
      \node[font=\scriptsize, anchor=north] at (axis cs:1.909,0.12) {min};
    \end{axis}
  \end{tikzpicture}
  \end{minipage}
  \caption{Schematic, not measured. \textbf{Left:} supply and demand. A ceiling
  on quantity below the equilibrium leaves trades unmade that buyers valued
  above their cost; a floor above it forces trades that cost more than they are
  worth. The shaded triangles are the surplus lost either way, the deadweight.
  \textbf{Right:} the bias-variance tradeoff drawn the same way, in margins
  rather than the totals of Figure~\ref{fig:landscape}: the bias the next unit
  of complexity removes, and the variance it adds. The curves cross exactly at
  the minimum of the U. Complexity held below it by a ceiling loses the left
  triangle as excess bias, and held above it by a floor loses the right
  triangle as excess variance; each triangle's area is the error above the
  minimum. Both charts choose the best point on curves held fixed; neither can
  show the curves moving, which is the change this section is about.}
  \label{fig:market}
\end{figure}

A control on error itself is a different instrument, and a useful one. A floor
on training error - the gradient reversed whenever the loss falls below a set
level, so that it hovers there instead of racing to zero - is
flooding~\cite{ishida2020}, and it improves generalization because the race to
zero training error is the race into variance. A ceiling, error held under a
level by a Lagrange multiplier rather than a fixed weight~\cite{rezende2018},
guards the other side; the framework's harmonic head enforces its smoothness
prior the same way. Neither is the horizontal line of a price control. A price
control fixes the price and lets quantity fall where it may, so it always
destroys surplus. An error floor or ceiling fixes the outcome and lets training
find the complexity that reaches it: set at the right level it guards the
minimum instead of distorting it, and set at the wrong one it loses exactly the
triangles of Figure~\ref{fig:market}.

Economics calls such a point efficient, and the word carries a condition that
is easy to drop. An allocation is efficient relative to a frontier: given the
technology, nothing improves one term without worsening the other. Efficiency
takes the frontier as given, so scarcity is its premise rather than its
finding, and no choice of a point on the curve escapes it. What escapes it is a
different curve. Read that way, the claim of Section~\ref{sec:manifold} is not
a better point on the U. It is that when bias and variance are carried by
separate parameters, the one-knob frontier is not the boundary of what can be
reached.

The U has been broken once already, and by abundance. Past the point where a
model can fit its training set exactly, test error falls again as capacity
grows - double descent~\cite{belkin2019,nakkiran2020} - and the variance of a
wide network can fall with width rather than rise~\cite{neal2018}. That escape
is scale: enough parameters and data that surplus capacity stops spoiling. It
is the road this paper calls a bias, and a model of a million parameters cannot
take it, because it sits on the left of the curve, where capacity is scarce.
Whatever moves its frontier has to be structure, not surplus.

Structure can stand in for surplus where capacity is shared rather than owned.
A local code is a rival good: a unit spent on one pattern is unavailable to the
next, so cost grows with the patterns served, which is the linear side of the
conjecture. A distributed code is non-rival: every pattern draws on every
component, and $K$ components address exponentially many configurations, which
is the logarithmic side. Sharing is not free. Its price is interference in the
other sense of the word, crosstalk between patterns that use the same
components, the congestion of a shared road. It is affordable when demand is
sparse: networks pack features into shared dimensions exactly when those
features seldom occur together~\cite{elhage2022}. And once the combinations
outnumber anything that could be tried, the scarce resource moves from the
components to the selection of combinations worth using, as it does when new
ideas are made by recombining old ones~\cite{weitzman1998}. That is the
conjecture's open half, restated: not whether the configurations exist, but
whether training finds them.

The two figures are then two economies. The left panel of
Figure~\ref{fig:landscape} is the economy of scarcity: one budget, two terms,
and the best compromise between them. Figure~\ref{fig:scaling} is the economy
of abundance, in the shape information goods have - a fixed cost paid once, the
frozen basis, and a marginal cost that nearly vanishes after it, so it loses at
small $N$ and wins at scale. The bias does not disappear from that picture. A
learner with no prior generalizes to nothing~\cite{mitchell1980}, and a frozen
lattice is a strong prior. What changes is what the prior costs: a complete
basis limits which functions are cheap, not which can be reached. Whether this
architecture lives in the second economy is the measurement, and the
code-shape reads above are where it begins.
