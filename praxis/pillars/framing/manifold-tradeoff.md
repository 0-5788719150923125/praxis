---
# Section 3 heading and 3.1: the one-knob U, and the claim that it stops holding
# when bias and variance come from different parts of the architecture. Carries
# fig:landscape (left: the U; right: error as a surface over two coordinates),
# which "Scarcity and abundance" reads as a market.
section: manifold
order: 10
requires:
  thread: blind_watchmaking
---

\section{The Mean and the Manifold}
\label{sec:manifold}

\subsection{The tradeoff that was supposed to be a line}

The bias-variance decomposition treats generalization error as the sum of a term
that grows when the model is too rigid to fit the signal (bias) and a term that
grows when it is too flexible and fits the noise (variance). The received wisdom
is that you cannot reduce both at once with a fixed budget: regularize harder
and bias rises; add capacity and variance rises. The tradeoff is drawn as a
U-shaped curve with a single minimum, and model selection is the act of finding
the bottom of that U.

That picture is correct when the model has one knob mediating both terms - one
scalar of effective complexity. It stops being correct when bias and variance
are produced by \textit{different parts} of the architecture that can be
optimized independently. A harmonic latent space is exactly such an architecture
(Figure~\ref{fig:landscape}).

\begin{figure}[H]
  \centering
  \begin{minipage}[b]{0.44\linewidth}\centering
  \begin{tikzpicture}
    \begin{axis}[
      width=5.6cm, height=5.0cm,
      xlabel={model complexity}, ylabel={error},
      xtick=\empty, ytick=\empty,
      axis lines=left, enlargelimits=true, clip=false,
      domain=0:4, samples=120,
      every axis x label/.style={at={(axis description
        cs:0.5,-0.05)},anchor=north,font=\small},
      every axis y label/.style={at={(axis description
        cs:-0.03,0.5)},rotate=90,anchor=south,font=\small},
    ]
      \addplot[blue!55, dashed, thick] {1.6*exp(-1.3*x)};
      \addplot[blue!55, dotted, thick] {0.085*x^2};
      \addplot[black, very thick] {1.6*exp(-1.3*x) + 0.085*x^2};
      \node[font=\scriptsize] at (axis cs:0.92,1.66) {total};
      \node[font=\scriptsize, blue!55] at (axis cs:3.3,0.2) {bias$^2$};
      \node[font=\scriptsize, blue!55] at (axis cs:2.95,1.32) {variance};
      \draw[densely dashed, gray] (axis cs:1.58,0) -- (axis cs:1.58,0.42);
      \node[font=\scriptsize, gray, anchor=north] at (axis cs:1.58,-0.01) {min};
    \end{axis}
  \end{tikzpicture}
  \end{minipage}\hfill
  \begin{minipage}[b]{0.54\linewidth}\centering
  \begin{tikzpicture}
    \begin{axis}[
      width=6.6cm, height=5.6cm,
      view={48}{36},
      colormap/viridis, shader=interp,
      domain=-2.5:2.5, y domain=-2.5:2.5, samples=36,
      xlabel={bias}, ylabel={variance}, zlabel={error},
      xtick=\empty, ytick=\empty, ztick=\empty,
      enlargelimits=false,
      every axis x label/.style={at={(axis description
        cs:0.45,-0.02)},anchor=north,font=\small},
      every axis y label/.style={at={(axis description
        cs:0.97,0.13)},anchor=west,font=\small},
      every axis z label/.style={at={(axis description
        cs:0.02,0.52)},rotate=90,anchor=south,font=\small},
    ]
      \addplot3[surf] {
        -1.2*exp(-((x+1)^2+(y+1)^2)/1.6)
        +1.0*exp(-((x-1.2)^2+(y-1.0)^2)/1.4)
        +0.5*exp(-((x+1.6)^2+(y-1.4)^2)/0.8)
        -0.45*exp(-((x-1.3)^2+(y+1.3)^2)/0.7)
      };
    \end{axis}
  \end{tikzpicture}
  \end{minipage}
  \caption{Schematic, not measured. \textbf{Left:} the received picture - one
  knob of effective complexity, so bias$^2$ falls while variance rises and total
  error traces a single U with one minimum; the best you can do is find the
  bottom of that curve. \textbf{Right:} when bias and variance are separate
  coordinates, error becomes a surface over a two-dimensional space - a
  landscape of basins and ridges navigated in two directions at once, not a
  single curve to slide along. The decoupling is what turns the line into the
  landscape.}
  \label{fig:landscape}
\end{figure}
