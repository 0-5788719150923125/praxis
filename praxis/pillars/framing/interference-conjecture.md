---
# Section 5.2: the scaling conjecture itself. A consensus (mean) model
# spends resources linearly in the patterns it holds; an interference model
# needs on the order of log N components. Carries fig:scaling. The counting
# half is derived in interference-capacity, which follows.
section: interference
order: 5
requires:
  thread: blind_watchmaking
---

\subsection{Linear consensus, logarithmic composition}

Here is the claim the rest of the paper has been building toward, stated as a
conjecture because that is what it is.

A model that represents its corpus as a \textit{mean} - a consensus, an average
of examples - must spend resources roughly in proportion to the number of
distinct patterns it needs to express. To hold $N$ patterns it allocates
capacity that grows with $N$. This is the linear regime, and it is consistent
with why scaling laws ask for ever more parameters and tokens to buy each
further increment of capability~\cite{kaplan2020}.

A model that represents its corpus as \textit{interference} - a superposition of
$K$ frequency components - addresses a combinatorially larger space. $K$
components with learnable amplitudes and frozen, equidistributed phases produce
a field whose distinguishable configurations grow exponentially in $K$, because
it is the \textit{pattern of constructive and destructive interference} across
components that carries information, not the components individually. To express
$N$ configurations you need on the order of $\log N$ components. This is the
logarithmic regime (Figure~\ref{fig:scaling}). The same asymmetry shows up in
time: the transform that builds the field is $O(n \log n)$, and a single
transform realizes the whole interference pattern at once rather than
enumerating its parts.

\begin{figure}[ht]
    \centering
    \begin{tikzpicture}[scale=0.92]
        \draw[->] (0,0) -- (10,0) node[below left,font=\small] {Patterns to express ($N$)};
        \draw[->] (0,0) -- (0,5.2) node[above,font=\small] {Resources};

        \draw[thick,blue,domain=0:9.2,smooth,samples=60] plot (\x,{0.52*\x});
        \node[blue,font=\small] at (5.2,3.45) {consensus $O(N)$};

        \draw[thick,red,domain=0.05:9.2,smooth,samples=120] plot (\x,{1.35*ln(\x+1)});
        \node[red,font=\small] at (6.7,2.05) {harmonic $O(\log N)$};

        \draw[densely dotted,gray] (8.6,{0.52*8.6}) -- (8.6,{1.35*ln(9.6)});
        \node[gray,font=\scriptsize,align=left,right] at (8.7,3.2) {the gap\\widens};

        \node[font=\scriptsize,gray,align=left] at (3.15,0.55) {overhead dominates\\at small $N$};

        \begin{scope}[xshift=2.0cm,yshift=3.7cm,scale=0.95]
            \fill[gray!12,opacity=0.6] (0,0) -- (1.2,0) -- (1.8,0.35) -- (0.6,0.35) -- cycle;
            \draw[gray!40,thin] (0,0) -- (1.2,0) -- (1.8,0.35) -- (0.6,0.35) -- cycle;
            \draw[gray!30,very thin] (0.3,0.088) -- (1.5,0.088);
            \draw[gray!30,very thin] (0.6,0.175) -- (1.8,0.175);
            \shade[ball color=gray!30,opacity=0.85] (0.9,0.5) circle (0.26);
            \node[gray!70,font=\scriptsize,align=center] at (0.9,1.05) {shared\\pattern space};
        \end{scope}
    \end{tikzpicture}
    \caption{Conjectured scaling regimes. To express $N$ patterns, consensus
    modeling - learning the mean - spends resources growing linearly in $N$
    (blue). Harmonic modeling composes patterns by interference, and $K \sim
    \log N$ components suffice, so its cost grows logarithmically (red). The
    harmonic basis carries fixed overhead, so it loses at small $N$ and wins at
    scale, where the gap widens without bound. Both must ultimately represent
    the same target (the shared pattern space, top); the claim is about the cost
    of getting there, not the destination. This figure states a conjecture, and
    replaces the speculative measured-curve figure of earlier drafts.}
    \label{fig:scaling}
\end{figure}
