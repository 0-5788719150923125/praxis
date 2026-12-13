---
# Section 3, closing figure (fig:manifold): the classical tradeoff as a line,
# the interior the decoupling would open, and temperature as a path through
# it. Ordered last so it follows whichever temperature fragments fire.
section: manifold
order: 90
requires:
  thread: blind_watchmaking
---

\begin{figure}[ht]
    \centering
    \begin{tikzpicture}[scale=0.95]
        \draw[->] (0,0) -- (6.4,0) node[right,font=\small] {Bias};
        \draw[->] (0,0) -- (0,4.6) node[above,font=\small] {Variance};

        \draw[thick,gray!70] (0.5,4.0) -- (4.2,0.5);
        \node[gray!70,font=\scriptsize,rotate=-43] at (3.0,2.0) {classical
          tradeoff (a line)};

        \fill[blue!8] (0.5,0.5) -- (4.2,0.5) -- (0.5,4.0) -- cycle;
        \node[blue!55,font=\scriptsize,align=center] at (1.55,1.35)
          {harmonic\\interior};

        \draw[fill=black] (0.65,0.65) circle (1.6pt);
        \node[font=\scriptsize,right] at (0.78,0.62) {low bias \emph{and} low
          variance};

        \draw[->,red,thick] (0.75,3.7) .. controls (1.6,2.4) and (2.6,1.4) ..
          (3.6,0.85);
        \node[red,font=\scriptsize] at (2.45,2.55) {temperature};
        \node[red,font=\scriptsize] at (0.95,3.85) {$T\!\uparrow$};
        \node[red,font=\scriptsize] at (3.75,1.05) {$T\!\downarrow$};
    \end{tikzpicture}
    \caption{Bias and variance as orthogonal coordinates. Classically a model
    must sit somewhere on the gray line: less of one means more of the other.
    When a static spectrum supplies bias and an input-conditional modulation
    supplies variance, the two decouple, and the interior (shaded) becomes
    reachable - lower bias \emph{and} lower variance than any point on the line.
    Temperature is a path through this space, not noise added at a fixed point.}
    \label{fig:manifold}
\end{figure}
