---
# Section 3, "Temperature as a coordinate" (fig:temperature): the two readings
# of the dial side by side - a wider scatter around one fixed point, against a
# path along the basin and then out of it at a critical value. The basin is
# drawn as an S so it cannot be read as the U of fig:landscape. Ordered directly
# after manifold-temperature, which cites it, and before the run's own
# temperature paragraphs. That bias and variance decouple is fig:landscape's
# subject, so this figure does not redraw it.
section: manifold
order: 45
requires:
  thread: blind_watchmaking
---

\begin{figure}[H]
  \centering
  \begin{tikzpicture}[scale=0.85]
    \begin{scope}
      \fill[black!7] (0,0) circle (1.75);
      \fill[black!16] (0,0) circle (1.15);
      \fill[black!30] (0,0) circle (0.55);
      \fill[black] (0,0) circle (1.6pt);
      \draw[->, black!70, line width=0.6pt] (0.12,0) -- (1.75,0);
      \node[font=\scriptsize, black!70, above] at (1.25,0) {$T\!\uparrow$};
      \node[font=\small] at (0,2.55) {temperature as noise};
      \node[font=\scriptsize, black!65, align=center] at (0,-2.55)
        {the same place,\\a wider scatter};
    \end{scope}
    \begin{scope}[shift={(6.1,0)}]
      \draw[blue!35, line width=17.6pt, line cap=round]
        (-0.693,-1.2) arc (-150:90:0.8) arc (270:30:0.8);
      \draw[blue!9, line width=16pt, line cap=round]
        (-0.693,-1.2) arc (-150:90:0.8) arc (270:30:0.8);
      \draw[red, line width=0.9pt]
        (-0.693,-1.2) arc (-150:90:0.8) arc (270:90:0.8) -- (0.801,1.6);
      \draw[->, red, line width=0.9pt, densely dashed]
        (0.801,1.6) -- (1.65,1.6);
      \draw[black, line width=0.7pt] (0.801,1.46) -- (0.801,1.74);
      \fill[black] (-0.693,-1.2) circle (1.6pt);
      \node[font=\scriptsize, align=right, anchor=east] at (-1.15,-1.2)
        {$T\!\to\!0$\\the learned rhythm};
      \node[font=\scriptsize, red, anchor=east] at (-1.25,0.8)
        {structured variance};
      \node[font=\scriptsize, blue!60, anchor=west] at (1.25,-0.8) {the basin};
      \node[font=\scriptsize, anchor=south] at (0.801,1.74) {$T_c$};
      \node[font=\scriptsize, red, align=left, anchor=west] at (1.7,1.6)
        {failure,\\or discovery};
      \node[font=\small] at (0,2.55) {temperature as position};
      \node[font=\scriptsize, black!65, align=center] at (0,-2.55)
        {a different place:\\along a shape, then off it};
    \end{scope}
  \end{tikzpicture}
  \caption{Two readings of sampling temperature. \textbf{Left:} the received one
  - a fixed distribution, scattered more widely in every direction.
  \textbf{Right:} the one this section argues for - the dial moves the sample:
  off the learned rhythm (the high-bias corner), along the basin the harmonic
  constraints define (structured variance), and past a critical value $T_c$ out
  of it. Schematic, not measured.}
  \label{fig:temperature}
\end{figure}
