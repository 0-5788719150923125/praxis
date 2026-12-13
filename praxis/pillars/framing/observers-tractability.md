---
# Section 8.2: difficulty as a property of the pairing between a problem and
# a solver. Carries fig:paths (schematic): observers reaching one pattern
# space at different temporal complexities, beside the paragraph that names
# them. States its boundary: nothing about worst-case complexity classes.
section: observers
order: 20
requires:
  thread: blind_watchmaking
---

\subsection{Tractability is observer-relative}
\label{sec:tractability}

If the basis a model occupies decides what a structure costs to express
(Section~\ref{sec:scaling}), then difficulty is not a property of a problem
alone. It is a property of the pairing between a problem and a solver. Part of
this is not conjecture: the depth-separation results this paper imports exhibit
targets that one architecture represents at polynomial size and another only at
exponential size, though both can represent them in the limit. The same instance
is expensive in one representation and cheap in another. The hardness did not
vanish. It moved into the choice of basis.

Carried to observers, that is this paper's thesis in one line: for the bounded,
structured, approximate problems that real minds and real models face, what is
tractable depends on who is solving. Some observers hold a basis in which an
instance is smooth, and for them it is nearly free; others can only enumerate
(Figure~\ref{fig:paths}), and are blocked not by the problem but by their own
architecture, perspective, or alignment. The watchmaker who cannot perceive the
gear cannot build the watch, however long he is given. The difficulty was never
only in the watch.

\begin{figure}[H]
    \centering
    \begin{tikzpicture}[scale=0.85]

        \draw[->] (0,0) -- (10,0) node[right,font=\small] {Time (log)};
        \draw[->] (0,0) -- (0,5) node[above,font=\small] {Patterns};

        \node[below,font=\footnotesize] at (1,0) {fast};
        \node[below,font=\footnotesize] at (9,0) {slow};

        \draw[thick,red,domain=0:9.5,smooth,samples=80,dashed,opacity=0.5] plot
          (\x,{4.5*(1-exp(-0.95*\x))});

        \draw[red,fill=red] (0.5,2.4) circle (2.5pt);
        \draw[red,fill=red] (1,3.5) circle (2.5pt);
        \draw[red,fill=red] (2,3.7) circle (2.5pt);
        \draw[red,fill=red] (3,4.15) circle (2.5pt);
        \draw[red,fill=red] (5,4.2) circle (2.5pt);
        \draw[red,fill=red] (7,4.5) circle (2.5pt);
        \draw[red,fill=red] (9,4.4) circle (2.5pt);
        \draw[red,thick] (0.5,2.4) -- (1,3.5) -- (2,3.7) -- (3,4.15) -- (5,4.2)
          -- (7,4.5) -- (9,4.4);

        \draw[blue,fill=blue] (0.5,0.5) circle (2.5pt);
        \draw[blue,fill=blue] (1,0.7) circle (2.5pt);
        \draw[blue,fill=blue] (2,1.15) circle (2.5pt);
        \draw[blue,fill=blue] (3,1.3) circle (2.5pt);
        \draw[blue,fill=blue] (5,2.4) circle (2.5pt);
        \draw[blue,fill=blue] (7,3.0) circle (2.5pt);
        \draw[blue,fill=blue] (9,3.7) circle (2.5pt);
        \draw[blue,thick,opacity=0.7] (0.5,0.5) -- (1,0.7) -- (2,1.15) --
          (3,1.3) -- (5,2.4) -- (7,3.0) -- (9,3.7);

        \draw[thick,blue,domain=0:9.5,smooth,samples=80,opacity=0.35,dashed]
          plot (\x,{0.40*\x + 0.25});
        \draw[thick,blue,domain=0:9.5,smooth,samples=80,opacity=0.35,dashed]
          plot (\x,{0.42*\x + 0.15});

        \begin{scope}[xshift=7.8cm,yshift=3.8cm,scale=0.9]
            \fill[gray!15,opacity=0.5] (0,0) -- (1.2,0) -- (1.8,0.35) --
              (0.6,0.35) -- cycle;
            \draw[gray!40,thin] (0,0) -- (1.2,0) -- (1.8,0.35) -- (0.6,0.35) --
              cycle;
            \draw[gray!30,very thin] (0.3,0.088) -- (1.5,0.088);
            \draw[gray!30,very thin] (0.6,0.175) -- (1.8,0.175);
            \draw[gray!30,very thin] (0.3,0.263) -- (1.5,0.263);
            \shade[ball color=gray!30,opacity=0.8] (0.9,0.5) circle (0.28);
            \node[gray!70,font=\scriptsize,align=center] at (0.9,1.15)
              {shared\\pattern space};
        \end{scope}

        \begin{scope}[xshift=1.4cm,yshift=-2.3cm]
            \draw[fill=white,draw=black,thin] (-0.2,-0.15) rectangle (7.6,1.55);

            \draw[red,thick,dashed,opacity=0.5] (0.1,1.2) -- (0.7,1.2);
            \node[right,font=\scriptsize] at (0.75,1.2) {Immediate bound
              ($O(1)$, theoretical)};

            \draw[red,thick] (0.1,0.8) -- (0.7,0.8);
            \node[right,font=\scriptsize] at (0.75,0.8) {\textbf{Harmonic
              observer} (interference)};

            \draw[blue,thick] (0.1,0.4) -- (0.7,0.4);
            \node[right,font=\scriptsize] at (0.75,0.4) {Enumerating observer
              ($O(n)$)};

            \draw[blue,thick,opacity=0.4,dashed] (0.1,0) -- (0.7,0);
            \node[right,font=\scriptsize] at (0.75,0) {Other observers
              (predicted)};
        \end{scope}

    \end{tikzpicture}
    \caption{Schematic, not measured. The same convergence as
    Figure~\ref{fig:scaling}, read in the time domain rather than the resource
    domain. Different observers reach the same shared pattern space (the sphere
    over the plane, top right) along different temporal complexities: a harmonic
    observer composes by interference and has near-immediate, $O(1)$-like access
    (red, tracking the theoretical bound); an enumerating observer accumulates
    the same patterns one at a time, $O(n)$ (blue), and other architectures
    (dashed) sit between. All converge asymptotically - the destination is
    shared, and it is the \emph{path} to it, set by architecture, that differs.
    This is the intuitive companion to the cost figure.}
    \label{fig:paths}
\end{figure}

The claim has a boundary. It says nothing about worst-case complexity classes,
which are defined over all inputs and all machines precisely so that the answer
does not depend on who is asking; a change of representation moves instances,
not classes. What it does say is measurable: for a family of problems, record
the scaling slope each architecture buys, and watch a single instance get
cheaper or dearer as the basis changes underneath it.
