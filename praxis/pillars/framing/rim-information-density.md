---
# Information density, the term: the share of the representation's
# distinguishing content carried at each position, uniform in the received
# picture and pushed to the ends of the window in the harmonic one. Carries
# fig:density (schematic). In its lower strip the cell shades sample a hum
# plus chirp profile at the cell edges, the characters sit at
# x = 0.3 + 18.4*(i/18)^1.8, and the wave's amplitude is the density
# envelope; mod() keeps the angle small because pgfmath trig overflows on
# large ones. Idea: next/information_density.md.
section: rim
order: 30
requires:
  thread: blind_watchmaking
---

The rim reading earns a term of its own. The received picture of causal language
modeling - the figure this field has redrawn a hundred times, tokens in boxes,
``The quick brown fox jumps'' rendered left to right, a little arrow hopping
from each box to the next - encodes an assumption that is rarely stated: uniform
\textit{information density}. Every token is a self-contained semantic unit,
equally represented, to the best of the mean's ability, and the objective
enforces the assumption by landing the same loss at every position. Call
information density the share of the representation's distinguishing content
carried at each position - and, once a depth loop exists, at each step of that
loop. In the boxes-and-arrows regime it is a per-token constant by assumption.
The harmonic model breaks it by construction (Figure~\ref{fig:density}): the
lowest total-frequency modes span the whole window and move slowest, so the head
of the sequence carries a slow, echoing hum - the corpus rhythm, the bias
axis\ifpaperGhostmax, the sink that absorbs\fi{} - while the input-conditional
deviation rides the leading edge as a chirp in otherwise settled bias - the
variance axis\ifpaperDropoff, the sink that injects\fi. Hidden states are
extremely stable at the head and unstable at the tip, and the linear
token-to-token relationship of the received picture is gone: density stops being
a constant and becomes a shape.

\begin{figure}[t]
  \centering
  \begin{tikzpicture}[x=0.44cm, y=0.44cm]
    \tikzset{
      cb/.style={draw=black!30, line width=0.2pt},
      tok/.style={font=\bfseries\scriptsize, text=white, inner sep=0pt},
    }
    \begin{scope}
      \foreach \c in {0,...,18}{
        \fill[blue!70] (\c,0) rectangle (\c+1,-1);
        \draw[cb] (\c,0) rectangle (\c+1,-1);
      }
      \foreach \ch/\c in {T/0,h/1,e/2,q/4,u/5,i/6,c/7,k/8,b/10,r/11,o/12,w/13,n/14,f/16,o/17,x/18}{
        \node[tok] at (\c+0.5,-0.5) {\contour{black}{\ch}};
      }
      \foreach \c in {0,...,17}{
        \draw[->, black!45, line width=0.5pt] (\c+0.5,0.18) to[bend left=55] (\c+1.5,0.18);
      }
      \node[font=\footnotesize] at (9.5,-1.9) {causal (GPT)};
      \node[font=\scriptsize,text=black!55] at (9.5,-2.9) {uniform density, token to token};
    \end{scope}
    \begin{scope}[shift={(0,-6.1)}]
      \foreach \c in {0,...,18}{
        \pgfmathtruncatemacro{\lshade}{round(70*exp(-(\c/3.4)^2) + 70*exp(-((19-\c)/1.2)^2) + 6)}
        \pgfmathtruncatemacro{\rshade}{round(70*exp(-((\c+1)/3.4)^2) + 70*exp(-((18-\c)/1.2)^2) + 6)}
        \shade[left color=blue!\lshade, right color=blue!\rshade] (\c,0) rectangle (\c+1,-1);
        \draw[cb] (\c,0) rectangle (\c+1,-1);
      }
      \foreach \ch/\px in {T/0.30,h/0.40,e/0.65,q/1.53,u/2.13,i/2.85,c/3.66,k/4.57,b/6.69,r/7.88,o/9.17,w/10.54,n/12.01,f/15.19,o/16.90,x/18.70}{
        \node[tok] at (\px, {-0.5 + 0.16*sin(37.9*\px)}) {\contour{black}{\ch}};
      }
      \draw[black!45, line width=0.5pt, domain=0:19, samples=420, smooth]
        plot (\x, {0.55 + (0.10 + 0.24*exp(-(\x/3.4)^2) + 0.24*exp(-((19-\x)/1.2)^2))
                        * sin(mod(60*\x + 22*\x*\x, 360))});
      \node[font=\scriptsize,text=black!55, anchor=west] at (0.1,1.25) {humming};
      \node[font=\scriptsize,text=black!55] at (9.5,1.25) {$e^{i\pi} + 1 = 0$};
      \node[font=\scriptsize,text=black!55, anchor=east] at (18.9,1.25) {chirping};
      \node[font=\footnotesize] at (9.5,-1.9) {harmonic (ours)};
      \node[font=\scriptsize,text=black!55] at (9.5,-2.9) {density at the rim};
    \end{scope}
  \end{tikzpicture}
  \caption{The received picture and the harmonic one, over the same sequence
  (position runs left to right; shade is \textit{information density}, the share
  of the representation's distinguishing content carried at each position).
  \textbf{Top:} the figure every paper redraws - tokens in boxes, an arrow from
  each to the next. Its unstated assumption is uniform density: every token a
  self-contained semantic unit, equally represented, to the best of the mean's
  ability. \textbf{Bottom:} the harmonic model pushes density to the extremes of
  the window - a slow, echoing hum at the head, where the low-frequency modes
  that span the whole context anchor the corpus rhythm\ifpaperGhostmax{} (the
  sink that absorbs)\fi, and a chirp at the tip, where the input-conditional
  deviation rides the leading edge\ifpaperDropoff{} (the sink that injects)\fi.
  The same characters, freed of their boxes, pool toward the head, cross the
  cell walls, and ride the field's slow undulation - the interior goes quiet,
  and the linear token-to-token relationship is broken by construction. Where
  the top panel hops token to token, the bottom draws the field itself: one
  continuous wave, humming at the head, chirping at the tip, its amplitude the
  density envelope - and Euler's identity between the two gerunds for what the
  wave never stops doing: looping. Schematic, not measured - the conjectured
  profile this section names, ahead of the metric that will read it.}
  \label{fig:density}
\end{figure}

The strong claim - that a consensus model \textit{cannot} do this - would be
false, and the way it is false is the best evidence for the weak one. Vanilla
transformers break the uniform picture on their own: attention mass collapses
onto the first token, and a handful of massive activations anchor it there, in
essentially every large causal model
measured~\cite{xiao2024streamingllm,sun2024massive}. Gradient descent visibly
strains to build a hum at the head of an architecture that gives it no
coordinates for one, and the sink it improvises is a bug the architecture
tolerates rather than a feature it provides - the gradient cannot tell bias from
variance inside a single scalar loss (Section~\ref{sec:manifold}), so it detects
the significance of the split and overshoots it. The harmonic model makes the
same structure constitutive. \ifpaperGhostmax Ghostmax is the head sink by
construction,\ifpaperDropoff{} dropoff is the tip sink by construction,\fi{} and
the\else The\fi{} frozen phases fix which modes are slow and which are fast, so
hum-at-the-head, chirp-at-the-tip has an address before training begins. Encode
the algorithm into the architecture and the model reaches solutions the gradient
would otherwise miss - or find only as this unstable, undirected approximation.
